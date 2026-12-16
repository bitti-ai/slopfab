#include "reference_cache.h"
#include "layer_stream.h"
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

namespace slopfab::dit {
namespace {
namespace fs = std::filesystem;
constexpr size_t alignment = 4096;
constexpr size_t max_ram = size_t(16) << 30;

bool use_ram(size_t bytes) {
  size_t mib = max_ram >> 20;
  if (const char* value = std::getenv("SLOPFAB_REFERENCE_CACHE_RAM_MIB")) {
    auto parsed = std::from_chars(value, value + std::strlen(value), mib);
    if (parsed.ec != std::errc{} || *parsed.ptr)
      throw std::invalid_argument("invalid SLOPFAB_REFERENCE_CACHE_RAM_MIB");
  }
  return bytes <= (std::min(mib, max_ram >> 20) << 20) && prefer_layer_ram(bytes);
}

// Serialize a single U8 tensor so the normal verified mapping and weight
// streamer can handle both DirectStorage and bounded staged reads.
struct Spill {
  fs::path directory;
  std::ofstream out;
  SafeTensors file;

  ~Spill() {
    file.close();
    out.close();
    if (!directory.empty()) {
      std::error_code ec;
      fs::remove(directory / "rows.safetensors", ec);
      fs::remove(directory, ec);
    }
  }

  void open(size_t bytes) {
    std::random_device random;
    const auto path = fs::temp_directory_path() /
                      ("slopfab-refs-" + std::to_string(random()) + "-" + std::to_string(random()));
    if (fs::space(path.parent_path()).available < bytes + alignment ||
        !fs::create_directory(path))
      throw std::runtime_error("cannot reserve temporary reference cache");
    directory = path;
#ifndef _WIN32
    fs::permissions(path, fs::perms::owner_all, fs::perm_options::replace);
#endif
    out.open(path / "rows.safetensors", std::ios::binary);
    const auto size = std::to_string(bytes);
    std::string header = "{\"rows\":{\"dtype\":\"U8\",\"shape\":[" + size +
                         "],\"data_offsets\":[0," + size + "]}}";
    const uint64_t length = alignment - sizeof(uint64_t);
    header.resize(length, ' ');
    out.write(reinterpret_cast<const char*>(&length), sizeof(length));
    out.write(header.data(), header.size());
    if (!out)
      throw std::runtime_error("cannot write temporary reference cache");
  }

  const uint8_t* seal(size_t bytes) {
    out.close();
    if (!out)
      throw std::runtime_error("cannot finalize reference cache");
    file.open((directory / "rows.safetensors").u8string());
    const auto& rows = file.at("rows");
    if (rows.nbytes != bytes || rows.dtype != DType::kU8)
      throw std::runtime_error("invalid reference cache length");
    return static_cast<const uint8_t*>(rows.data);
  }
};
} // namespace

size_t ReferenceCache::slot_bytes(const SequenceLayout& l, int width, int steps) {
  if (steps < 3 || width <= 0 || width % 4 || l.num_condition_video < 0 ||
      l.num_condition_audio < 0 || l.audio_start() - l.condition_start() < 448 ||
      (l.num_video_rows == 0 && l.num_audio_rows == 0))
    return 0;
  const size_t visual = width % 256 == 0 ? width / 2 : width;
  const size_t bytes = size_t(l.num_condition_video) * (visual + sizeof(float)) +
                       size_t(l.num_condition_audio) * (width + sizeof(float));
  return (bytes + alignment - 1) & ~(alignment - 1);
}

struct ReferenceCache::Impl {
  struct Span {
    int first, end;
    size_t offset, stride;
    bool four;
  };
  enum Mode { Idle, Capture, Replay };
  Mode mode = Idle;
  cudaStream_t compute;
  int width, layers, steps, last = -1, captured = -1;
  size_t bytes;
  bool disabled = false;
  std::vector<Span> spans;
  cuda::DeviceBuffer<uint8_t> staging;
  cuda::PinnedBuffer<uint8_t> host;
  std::unique_ptr<Spill> spill;
  std::unique_ptr<LayerStream> reader;
  uint8_t* block = nullptr;

  Impl(cudaStream_t stream, int width, int layers, int steps, size_t bytes)
      : compute(stream), width(width), layers(layers), steps(steps), bytes(bytes) {}

  ~Impl() {
    // Includes cancellation during an asynchronous capture into pinned RAM.
    cudaStreamSynchronize(compute);
  }

  void clear() {
    reader.reset();
    spill.reset();
    captured = -1;
    block = nullptr;
    mode = Idle;
  }

  void disable(const char* reason) {
    std::fprintf(stderr, "reference cache disabled: %s\n", reason);
    clear();
    staging.reset();
    host.reset();
    disabled = true;
  }

  void start_capture() {
    clear();
    const size_t total = bytes * layers;
    if (!host.get() && use_ram(total)) {
      try {
        host.allocate(total);
      } catch (const cuda::Error& e) {
        if (e.status() != cudaErrorMemoryAllocation)
          throw;
        (void)cudaGetLastError();
      }
    }
    if (host.size() != total) {
      spill = std::make_unique<Spill>();
      spill->open(total);
      if (!host.get())
        host.allocate(std::min<size_t>(bytes, 8u << 20));
    }
    staging.allocate(bytes);
    staging.zero(compute);
    mode = Capture;
  }

  void seal() {
    staging.reset();
    const uint8_t* data = spill ? spill->seal(bytes * layers) : host.get();
    SafeTensors empty;
    reader = std::make_unique<LayerStream>(compute, spill ? spill->file : empty, layers, bytes,
                                           !spill, "H3 references");
    for (int i = 0; i < layers; ++i)
      reader->ranges[i].push_back({data + i * bytes, 0, bytes, bool(spill)});
    captured = last;
    mode = Idle;
  }

  // Only cache preparation is optional. Never swallow a compute failure or
  // substitute an incomplete cache halfway through a replay.
  template <typename F> void prepare(F fn) {
    try {
      fn();
    } catch (const cuda::Error& e) {
      if (e.status() != cudaErrorMemoryAllocation)
        throw;
      (void)cudaGetLastError();
      disable(e.what());
    } catch (const std::bad_alloc& e) {
      disable(e.what());
    } catch (const std::runtime_error& e) {
      disable(e.what());
    }
  }
};

ReferenceCache::ReferenceCache(cudaStream_t stream, const SequenceLayout& l, const PackedIndices& idx,
                               int width, int layers, int steps)
    : impl_(std::make_unique<Impl>(stream, width, layers, steps, slot_bytes(l, width, steps))) {
  auto& s = *impl_;
  if (!s.bytes || layers < 1 || s.bytes > SIZE_MAX / layers)
    throw std::invalid_argument("invalid reference cache dimensions");
  size_t offset = 0;
  int audio = 0;
  for (int i = l.condition_start(); i < l.audio_start();) {
    const auto tag = idx.tags.at(i);
    if (tag != kTagVideo && tag != kTagAudio)
      throw std::invalid_argument("non-reference row in reference cache");
    int end = i + 1;
    while (end < l.audio_start() && idx.tags.at(end) == tag)
      ++end;
    const bool four = tag == kTagVideo && width % 256 == 0;
    const size_t stride = (four ? width / 2 : width) + sizeof(float);
    s.spans.push_back({i, end, offset, stride, four});
    offset += stride * (end - i);
    if (tag == kTagAudio)
      audio += end - i;
    i = end;
  }
  if (audio != l.num_condition_audio || offset > s.bytes)
    throw std::invalid_argument("reference cache row counts disagree with packed layout");
}

ReferenceCache::~ReferenceCache() = default;

bool ReferenceCache::replay() const {
  return impl_->mode == Impl::Replay;
}

bool ReferenceCache::using_direct_storage() const {
  return impl_->reader && impl_->reader->using_direct_storage();
}

void ReferenceCache::begin_pass(int step) {
  auto& s = *impl_;
  if (s.disabled)
    return;
  if (s.mode == Impl::Capture) {
    // A previous forward was interrupted before the capture was sealed.
    SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(s.compute));
    s.clear();
  } else if (step < s.last || step < 1) {
    s.clear();
  }
  s.last = step;
  if (step < 1)
    return;
  const int mid = s.steps / 2;
  if (!s.reader || (s.steps >= 6 && s.captured < mid && step >= mid)) {
    if (step + 1 >= s.steps) {
      s.mode = Impl::Idle;
      return;
    }
    s.prepare([&] { s.start_capture(); });
  } else {
    s.mode = Impl::Replay;
    s.reader->begin_pass();
  }
  if (!s.disabled && std::getenv("SLOPFAB_PROFILE"))
    std::fprintf(stderr, "reference cache %s step %d, %d rows, %.1f MiB %s\n",
                 replay() ? "replay" : "capture", step, s.spans.back().end - s.spans.front().first,
                 double(s.bytes * s.layers) / (1 << 20), s.spill ? "disk" : "RAM");
}

void ReferenceCache::begin_layer(int layer) {
  auto& s = *impl_;
  s.block = replay() ? s.reader->acquire(layer) : s.staging.get();
}

void ReferenceCache::process(int start, int count, __nv_bfloat16* normalized,
                             __nv_bfloat16* scratch) {
  auto& s = *impl_;
  if (s.mode == Impl::Idle)
    return;
  for (const auto& span : s.spans) {
    const int first = std::max(span.first, start);
    const int end = std::min(span.end, start + count);
    if (first < end)
      reference_codec(s.compute, replay(), span.four, end - first, s.width,
                      normalized + size_t(first - start) * s.width, scratch,
                      s.block + span.offset + (first - span.first) * span.stride);
  }
}

void ReferenceCache::end_layer(int layer) {
  auto& s = *impl_;
  if (replay()) {
    s.reader->predict_next(layer);
  } else if (s.mode == Impl::Capture) {
    if (!s.spill) {
      SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(s.host.get() + layer * s.bytes, s.block, s.bytes,
                                         cudaMemcpyDeviceToHost, s.compute));
      return;
    }
    for (size_t pos = 0; pos < s.bytes; pos += s.host.size()) {
      const auto n = std::min(s.bytes - pos, s.host.size());
      SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(s.host.get(), s.block + pos, n, cudaMemcpyDeviceToHost,
                                         s.compute));
      SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(s.compute));
      s.spill->out.write(reinterpret_cast<const char*>(s.host.get()), n);
      if (!s.spill->out) {
        s.disable("writing reference cache failed");
        return;
      }
    }
  }
}

void ReferenceCache::finish_pass() {
  auto& s = *impl_;
  if (s.mode == Impl::Capture)
    s.prepare([&] { s.seal(); });
}

} // namespace slopfab::dit
