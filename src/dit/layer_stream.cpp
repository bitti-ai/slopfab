#include "layer_stream.h"
#include "../core/mapping_prefetch.h"
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <limits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace slopfab::dit {
namespace {
size_t available_ram() {
#ifdef _WIN32
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status))
    return std::min(status.ullAvailPhys, status.ullAvailPageFile);
#elif defined(_SC_AVPHYS_PAGES)
  const long pages = sysconf(_SC_AVPHYS_PAGES);
  const long page = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page > 0)
    return size_t(pages) * page;
#endif
  return 0;
}
} // namespace

bool prefer_layer_ram(size_t bytes) {
  // Preserve the explicit DirectStorage diagnostic path even on large hosts.
  const char* direct = std::getenv("SLOPFAB_DIRECTSTORAGE");
  if (direct && !std::strcmp(direct, "1"))
    return false;
  if (const char* limit = std::getenv("SLOPFAB_LAYER_RAM_MIB")) {
    size_t mib = 0;
    const auto result = std::from_chars(limit, limit + std::strlen(limit), mib);
    if (result.ec != std::errc{} || *result.ptr || mib > (std::numeric_limits<size_t>::max() >> 20))
      throw std::invalid_argument("invalid SLOPFAB_LAYER_RAM_MIB");
    if (bytes > (mib << 20))
      return false;
  }
  return fits_layer_ram(bytes, available_ram());
}

LayerStream::Slot::~Slot() {
  if (ready)
    cudaEventDestroy(ready);
  if (consumed)
    cudaEventDestroy(consumed);
}

LayerStream::LayerStream(cudaStream_t compute, const SafeTensors& checkpoint, size_t count,
                         size_t slot_bytes, bool pinned, const char* name, const LayerPlan& plan)
    : ranges(count), name_(name),
      slots_(std::min<size_t>(count - plan.retained.size(), 2)), slot_bytes_(slot_bytes),
      pinned_(pinned), use_ram_(plan.use_ram), model_(count), fifo_(std::max<size_t>(1, slots_)),
      loaded_(plan.retained.size()), host_(count), compute_(compute),
      uploader_(copy_.get(), nullptr, 8u << 20) {
  if (loaded_.size() > count || (slots_ && !slot_bytes_))
    throw std::invalid_argument("invalid layer residency");
  for (size_t bytes : plan.retained) {
    if (!bytes || bytes > std::numeric_limits<size_t>::max() - offsets_.back())
      throw std::invalid_argument("invalid retained layer size");
    offsets_.push_back(offsets_.back() + bytes);
  }
  // Reserve the planned capacity now, while allocation failures can still
  // trigger a smaller residency plan. No checkpoint data is read here.
  if (!pinned_) {
    mapping_ = checkpoint.retain_mapping();
    mapping_bytes_ = checkpoint.file_size();
    direct_ = !use_ram_ && DirectStorageArena::enabled(checkpoint);
    if (direct_ && offsets_.back()) {
      resident_.arena = DirectStorageArena::create(checkpoint, offsets_.back());
      direct_ = bool(resident_.arena);
    }
    for (size_t i = 0; direct_ && i < slots_; ++i) {
      slot_[i].arena = DirectStorageArena::create(checkpoint, slot_bytes_);
      direct_ = bool(slot_[i].arena);
    }
  }
  auto reserve = [&](Slot& slot, size_t bytes) {
    if (!direct_) {
      slot.arena.reset();
      slot.buffer.allocate(bytes);
    }
    SLOPFAB_CUDA_CHECK(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming));
    SLOPFAB_CUDA_CHECK(cudaEventCreateWithFlags(&slot.consumed, cudaEventDisableTiming));
  };
  if (offsets_.back())
    reserve(resident_, offsets_.back());
  for (size_t i = 0; i < slots_; ++i)
    reserve(slot_[i], slot_bytes_);
  if (std::getenv("SLOPFAB_PROFILE") || std::getenv("SLOPFAB_DIRECTSTORAGE"))
    std::fprintf(stderr, "%s layer stream: %zu retained, %zu FIFO slots, %s\n", name_,
                 loaded_.size(), slots_, pinned_ || use_ram_ ? "RAM"
                                         : direct_           ? "DirectStorage"
                                                             : "chunked staging");
}

LayerStream::~LayerStream() {
  cudaStreamSynchronize(compute_);
  cudaStreamSynchronize(copy_.get());
  if (std::getenv("SLOPFAB_PROFILE"))
    std::fprintf(stderr, "%s next layer: %zu/%zu predictions correct, %zu uploads\n",
                 name_, hits_, predictions_, uploads_);
}

void LayerStream::upload(size_t layer, Slot& slot) {
  const auto& records = ranges.at(layer);
  if (records.empty())
    throw std::logic_error("missing layer ranges");
  const bool keep = layer < loaded_.size();
  const size_t offset = keep ? offsets_[layer] : 0;
  const size_t capacity = keep ? offsets_[layer + 1] - offset : slot_bytes_;
  size_t extent = 0;
  for (const auto& r : records) {
    if (r.offset > capacity || r.bytes > capacity - r.offset)
      throw std::out_of_range("layer upload exceeds slot");
    extent = std::max(extent, r.offset + r.bytes);
  }

  const size_t allocation = keep ? offsets_.back() : slot_bytes_;
  if (!slot.data())
    slot.buffer.allocate(allocation);
  if (direct_) {
    // Dedicated slices are written exactly once and never overlap. FIFO
    // destinations may have outstanding compute or speculative uploads.
    if (!keep) {
      SLOPFAB_CUDA_CHECK(cudaEventSynchronize(slot.consumed));
      SLOPFAB_CUDA_CHECK(cudaEventSynchronize(slot.ready));
    }
    for (const auto& r : records)
      if (r.mapped)
        slot.arena->defer(slot.data() + offset + r.offset, r.source, r.bytes);
    if (!slot.arena->finish(true)) {
      if (keep) {
        // Discard the failed shared heap only after its older slices retire.
        // Refill those slices on demand in subsequent passes.
        SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(compute_));
        copy_.synchronize();
        std::fill(loaded_.begin(), loaded_.end(), false);
      }
      direct_ = false;
      slot.arena.reset();
      slot.buffer.allocate(allocation);
    }
  } else if (!keep) {
    SLOPFAB_CUDA_CHECK(cudaStreamWaitEvent(copy_.get(), slot.consumed, 0));
  }

  // Pack an evictable layer in pinned RAM only on first access. Retained
  // layers need no second copy on the host once uploaded.
  auto& cache = host_[layer];
  // Cold mapped I/O otherwise faults in one page at a time. Hint only this
  // layer's source ranges, after its predecessor has started computing.
  if (!direct_ && mapping_ && !cache.get())
    for (const auto& r : records)
      if (r.mapped)
        prefetch_mapped_range(mapping_.get(), mapping_bytes_, r.source, r.bytes);
  if (!keep && use_ram_ && !cache.get()) {
    try {
      cache.allocate(extent);
      for (const auto& r : records)
        std::memcpy(cache.get() + r.offset, r.source, r.bytes);
      host_bytes_ += extent;
    } catch (const cuda::Error& e) {
      if (e.status() != cudaErrorMemoryAllocation)
        throw;
      (void)cudaGetLastError();
      use_ram_ = false;
    }
  }
  auto* dst = slot.data() + offset;
  if (cache.get()) {
    SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(dst, cache.get(), extent, cudaMemcpyHostToDevice, copy_.get()));
  } else {
    for (const auto& r : records) {
      if (direct_ && r.mapped)
        continue;
      if (pinned_)
        SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(dst + r.offset, r.source, r.bytes,
                                           cudaMemcpyHostToDevice, copy_.get()));
      else
        uploader_.copy(dst + r.offset, r.source, r.bytes, false);
    }
  }
  SLOPFAB_CUDA_CHECK(cudaEventRecord(slot.ready, copy_.get()));
  ++uploads_;
}

LayerStream::Slot& LayerStream::ensure(size_t layer) {
  if (layer >= ranges.size())
    throw std::out_of_range("invalid layer request");
  if (layer < loaded_.size()) {
    if (!loaded_[layer]) {
      upload(layer, resident_);
      loaded_[layer] = true;
    }
    return resident_;
  }
  const size_t index = fifo_.ensure(layer, [&](size_t i) { upload(layer, slot_[i]); });
  return slot_[index];
}

void LayerStream::begin_pass(bool reuse, size_t skip_begin, size_t skip_end) {
  // An interrupted forward may have queued only part of its last layer.
  if (active_) {
    SLOPFAB_CUDA_CHECK(cudaEventRecord(active_->consumed, compute_));
    active_ = nullptr;
  }
  model_.begin_pass();
  reuse_ = reuse;
  skip_begin_ = skip_begin;
  skip_end_ = skip_end;
  predicted_ = LayerFifo::missing;
  prefetch(model_.predict());
}

void LayerStream::prefetch(size_t layer) {
  if (reuse_ && layer >= skip_begin_ && layer < skip_end_)
    layer = skip_end_;
  if (layer >= ranges.size())
    return;
  ensure(layer);
  predicted_ = layer;
}

uint8_t* LayerStream::acquire(size_t layer) {
  auto& slot = ensure(layer);
  SLOPFAB_CUDA_CHECK(cudaStreamWaitEvent(compute_, slot.ready, 0));
  if (!predictions_ && std::getenv("SLOPFAB_PROFILE"))
    std::fprintf(stderr, "%s first layer %zu queued after %zu of %zu layer uploads\n",
                 name_, layer, uploads_, ranges.size());
  if (predicted_ != LayerFifo::missing) {
    ++predictions_;
    hits_ += predicted_ == layer;
    predicted_ = LayerFifo::missing;
  }
  active_ = &slot;
  model_.observe(layer, reuse_);
  return slot.data() + (layer < loaded_.size() ? offsets_[layer] : 0);
}

void LayerStream::predict_next(size_t layer) {
  // Record the last reader on its own slot. Recording on eviction would
  // serialize the transfer behind unrelated compute on the other slot.
  SLOPFAB_CUDA_CHECK(cudaEventRecord(active_->consumed, compute_));
  active_ = nullptr;
  if (layer + 1 < ranges.size())
    prefetch(model_.predict());
}

} // namespace slopfab::dit
