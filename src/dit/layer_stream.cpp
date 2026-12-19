#include "layer_stream.h"
#include "slopfab/cuda/linear.cuh"
#include "slopfab/cuda/vae_kernels.cuh"
#include "slopfab/dit/offload.h"
#include "../core/mapping_prefetch.h"
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <limits>
#include <mutex>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef _MSC_VER
#include <execution>
#endif
#endif

namespace slopfab::dit {
namespace {
#if defined(_WIN32) && defined(_MSC_VER)
constexpr size_t reader_indices[] = {0, 1, 2, 3};
#endif

std::vector<std::shared_ptr<void>> open_readers(const SafeTensors& checkpoint, bool parallel) {
  std::vector<std::shared_ptr<void>> files;
#ifdef _WIN32
  // Read cached file data straight into the pinned staging slots. Touching
  // every mapped page first incurs page faults and a costly unmap on WDDM.
  // Reopen the same file object rather than resolving its path again. The
  // stream can outlive the SafeTensors header. Independent synchronous
  // handles let several reads fill disjoint parts of one staging slot.
  if (checkpoint.mapping_base() && checkpoint.file_handle()) {
    size_t readers = 1;
#ifdef _MSC_VER
    if (parallel)
      readers = std::size(reader_indices);
#endif
    for (size_t i = 0; i < readers; ++i) {
      HANDLE file = ReOpenFile(checkpoint.file_handle(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_DELETE, 0);
      if (file == INVALID_HANDLE_VALUE)
        break;
      files.push_back(std::shared_ptr<void>(file, CloseHandle));
    }
  }
#endif
  return files;
}

void read_stage(const std::vector<std::shared_ptr<void>>& files, const void* base,
                size_t length, void* dst, const void* src, size_t bytes) {
#ifdef _WIN32
  const uint64_t offset = reinterpret_cast<uintptr_t>(src) - reinterpret_cast<uintptr_t>(base);
  if (!files.empty() && offset < length && bytes <= length - offset && bytes <= MAXDWORD) {
    auto read_part = [&](HANDLE file, size_t start, size_t count) {
      OVERLAPPED pos{};
      pos.Offset = DWORD(offset + start);
      pos.OffsetHigh = DWORD((offset + start) >> 32);
      DWORD read = 0;
      auto* out = static_cast<uint8_t*>(dst) + start;
      if (!ReadFile(file, out, DWORD(count), &read, &pos) || read != count)
        std::memcpy(out, static_cast<const uint8_t*>(src) + start, count);
    };
#ifdef _MSC_VER
    // Join the reads before the uploader enqueues DMA. Keep smaller tensors
    // serial and preserve the existing two 8 MiB staging buffers.
    if (files.size() > 1 && bytes >= (4u << 20)) {
      const size_t chunk = bytes / files.size();
      std::for_each(std::execution::par, reader_indices, reader_indices + files.size(),
                    [&](size_t i) {
                      const size_t start = i * chunk;
                      const bool last = i + 1 == files.size();
                      read_part(files[i].get(), start, last ? bytes - start : chunk);
                    });
      return;
    }
#endif
    read_part(files.front().get(), 0, bytes);
    return;
  }
#endif
  std::memcpy(dst, src, bytes);
}

bool force_direct_storage() {
  const char* direct = std::getenv("SLOPFAB_DIRECTSTORAGE");
  return direct && !std::strcmp(direct, "1");
}

} // namespace

void upload_weight(const SafeTensors& checkpoint, void* dst, const void* src, size_t bytes) {
#ifdef _WIN32
  // Standalone weights such as a tied vocabulary can exceed a GiB. Avoid
  // faulting the entire mapping into the process for one pageable transfer.
  const auto base = checkpoint.mapping_base();
  const auto offset = reinterpret_cast<uintptr_t>(src) - reinterpret_cast<uintptr_t>(base);
  if (bytes >= (64u << 20) && base && offset < checkpoint.file_size() &&
      bytes <= checkpoint.file_size() - offset) {
    auto files = open_readers(checkpoint, true);
    if (!files.empty()) {
      try {
        Uploader uploader(nullptr, nullptr, 8u << 20);
        uploader.stage(dst, src, bytes, [&](void* target, const void* data, size_t count) {
          read_stage(files, base, checkpoint.file_size(), target, data, count);
        });
        SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(nullptr));
        return;
      } catch (const cuda::Error& e) {
        if (e.status() != cudaErrorMemoryAllocation)
          throw;
        // The uploader drains any partial transfer before the pageable retry.
        (void)cudaGetLastError();
      }
    }
  }
#endif
  SLOPFAB_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

static size_t available_layer_budget() {
  // Preserve the explicit DirectStorage diagnostic path even on large hosts.
  if (force_direct_storage())
    return 0;
  size_t budget = layer_ram_budget(cuda::available_host_memory());
  if (const char* limit = std::getenv("SLOPFAB_LAYER_RAM_MIB")) {
    size_t mib = 0;
    const auto result = std::from_chars(limit, limit + std::strlen(limit), mib);
    if (result.ec != std::errc{} || *result.ptr || mib > (std::numeric_limits<size_t>::max() >> 20))
      throw std::invalid_argument("invalid SLOPFAB_LAYER_RAM_MIB");
    budget = std::min(budget, mib << 20);
  }
  return budget;
}

bool prefer_layer_ram(size_t bytes) {
  return bytes && bytes <= available_layer_budget();
}

void LayerPlan::plan_ram(size_t bytes) {
  ram_budget = std::min(bytes, available_layer_budget());
  use_ram = bytes && ram_budget == bytes;
}

LayerStream::Slot::~Slot() {
  if (ready)
    cudaEventDestroy(ready);
  if (consumed)
    cudaEventDestroy(consumed);
}

LayerStream::LayerStream(cudaStream_t compute, const SafeTensors& checkpoint, size_t count,
                         size_t slot_bytes, bool pinned, const char* name, const LayerPlan& plan)
    : ranges(count), name_(name), slots_(std::min<size_t>(count - plan.retained.size(), 2)),
      slot_bytes_(slot_bytes), pinned_(pinned), use_ram_(plan.use_ram),
      single_pass_(plan.single_pass), model_(count),
      fifo_(std::max<size_t>(1, slots_)), loaded_(plan.retained.size()),
      ram_budget_(plan.ram_budget), host_(count),
      compute_(compute), uploader_(copy_.get(), nullptr, 8u << 20) {
  if (loaded_.size() > count || (slots_ && !slot_bytes_))
    throw std::invalid_argument("invalid layer residency");
  for (size_t bytes : plan.retained) {
    if (!bytes || bytes > std::numeric_limits<size_t>::max() - offsets_.back())
      throw std::invalid_argument("invalid retained layer size");
    offsets_.push_back(offsets_.back() + bytes);
  }
  // Reserve the planned capacity now, while allocation failures can still
  // trigger a smaller residency plan. No checkpoint data is read here.
  LayerImports imports = LayerImports::None;
  if (!pinned_) {
    mapping_ = checkpoint.retain_mapping();
    mapping_bytes_ = checkpoint.file_size();
    if (!use_ram_ && DirectStorageArena::enabled(checkpoint)) {
      imports = plan.resizable && !force_direct_storage()
                    ? plan_layer_imports(offsets_.back(), slots_ * slot_bytes_, plan.import_headroom)
                    : LayerImports::All;
      direct_ = imports != LayerImports::None;
      if (imports != LayerImports::All && std::getenv("SLOPFAB_PROFILE"))
        std::fprintf(stderr, "%s DirectStorage preflight: %zu retained bytes, %zu slot bytes, "
                     "%zu bytes spare, %s\n", name_, offsets_.back(), slots_ * slot_bytes_,
                     plan.import_headroom, direct_ ? "importing slots only" : "using CUDA staging");
    }
    if (imports != LayerImports::All || ram_budget_)
      read_files_ = open_readers(checkpoint, plan.single_pass || !slots_ || ram_budget_ != 0);
  }
  independent_ = plan.resizable && imports != LayerImports::All;
  reserve_prefix(checkpoint);
  for (size_t i = 0; i < slots_; ++i)
    reserve_slot(slot_[i], checkpoint, slot_bytes_);
  if (std::getenv("SLOPFAB_PROFILE") || std::getenv("SLOPFAB_DIRECTSTORAGE"))
    std::fprintf(stderr, "%s layer stream: %zu retained, %zu FIFO slots, %s\n", name_,
                 loaded_.size(), slots_,
                 pinned_ || (use_ram_ && !single_pass_) ? "RAM"
                 : direct_           ? "DirectStorage"
                                     : "chunked staging");
}

void LayerStream::reserve_slot(Slot& slot, const SafeTensors& checkpoint, size_t bytes,
                               bool allow_direct) {
  if (direct_ && allow_direct) {
    slot.arena = DirectStorageArena::create(checkpoint, bytes);
    direct_ = bool(slot.arena);
  }
  if (!slot.arena)
    slot.buffer.allocate(bytes);
  if (!slot.ready)
    SLOPFAB_CUDA_CHECK(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming));
  if (!slot.consumed)
    SLOPFAB_CUDA_CHECK(cudaEventCreateWithFlags(&slot.consumed, cudaEventDisableTiming));
}

void LayerStream::reserve_prefix(const SafeTensors& checkpoint) {
  if (!independent_) {
    if (offsets_.back() && !resident_.data())
      reserve_slot(resident_, checkpoint, offsets_.back());
    return;
  }
  while (prefix_.size() < loaded_.size()) {
    const auto i = prefix_.size();
    auto slot = std::make_unique<Slot>();
    reserve_slot(*slot, checkpoint, offsets_[i + 1] - offsets_[i], false);
    prefix_.push_back(std::move(slot));
  }
}

void LayerStream::release_resident(size_t bytes) {
  if (active_)
    throw std::logic_error("cannot resize a layer stream during a forward");
  SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(compute_));
  copy_.synchronize();
  if (independent_) {
    const auto used = offsets_[prefix_.size()];
    while (!prefix_.empty() && used - offsets_[prefix_.size()] < bytes) {
      prefix_.pop_back();
      loaded_[prefix_.size()] = false;
    }
    return;
  }
  resident_.arena.reset();
  resident_.buffer.reset();
  std::fill(loaded_.begin(), loaded_.end(), false);
}

// One worker owns all pending host fills. The upload thread can move a
// predicted or demanded layer to the front without waiting for intervening
// layers. A published buffer is immutable until the stream drains.
struct LayerStream::ReadAhead {
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<size_t> pending;
  std::atomic<size_t> consumed{0};
  size_t requested = LayerFifo::missing;
  std::thread worker;
  std::atomic<bool> stop{false};

  void wait(size_t layer) {
    std::unique_lock lock(mutex);
    if (pending[layer]) {
      requested = layer;
      changed.wait(lock, [&] { return !pending[layer]; });
    }
  }

  ~ReadAhead() {
    stop = true;
    if (worker.joinable())
      worker.join();
  }
};

void LayerStream::resize(const SafeTensors& checkpoint, const std::vector<size_t>& sizes,
                         size_t retained, size_t slot_bytes, size_t host_bytes) {
  if (checkpoint.mapping_base() != mapping_.get() || sizes.size() != ranges.size() ||
      retained > sizes.size() || (retained < sizes.size() && !slot_bytes))
    throw std::logic_error("incompatible layer stream resize");
  const bool was_direct = direct_;
  if (retained != loaded_.size()) {
    read_ahead_.reset();
    if (!independent_)
      release_resident(SIZE_MAX);
    else if (retained < prefix_.size())
      release_resident(offsets_[prefix_.size()] - offsets_[retained]);
    if (retained > loaded_.size()) {
      // These layers now have permanent GPU slices. Don't count redundant
      // host copies against the remaining streamed layers' budget.
      copy_.synchronize();
      for (size_t i = loaded_.size(); i < retained; ++i) {
        host_bytes_ -= host_[i].size();
        host_[i].reset();
      }
    }
    offsets_.assign(1, 0);
    for (size_t i = 0; i < retained; ++i)
      offsets_.push_back(offsets_.back() + sizes[i]);
    loaded_.resize(retained, false);
    // Keep previous host hits. Count them against the new suffix budget.
    const size_t cached = host_bytes_;
    const size_t limit = available_layer_budget();
    ram_budget_ = std::min(host_bytes, std::max(cached, limit));
    use_ram_ = ram_budget_ >= host_bytes;
    // A formerly resident stack can now have a suffix larger than RAM.
    // Existing independent CUDA slices remain valid. Only the reusable
    // slots need imported heaps for the new disk-backed layers.
    direct_ = !use_ram_ && DirectStorageArena::enabled(checkpoint);
    if (ram_budget_ && read_files_.empty())
      read_files_ = open_readers(checkpoint, true);
  }
  // An unchanged or growing streamed suffix can keep both live slots.
  // Never reuse a slot whose allocation is too small for the new suffix.
  const auto slots = std::min<size_t>(sizes.size() - retained, 2);
  if (slots_ != slots || slot_bytes_ != slot_bytes || (direct_ && !was_direct)) {
    // A speculative upload may still be pending after the last compute.
    copy_.synchronize();
    for (auto& slot : slot_) {
      slot.arena.reset();
      slot.buffer.reset();
    }
    slots_ = slots;
    slot_bytes_ = slot_bytes;
    fifo_ = LayerFifo(std::max<size_t>(1, slots_));
    for (size_t i = 0; i < slots_; ++i)
      reserve_slot(slot_[i], checkpoint, slot_bytes_);
  }
  reserve_prefix(checkpoint);
}

// The worker owns the FIFO. It can submit both slots immediately, then must
// wait for the consumer to record the previous reader's event before reusing
// a slot. The copy stream waits on that event, so the CPU needn't wait for
// the corresponding kernels to finish.
struct LayerStream::Sequential {
  std::mutex mutex;
  std::condition_variable changed;
  size_t submitted = 0, retired = 0;
  Slot* ready[2]{};
  bool stop = false;
  std::exception_ptr error;
  std::thread worker;

  ~Sequential() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    changed.notify_one();
    if (worker.joinable())
      worker.join();
  }
};

size_t LayerStream::uploads() const {
  if (!sequential_)
    return uploads_;
  std::lock_guard lock(sequential_->mutex);
  return sequential_->submitted;
}

LayerStream::~LayerStream() {
  if (read_ahead_)
    read_ahead_->stop = true;
  sequential_.reset();
  read_ahead_.reset();
  cudaStreamSynchronize(compute_);
  cudaStreamSynchronize(copy_.get());
  if (predictions_ && std::getenv("SLOPFAB_PROFILE"))
    std::fprintf(stderr, "%s next layer: %zu/%zu predictions correct, %zu uploads\n", name_, hits_,
                 predictions_, uploads_);
}

void LayerStream::fill_stage(void* dst, const void* src, size_t bytes) const {
  read_stage(read_files_, mapping_.get(), mapping_bytes_, dst, src, bytes);
}

static size_t layer_extent(const std::vector<LayerRange>& records, size_t capacity) {
  if (records.empty())
    throw std::logic_error("missing layer ranges");
  size_t extent = 0;
  for (const auto& r : records) {
    if (r.offset > capacity || r.bytes > capacity - r.offset)
      throw std::out_of_range("layer upload exceeds slot");
    extent = std::max(extent, r.offset + r.bytes);
  }
  return extent;
}

void LayerStream::pack_layer(size_t layer, size_t extent) {
  cuda::PinnedBuffer<uint8_t> packed(extent);
  for (const auto& r : ranges[layer]) {
    auto* target = packed.get() + r.offset;
    if (r.convert)
      r.convert(target);
    else if (r.mapped)
      fill_stage(target, r.source, r.bytes);
    else
      std::memcpy(target, r.source, r.bytes);
  }
  host_[layer] = std::move(packed);
  host_bytes_ += extent;
}

void LayerStream::start_read_ahead() {
  if (read_ahead_ || !slots_ || !mapping_ || ram_budget_ <= host_bytes_)
    return;
  auto state = std::make_unique<ReadAhead>();
  state->pending.resize(ranges.size());
  const size_t host_bytes_at_start = host_bytes_;
  size_t remaining = ram_budget_ - host_bytes_at_start;
  size_t count = 0;
  for (size_t i = loaded_.size(); i < ranges.size(); ++i) {
    if (host_[i].get() || ranges[i].empty())
      continue;
    const size_t bytes = layer_extent(ranges[i], slot_bytes_);
    if (bytes && bytes <= remaining) {
      state->pending[i] = bytes;
      remaining -= bytes;
      ++count;
    }
  }
  if (!count)
    return;
  int device;
  SLOPFAB_CUDA_CHECK(cudaGetDevice(&device));
  try {
    state->worker = std::thread([this, s = state.get(), device] {
      if (single_pass_) {
        // The mapped file is the RAM buffer for one-shot encoders. Avoid
        // pinning a second encoder-sized copy that will never be reused.
        // Demand reads go straight to bounded DMA scratch without waiting
        // for advisory I/O. Only the worker reads ahead of the live cursor.
        for (size_t i = 1; i < ranges.size() && !s->stop; ++i) {
          if (!s->pending[i] || i < s->consumed)
            continue;
          for (const auto& r : ranges[i]) {
            if (s->stop || i < s->consumed)
              break;
            if (r.mapped)
              prefetch_mapped_range(mapping_.get(), mapping_bytes_, r.source, r.bytes);
          }
        }
        return;
      }
      try {
        SLOPFAB_CUDA_CHECK(cudaSetDevice(device));
        size_t cursor = 0;
        std::unique_lock lock(s->mutex);
        while (!s->stop) {
          while (cursor < ranges.size() && !s->pending[cursor])
            ++cursor;
          if (cursor == ranges.size())
            break;
          const auto i = s->requested == LayerFifo::missing ? cursor : s->requested;
          const auto bytes = s->pending[i];
          lock.unlock();
          // Other stacks may have started since the reservation.
          if (!fits_layer_ram(bytes, cuda::available_host_memory()))
            break;
          pack_layer(i, bytes);
          lock.lock();
          s->pending[i] = 0;
          if (s->requested == i)
            s->requested = LayerFifo::missing;
          s->changed.notify_one();
        }
      } catch (...) {
        // Prefetch is optional. Retry any unfilled layer through the normal
        // uploader, which also propagates a required conversion failure.
        (void)cudaGetLastError();
      }
      std::lock_guard lock(s->mutex);
      std::fill(s->pending.begin(), s->pending.end(), 0);
      s->changed.notify_one();
    });
  } catch (const std::system_error&) {
    return;
  }
  if (std::getenv("SLOPFAB_PROFILE"))
    std::fprintf(stderr, "%s RAM prefetch (%s): %zu of %zu streamed layers, %zu bytes, overflow: %s\n",
                 name_, single_pass_ ? "file cache" : "pinned", count,
                 ranges.size() - loaded_.size(), ram_budget_ - host_bytes_at_start - remaining,
                 direct_ ? "DirectStorage" : "chunked staging");
  read_ahead_ = std::move(state);
}

void LayerStream::upload(size_t layer, Slot& slot) {
  const auto& records = ranges.at(layer);
  const bool keep = layer < loaded_.size();
  const size_t offset = keep && !independent_ ? offsets_[layer] : 0;
  const size_t capacity = keep ? offsets_[layer + 1] - offsets_[layer] : slot_bytes_;
  const size_t extent = layer_extent(records, capacity);
  bool staged = false;
  if (read_ahead_) {
    if (single_pass_) {
      read_ahead_->consumed = layer + 1;
      staged = read_ahead_->pending[layer] != 0;
    } else {
      read_ahead_->wait(layer);
    }
  }
  auto& cache = host_[layer];

  const size_t allocation = keep ? offsets_.back() : slot_bytes_;
  if (!slot.data())
    slot.buffer.allocate(allocation);
  const bool from_disk = direct_ && slot.arena && !cache.get() && !staged;
  if (from_disk) {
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

  // Cold mapped I/O otherwise faults in one page at a time. Hint only this
  // layer's source ranges, after its predecessor has started computing.
  if ((!from_disk || !direct_) && mapping_ && !cache.get() && read_files_.empty())
    for (const auto& r : records)
      if (r.mapped)
        prefetch_mapped_range(mapping_.get(), mapping_bytes_, r.source, r.bytes);
  if (!keep && !single_pass_ && use_ram_ && !read_ahead_ && !cache.get()) {
    try {
      pack_layer(layer, extent);
    } catch (const cuda::Error& e) {
      if (e.status() != cudaErrorMemoryAllocation)
        throw;
      (void)cudaGetLastError();
      use_ram_ = false;
    }
  }
  auto* dst = slot.data() + offset;
  if (cache.get()) {
    SLOPFAB_CUDA_CHECK(
        cudaMemcpyAsync(dst, cache.get(), extent, cudaMemcpyHostToDevice, copy_.get()));
  } else {
    for (const auto& r : records) {
      if (from_disk && direct_ && r.mapped)
        continue;
      if (r.convert) {
        std::vector<uint8_t> converted(r.bytes);
        r.convert(converted.data());
        uploader_.copy(dst + r.offset, converted.data(), r.bytes, false);
      } else if (pinned_)
        SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(dst + r.offset, r.source, r.bytes,
                                           cudaMemcpyHostToDevice, copy_.get()));
      else if (r.mapped && !read_files_.empty())
        uploader_.stage(dst + r.offset, r.source, r.bytes,
                        [this](void* target, const void* src, size_t bytes) {
                          fill_stage(target, src, bytes);
                        });
      else
        uploader_.copy(dst + r.offset, r.source, r.bytes, false);
    }
  }
  // Expand in reverse so a write cannot clobber unread input. A bounded
  // device scratch buffer protects the current chunk from overlapping reads.
  for (const auto& r : records) {
    if (r.widen == DType::kUnknown)
      continue;
    if (r.bytes > (capacity - r.offset) / 2)
      throw std::logic_error("insufficient space to widen a layer tensor");
    if (!widen_scratch_.size())
      widen_scratch_.allocate(1u << 20);
    size_t end = r.bytes / sizeof(uint16_t);
    while (end) {
      const auto count = std::min(end, widen_scratch_.size());
      end -= count;
      SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(widen_scratch_.get(), dst + r.offset + end * 2,
                                         count * 2, cudaMemcpyDeviceToDevice, copy_.get()));
      auto* out = reinterpret_cast<float*>(dst + r.offset) + end;
      if (r.widen == DType::kF16)
        cuda::launch_widen_f16(widen_scratch_.get(), out, count, copy_.get());
      else
        cuda::launch_widen_bf16(reinterpret_cast<const __nv_bfloat16*>(widen_scratch_.get()),
                                out, count, copy_.get());
    }
  }
  SLOPFAB_CUDA_CHECK(cudaEventRecord(slot.ready, copy_.get()));
  ++uploads_;
}

LayerStream::Slot& LayerStream::ensure(size_t layer) {
  if (layer >= ranges.size())
    throw std::out_of_range("invalid layer request");
  if (layer < loaded_.size()) {
    if (independent_ ? layer >= prefix_.size() : !resident_.data())
      throw std::logic_error("resume the layer stream before use");
    auto& slot = independent_ ? *prefix_[layer] : resident_;
    if (!loaded_[layer]) {
      upload(layer, slot);
      loaded_[layer] = true;
    }
    return slot;
  }
  const size_t index = fifo_.ensure(layer, [&](size_t i) {
    upload(layer, slot_[i]);
  });
  return slot_[index];
}

void LayerStream::begin_pass(bool reuse, size_t skip_begin, size_t skip_end) {
  sequential_.reset();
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
  start_read_ahead();
  prefetch(model_.predict());
}

void LayerStream::begin_sequential_pass() {
  // Start only on a fresh two-slot FIFO. Later passes can contain hits,
  // which change the eviction order and require the ordinary scheduler.
  if (sequential_ || slots_ != 2 || !loaded_.empty() || (direct_ && !ram_budget_) || uploads_)
    return begin_pass();
  start_read_ahead();
  int device;
  SLOPFAB_CUDA_CHECK(cudaGetDevice(&device));
  auto state = std::make_unique<Sequential>();
  try {
    state->worker = std::thread([this, s = state.get(), device] {
      try {
        SLOPFAB_CUDA_CHECK(cudaSetDevice(device));
        for (size_t i = 0; i < ranges.size(); ++i) {
          std::unique_lock lock(s->mutex);
          s->changed.wait(lock, [&] { return s->stop || i < s->retired + 2; });
          if (s->stop)
            return;
          lock.unlock();
          auto& slot = ensure(i);
          lock.lock();
          s->ready[i % 2] = &slot;
          ++s->submitted;
          s->changed.notify_one();
        }
      } catch (...) {
        std::lock_guard lock(s->mutex);
        s->error = std::current_exception();
        s->changed.notify_one();
      }
    });
  } catch (const std::system_error&) {
    return begin_pass();
  }
  sequential_ = std::move(state);
  if (std::getenv("SLOPFAB_PROFILE"))
    std::fprintf(stderr, "%s background upload: %zu layers through two slots\n", name_, ranges.size());
}

void LayerStream::prefetch(size_t layer) {
  if (reuse_ && layer >= skip_begin_ && layer < skip_end_)
    layer = skip_end_;
  if (layer >= ranges.size())
    return;
  ensure(layer);
  predicted_ = layer;
}

uint8_t* LayerStream::acquire(size_t layer, size_t next) {
  if (sequential_) {
    auto& s = *sequential_;
    std::unique_lock lock(s.mutex);
    if (active_ || layer != s.retired || layer >= ranges.size())
      throw std::logic_error("non-sequential encoder layer request");
    s.changed.wait(lock, [&] { return s.submitted > layer || s.error; });
    if (s.submitted <= layer)
      std::rethrow_exception(s.error);
    active_ = s.ready[layer % 2];
    SLOPFAB_CUDA_CHECK(cudaStreamWaitEvent(compute_, active_->ready, 0));
    return active_->data();
  }
  auto& slot = ensure(layer);
  SLOPFAB_CUDA_CHECK(cudaStreamWaitEvent(compute_, slot.ready, 0));
  if (!predictions_ && std::getenv("SLOPFAB_PROFILE"))
    std::fprintf(stderr, "%s first layer %zu queued after %zu of %zu layer uploads\n", name_, layer,
                 uploads_, ranges.size());
  if (predicted_ != LayerFifo::missing) {
    ++predictions_;
    hits_ += predicted_ == layer;
    predicted_ = LayerFifo::missing;
  }
  active_ = &slot;
  successor_ = next;
  if (next == LayerFifo::missing)
    model_.observe(layer, reuse_);
  return slot.data() + (!independent_ && layer < loaded_.size() ? offsets_[layer] : 0);
}

void LayerStream::predict_next(size_t layer) {
  // Record the last reader on its own slot. Recording on eviction would
  // serialize the transfer behind unrelated compute on the other slot.
  SLOPFAB_CUDA_CHECK(cudaEventRecord(active_->consumed, compute_));
  active_ = nullptr;
  if (sequential_) {
    std::lock_guard lock(sequential_->mutex);
    ++sequential_->retired;
    sequential_->changed.notify_one();
    return;
  }
  // The consumer just queued this layer. Refill the previous reader's
  // slot behind its own event, including after an out-of-order cache hit.
  if (layer >= loaded_.size())
    fifo_.reading(layer);
  if (successor_ != LayerFifo::missing)
    prefetch(successor_);
  else if (layer + 1 < ranges.size())
    prefetch(model_.predict());
}

// Only the producer accesses the stream and its shared staging slots. A
// pointer is published after its transfer completes, so consumers need no
// stream operations or speculative predictions on subsequent traversals.
struct LayerWeights::Producer {
  std::atomic<bool> stop{false};
  std::vector<std::shared_future<uint8_t*>> ready;
  std::thread worker;

  ~Producer() {
    stop = true;
    if (worker.joinable())
      worker.join();
  }
};

LayerWeights::LayerWeights(size_t count) : sizes_(count), ranges_(count) {
}

LayerWeights::~LayerWeights() = default;

void LayerWeights::prefetch_resident() {
  if (!stream_)
    throw std::logic_error("reserve layer weights before prefetching");
  auto& stream = *stream_;
  if (producer_ || stream.slots_ || stream.direct_ || stream.uploads_ || sizes_.empty())
    return;
  int device;
  SLOPFAB_CUDA_CHECK(cudaGetDevice(&device));
  auto producer = std::make_unique<Producer>();
  std::vector<std::promise<uint8_t*>> layers(sizes_.size());
  for (auto& layer : layers)
    producer->ready.emplace_back(layer.get_future().share());
  try {
    producer->worker = std::thread([&stream, device, state = producer.get(),
                                    layers = std::move(layers)]() mutable {
      size_t i = 0;
      try {
        SLOPFAB_CUDA_CHECK(cudaSetDevice(device));
        for (; i < layers.size() && !state->stop; ++i) {
          auto& slot = stream.ensure(i);
          SLOPFAB_CUDA_CHECK(cudaEventSynchronize(slot.ready));
          layers[i].set_value(slot.data() + stream.offsets_[i]);
        }
      } catch (...) {
        for (; i < layers.size(); ++i)
          layers[i].set_exception(std::current_exception());
      }
    });
  } catch (const std::system_error&) {
    return; // Thread resources unavailable. The stream is still untouched.
  }
  if (std::getenv("SLOPFAB_PROFILE"))
    std::fprintf(stderr, "%s background upload: %zu resident layers\n", stream.name_, sizes_.size());
  producer_ = std::move(producer);
}

void LayerWeights::add(size_t layer, const std::string& key, const void* src, size_t bytes,
                       std::function<void(void*)> convert) {
  auto& size = sizes_.at(layer);
  if (!bytes || (!src && !convert) || size > std::numeric_limits<size_t>::max() - 255 ||
      bytes > std::numeric_limits<size_t>::max() - size - 255)
    throw std::invalid_argument("invalid layer tensor: " + key);
  if (!slices_.emplace(key, Slice{layer, size}).second)
    throw std::invalid_argument("duplicate layer tensor: " + key);
  ranges_[layer].push_back({src, size, bytes, !convert, std::move(convert)});
  size += (bytes + 255) & ~size_t(255);
}

void LayerWeights::add_float(size_t layer, const std::string& key, const TensorView& tensor) {
  if (tensor.dtype == DType::kF32) {
    add(layer, key, tensor.data, tensor.nbytes);
  } else if (tensor.dtype == DType::kF16 || tensor.dtype == DType::kBF16) {
    if (tensor.nbytes > std::numeric_limits<size_t>::max() / 2)
      throw std::overflow_error("oversized layer tensor");
    add(layer, key, tensor.data, 2 * tensor.nbytes);
    auto& record = ranges_.at(layer).back();
    record.bytes = tensor.nbytes;
    record.widen = tensor.dtype;
  } else {
    throw std::invalid_argument("unsupported floating layer tensor: " + key);
  }
}

bool LayerWeights::reserve(const SafeTensors& file, cudaStream_t compute, const char* label,
                           size_t limit, size_t extra, bool single_pass, bool early,
                           size_t compute_reserve) {
  if (producer_)
    throw std::logic_error("cannot replace a prefetched layer stack");
  size_t free = 0, total = 0;
  cuda::memory_info(free, total);
  if (std::getenv("SLOPFAB_PROFILE")) {
    constexpr double mib = 1u << 20;
    std::fprintf(stderr, "%s planner: %.0f/%.0f MiB VRAM free, %.0f MiB RAM available\n",
                 label, free / mib, total / mib, cuda::available_host_memory() / mib);
  }
  // These encoders allocate activations, workspaces and attention buffers
  // after loading. Under pressure keep just the two working slots.
  // Autoregressive decoders can allocate their full KV state and scratch
  // before planning. Only those callers provide an explicit reserve.
  const size_t headroom = compute_reserve == size_t(-1)
                              ? std::max<size_t>(size_t(2) << 30, free / 3)
                              : compute_reserve;
  size_t budget = std::min(limit, free > headroom ? free - headroom : size_t(0));
  if (const char* limit = std::getenv("SLOPFAB_LAYER_VRAM_MIB")) {
    size_t mib = 0;
    const auto parsed = std::from_chars(limit, limit + std::strlen(limit), mib);
    if (parsed.ec != std::errc{} || *parsed.ptr || mib > (std::numeric_limits<size_t>::max() >> 20))
      throw std::invalid_argument("invalid SLOPFAB_LAYER_VRAM_MIB");
    budget = std::min(budget, mib << 20);
  }
  const auto fifo =
      plan_block_offload(sizes_, 0, std::numeric_limits<size_t>::max(), int(sizes_.size()));
  // An explicit zero retention budget always exercises the FIFO, including
  // stacks with one exceptionally large first stage.
  const auto p = (single_pass || budget == 0) && fifo.device_bytes <= free
                     ? fifo
                     : plan_block_offload(sizes_, 0, std::min(free, std::max(budget, fifo.device_bytes)));
  // Large music LMs may fit in INT8 without room for a second BF16 copy.
  // The resident upload only needs the original weights in that case.
  const bool resident = !p.count && p.device_bytes <= budget;
  cache_dense_ = resident && extra <= budget - p.device_bytes;
  if (early && !resident)
    return false;
  LayerPlan plan;
  plan.retained.assign(sizes_.begin(), sizes_.begin() + p.first);
  plan.plan_ram(p.host_bytes ? p.host_bytes : p.device_bytes);
  plan.single_pass = single_pass;
  if (!file.retain_mapping()) {
    // A caller may destroy borrowed tensor bytes immediately after load.
    for (auto& layer : ranges_)
      for (auto& r : layer) {
        owned_.emplace_back(r.bytes);
        if (r.convert) {
          r.convert(owned_.back().data());
          r.convert = {};
        } else
          std::memcpy(owned_.back().data(), r.source, r.bytes);
        r.source = owned_.back().data();
        r.mapped = false;
      }
    plan.use_ram = false;
    plan.ram_budget = 0;
  }
  try {
    stream_ =
        std::make_unique<LayerStream>(compute, file, sizes_.size(), p.slot_bytes, false, label, plan);
  } catch (const cuda::Error& e) {
    // Other GPU users may have claimed memory since the budget check.
    // Replan on demand instead of failing an optional early reservation.
    if (!early || e.status() != cudaErrorMemoryAllocation)
      throw;
    (void)cudaGetLastError();
    return false;
  }
  stream_->ranges = std::move(ranges_);
  return true;
}

void LayerWeights::begin_pass(bool sequential) {
  base_ = nullptr;
  if (sequential && !producer_)
    stream_->begin_sequential_pass();
  else if (!producer_)
    stream_->begin_pass();
}

void LayerWeights::acquire(size_t layer, size_t next) {
  base_ = producer_ ? producer_->ready.at(layer).get() : stream_->acquire(layer, next);
  current_ = layer;
}

const void* LayerWeights::find(const std::string& key) const {
  auto it = slices_.find(key);
  if (it == slices_.end())
    return nullptr;
  if (!base_ || it->second.layer != current_)
    throw std::logic_error("inactive layer tensor: " + key);
  return base_ + it->second.offset;
}

void LayerWeights::finish() {
  base_ = nullptr;
  if (!producer_)
    stream_->predict_next(current_);
}

} // namespace slopfab::dit
