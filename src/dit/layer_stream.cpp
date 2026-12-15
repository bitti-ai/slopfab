#include "layer_stream.h"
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
                         size_t slot_bytes, bool pinned, const char* name)
    : ranges(count), name_(name), slots_(std::min<size_t>(count, 2)), slot_bytes_(slot_bytes),
      pinned_(pinned), model_(count), fifo_(slots_), compute_(compute),
      uploader_(copy_.get(), nullptr, 8u << 20) {
  if (!pinned_) {
    mapping_ = checkpoint.retain_mapping();
    direct_ = DirectStorageArena::enabled(checkpoint);
    for (size_t i = 0; direct_ && i < slots_; ++i) {
      slot_[i].arena = DirectStorageArena::create(checkpoint, slot_bytes_);
      direct_ = bool(slot_[i].arena);
    }
  }
  for (size_t i = 0; i < slots_; ++i) {
    auto& slot = slot_[i];
    if (!direct_) {
      slot.arena.reset();
      slot.buffer.allocate(slot_bytes_);
    }
    SLOPFAB_CUDA_CHECK(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming));
    SLOPFAB_CUDA_CHECK(cudaEventCreateWithFlags(&slot.consumed, cudaEventDisableTiming));
  }
  if (std::getenv("SLOPFAB_PROFILE") || std::getenv("SLOPFAB_DIRECTSTORAGE"))
    std::fprintf(stderr, "%s layer stream: %zu FIFO slots, %s\n", name_, slots_,
                 pinned_   ? "RAM"
                 : direct_ ? "DirectStorage"
                           : "chunked staging");
}

LayerStream::~LayerStream() {
  cudaStreamSynchronize(compute_);
  cudaStreamSynchronize(copy_.get());
  if (std::getenv("SLOPFAB_PROFILE"))
    std::fprintf(stderr, "%s next layer: %zu/%zu predictions correct\n", name_, hits_,
                 predictions_);
}

void LayerStream::upload(size_t layer, Slot& slot) {
  const auto& records = ranges.at(layer);
  if (records.empty())
    throw std::logic_error("missing layer ranges");
  for (const auto& r : records)
    if (r.offset > slot_bytes_ || r.bytes > slot_bytes_ - r.offset)
      throw std::out_of_range("layer upload exceeds slot");

  if (!slot.data())
    slot.buffer.allocate(slot_bytes_);
  if (direct_) {
    // DirectStorage cannot wait on CUDA stream events. Also retire any
    // speculative upload that was never consumed (including converted data).
    SLOPFAB_CUDA_CHECK(cudaEventSynchronize(slot.consumed));
    SLOPFAB_CUDA_CHECK(cudaEventSynchronize(slot.ready));
    for (const auto& r : records)
      if (r.mapped)
        slot.arena->defer(slot.data() + r.offset, r.source, r.bytes);
    if (!slot.arena->finish(true)) {
      // Only this destination was corrupted. Keep the other slot and its
      // readers intact. Future CUDA copies may use its imported allocation.
      direct_ = false;
      slot.arena.reset();
      slot.buffer.allocate(slot_bytes_);
    }
  } else {
    SLOPFAB_CUDA_CHECK(cudaStreamWaitEvent(copy_.get(), slot.consumed, 0));
  }
  for (const auto& r : records) {
    if (direct_ && r.mapped)
      continue;
    if (pinned_)
      SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(slot.data() + r.offset, r.source, r.bytes,
                                         cudaMemcpyHostToDevice, copy_.get()));
    else
      uploader_.copy(slot.data() + r.offset, r.source, r.bytes, false);
  }
  SLOPFAB_CUDA_CHECK(cudaEventRecord(slot.ready, copy_.get()));
}

size_t LayerStream::ensure(size_t layer) {
  return fifo_.ensure(layer, [&](size_t i) {
    upload(layer, slot_[i]);
  });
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
  auto& slot = slot_[ensure(layer)];
  SLOPFAB_CUDA_CHECK(cudaStreamWaitEvent(compute_, slot.ready, 0));
  if (predicted_ != LayerFifo::missing) {
    ++predictions_;
    hits_ += predicted_ == layer;
    predicted_ = LayerFifo::missing;
  }
  active_ = &slot;
  model_.observe(layer, reuse_);
  return slot.data();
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
