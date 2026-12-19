#include "direct_storage.h"

#ifndef SLOPFAB_WITH_DIRECTSTORAGE
namespace slopfab::dit {
bool DirectStorageArena::enabled(const SafeTensors&) {
  return false;
}

std::unique_ptr<DirectStorageArena> DirectStorageArena::create(const SafeTensors&, size_t) {
  return {};
}

void DirectStorageReader::enable(const SafeTensors&) {
}

std::unique_ptr<DirectStorageArena> DirectStorageReader::read(const SafeTensors&, const void*,
                                                              size_t) {
  return {};
}

DirectStorageReader::~DirectStorageReader() = default;
} // namespace slopfab::dit
#else

#include "slopfab/cuda/device.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

namespace slopfab::dit {
namespace {
void check_cuda(cudaError_t result) {
  if (result != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(cudaGetErrorString(result));
  }
}

std::unique_ptr<storage::Queue> open_queue() {
  int gpu;
  cudaDeviceProp properties{};
  check_cuda(cudaGetDevice(&gpu));
  check_cuda(cudaGetDeviceProperties(&properties, gpu));
  return storage::Queue::create(properties.luid);
}

class SharedArena final : public DirectStorageArena {
public:
  ~SharedArena() override {
    if (ptr_)
      cudaFree(ptr_);
    if (memory_)
      cudaDestroyExternalMemory(memory_);
  }

  void open(const SafeTensors& checkpoint, size_t bytes) {
    queue_ = open_queue();
    map(*queue_, checkpoint, bytes);
  }

  void map(storage::Queue& queue, const SafeTensors& checkpoint, size_t bytes) {
    cuda::check_device_allocation(bytes);
    queue.prepare(checkpoint, bytes);
    cudaExternalMemoryHandleDesc external{};
    external.type = cudaExternalMemoryHandleTypeD3D12Heap;
    external.handle.win32.handle = queue.handle();
    external.size = queue.allocation_size();
    check_cuda(cudaImportExternalMemory(&memory_, &external));
    cudaExternalMemoryBufferDesc mapping{};
    mapping.size = bytes;
    void* ptr = nullptr;
    check_cuda(cudaExternalMemoryGetMappedBuffer(&ptr, memory_, &mapping));
    ptr_ = static_cast<uint8_t*>(ptr);
  }

  uint8_t* data() const override {
    return ptr_;
  }

  void defer(uint8_t* dst, const void* src, size_t bytes) override {
    queue_->defer(reinterpret_cast<uintptr_t>(dst) - reinterpret_cast<uintptr_t>(ptr_), src, bytes);
    total_ += bytes;
    ++tensors_;
  }

  bool finish(bool reuse) override {
    const bool success = queue_->finish(reuse);
    if (!success || !reuse)
      queue_.reset();
    if (success && !reported_ && storage::tracing()) {
      std::fprintf(stderr, "DirectStorage: %zu bytes in %zu tensors loaded into CUDA arena%s\n",
                   total_, tensors_, reuse ? " (first streaming batch)" : "");
      reported_ = true;
    }
    total_ = tensors_ = 0;
    return success;
  }

private:
  std::unique_ptr<storage::Queue> queue_;
  bool reported_ = false;
  size_t total_ = 0, tensors_ = 0;
  cudaExternalMemory_t memory_ = nullptr;
  uint8_t* ptr_ = nullptr;
};
} // namespace

bool DirectStorageArena::enabled(const SafeTensors& checkpoint) {
  return storage::enabled(checkpoint);
}

void DirectStorageReader::enable(const SafeTensors& checkpoint) {
  if (queue_ || disabled_ || !storage::enabled(checkpoint))
    return;
  try {
    queue_ = open_queue();
  } catch (const std::runtime_error& e) {
    disabled_ = true;
    if (storage::tracing())
      std::fprintf(stderr, "slopfab: CUDA DirectStorage unavailable (%s), using staging\n",
                   e.what());
  }
}

std::unique_ptr<DirectStorageArena> DirectStorageReader::read(const SafeTensors& checkpoint,
                                                              const void* src, size_t bytes) {
  if (!queue_ || bytes < (1u << 20))
    return {};
  // Converted host data and small tensors use ordinary CUDA copies.
  const auto offset =
      reinterpret_cast<uintptr_t>(src) - reinterpret_cast<uintptr_t>(checkpoint.mapping_base());
  if (offset > checkpoint.file_size() || bytes > checkpoint.file_size() - offset)
    return {};
  try {
    auto result = std::make_unique<SharedArena>();
    result->map(*queue_, checkpoint, bytes);
    queue_->defer(0, src, bytes);
    if (queue_->finish()) {
      bytes_ += bytes;
      ++reads_;
      return result;
    }
  } catch (const std::runtime_error& e) {
    if (storage::tracing())
      std::fprintf(stderr, "slopfab: CUDA DirectStorage failed (%s), using staging\n", e.what());
  }
  queue_.reset();
  disabled_ = true;
  return {};
}

DirectStorageReader::~DirectStorageReader() {
  if (reads_ && storage::tracing())
    std::fprintf(stderr, "DirectStorage: %zu bytes in %zu CUDA text weight ranges\n", bytes_,
                 reads_);
}

std::unique_ptr<DirectStorageArena> DirectStorageArena::create(const SafeTensors& checkpoint,
                                                               size_t bytes) {
  if (!bytes || !enabled(checkpoint))
    return {};
  try {
    auto result = std::make_unique<SharedArena>();
    result->open(checkpoint, bytes);
    return result;
  } catch (const std::runtime_error& e) {
    if (storage::tracing())
      std::fprintf(stderr, "slopfab: DirectStorage unavailable (%s), using CUDA upload\n",
                   e.what());
    return {};
  }
}
} // namespace slopfab::dit
#endif
