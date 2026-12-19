#include "slopfab/cuda/device.h"
#include "../core/memory_budget.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <mutex>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif

namespace slopfab::cuda {

namespace {
size_t private_host_bytes() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS_EX counts{};
  if (K32GetProcessMemoryInfo(GetCurrentProcess(),
                              reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counts), sizeof(counts)))
    return counts.PrivateUsage;
#elif defined(__linux__)
  if (auto* file = std::fopen("/proc/self/status", "r")) {
    char line[256];
    size_t kib = 0;
    while (std::fgets(line, sizeof(line), file)) {
      if (std::sscanf(line, "RssAnon: %zu kB", &kib) == 1) {
        std::fclose(file);
        return kib << 10;
      }
    }
    std::fclose(file);
  }
#endif
  throw std::runtime_error("cannot measure process memory for SLOPFAB_DEBUG_RAM_MIB");
}

void check_budget(size_t bytes, size_t free, const char* name) {
  if (bytes > free)
    throw Error(cudaErrorMemoryAllocation, std::string(name) + " exceeded: requested " +
                std::to_string(bytes) + " bytes with " + std::to_string(free) + " available");
}
} // namespace

size_t available_host_memory() {
  size_t available = 0;
#ifdef _WIN32
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status))
    available = std::min(status.ullAvailPhys, status.ullAvailPageFile);
#elif defined(_SC_AVPHYS_PAGES)
  const long pages = sysconf(_SC_AVPHYS_PAGES);
  const long page = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page > 0)
    available = size_t(pages) * page;
#endif
  const auto limit = memory::ram_limit();
  return limit ? memory::remaining(available, private_host_bytes(), limit) : available;
}

void memory_info(size_t& free, size_t& total) {
  SLOPFAB_CUDA_CHECK(cudaMemGetInfo(&free, &total));
  if (const auto limit = memory::vram_limit()) {
    free = memory::remaining(free, total - free, limit);
    total = std::min(total, limit);
  }
}

void check_device_allocation(size_t bytes) {
  if (const auto limit = memory::vram_limit()) {
    size_t free = 0, total = 0;
    SLOPFAB_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    check_budget(bytes, memory::remaining(free, total - free, limit), "SLOPFAB_DEBUG_VRAM_MIB");
  }
}

void check_host_allocation(size_t bytes) {
  if (memory::ram_limit())
    check_budget(bytes, available_host_memory(), "SLOPFAB_DEBUG_RAM_MIB");
}

void check(cudaError_t status, const char* expr, const char* file, int line) {
  if (status == cudaSuccess)
    return;
  // Strip the directory prefix so messages stay readable.
  const char* base = file;
  for (const char* p = file; *p != '\0'; ++p) {
    if (*p == '/' || *p == '\\')
      base = p + 1;
  }
  throw Error(status, "cuda: " + std::string(cudaGetErrorName(status)) + ": " +
                           cudaGetErrorString(status) + "\n  at " + base + ":" +
                           std::to_string(line) + "\n  in " + expr);
}

int device_count() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  // No driver or no device is a legitimate state to report, not an error to
  // throw from: the CLI needs to print a helpful message instead.
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver)
    return 0;
  SLOPFAB_CUDA_CHECK(status);
  return count;
}

DeviceInfo query_device(int index) {
  cudaDeviceProp props{};
  SLOPFAB_CUDA_CHECK(cudaGetDeviceProperties(&props, index));

  DeviceInfo info;
  info.index = index;
  info.name = props.name;
  info.major = props.major;
  info.minor = props.minor;
  info.total_memory = props.totalGlobalMem;
  info.multiprocessors = props.multiProcessorCount;
  info.max_threads_per_block = props.maxThreadsPerBlock;
  info.shared_memory_per_block = props.sharedMemPerBlock;

  const int cc = info.compute_capability();
  info.supports_bf16 = cc >= 80;
  info.supports_fp8 = cc >= 89;
  info.supports_fp4 = cc >= 100;

  // Free memory is only meaningful for the current device, so query it after
  // switching; restore the previous device to avoid surprising the caller.
  int previous = 0;
  SLOPFAB_CUDA_CHECK(cudaGetDevice(&previous));
  if (cudaSetDevice(index) == cudaSuccess) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
      info.free_memory = free_bytes;
    }
    SLOPFAB_CUDA_CHECK(cudaSetDevice(previous));
  }
  return info;
}

void set_device(int index) {
  SLOPFAB_CUDA_CHECK(cudaSetDevice(index));
}

int device_compute_capability(int index) {
  constexpr int kCachedDevices = 64;
  static std::once_flag once[kCachedDevices];
  static int capabilities[kCachedDevices]{};
  if (index < 0)
    throw std::out_of_range("CUDA device index must be non-negative");
  if (index >= kCachedDevices) {
    cudaDeviceProp properties{};
    SLOPFAB_CUDA_CHECK(cudaGetDeviceProperties(&properties, index));
    return properties.major * 10 + properties.minor;
  }
  std::call_once(once[index], [index] {
    cudaDeviceProp properties{};
    SLOPFAB_CUDA_CHECK(cudaGetDeviceProperties(&properties, index));
    capabilities[index] = properties.major * 10 + properties.minor;
  });
  return capabilities[index];
}

int current_device_compute_capability() {
  int device = 0;
  SLOPFAB_CUDA_CHECK(cudaGetDevice(&device));
  return device_compute_capability(device);
}

Stream::Stream() {
  // Non-blocking: a default stream would implicitly synchronise against the
  // legacy NULL stream, silently serialising any future concurrent work.
  SLOPFAB_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
}

Stream::~Stream() {
  destroy();
}

void Stream::destroy() {
  if (stream_ != nullptr) {
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
}

void Stream::synchronize() const {
  if (stream_ != nullptr)
    SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

} // namespace slopfab::cuda
