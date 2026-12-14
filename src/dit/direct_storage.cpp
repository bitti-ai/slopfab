#include "direct_storage.h"

#ifndef SLOPFAB_WITH_DIRECTSTORAGE
namespace slopfab::dit {
bool DirectStorageArena::enabled(const SafeTensors&) {
  return false;
}

std::unique_ptr<DirectStorageArena> DirectStorageArena::create(const SafeTensors&, size_t) {
  return {};
}
} // namespace slopfab::dit
#else

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dstorage.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace slopfab::dit {
namespace {
using Microsoft::WRL::ComPtr;

bool tracing() {
  return std::getenv("SLOPFAB_PROFILE") || std::getenv("SLOPFAB_DIRECTSTORAGE");
}

// Keep the runtime loaded, including when a client repeatedly unloads models.
// Search alongside the calling binary (also works in slopfab.dll) and System32.
decltype(&DStorageGetFactory) factory_function() {
  static const auto get = [] {
    HMODULE caller = nullptr;
    wchar_t path[32768];
    HMODULE dll = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&factory_function), &caller)) {
      const DWORD n = GetModuleFileNameW(caller, path, ARRAYSIZE(path));
      if (n && n < ARRAYSIZE(path)) {
        const auto dir = std::filesystem::path(path).parent_path();
        constexpr DWORD flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
        dll = LoadLibraryExW((dir / L"dstorage.dll").c_str(), nullptr, flags);
        // A C API host (e.g. Python) may live elsewhere. By default the
        // factory looks for the core beside the host executable.
        if (dll && caller != GetModuleHandleW(nullptr))
          LoadLibraryExW((dir / L"dstoragecore.dll").c_str(), nullptr, flags);
      }
    }
    if (!dll)
      dll = LoadLibraryExW(L"dstorage.dll", nullptr,
                           LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    return dll ? reinterpret_cast<decltype(&DStorageGetFactory)>(
                     GetProcAddress(dll, "DStorageGetFactory"))
               : nullptr;
  }();
  return get;
}

void check(HRESULT result, const char* operation) {
  if (FAILED(result)) {
    char message[160];
    std::snprintf(message, sizeof(message), "%s failed (0x%08lx)", operation, result);
    throw std::runtime_error(message);
  }
}

void check_cuda(cudaError_t result) {
  if (result != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(cudaGetErrorString(result));
  }
}

struct Handle {
  HANDLE value = nullptr;

  ~Handle() {
    if (value)
      CloseHandle(value);
  }
};

struct Range {
  size_t file, destination, bytes;
};

class SharedArena final : public DirectStorageArena {
public:
  ~SharedArena() override {
    if (queue_)
      queue_->Close();
    if (ptr_)
      cudaFree(ptr_);
    if (memory_)
      cudaDestroyExternalMemory(memory_);
  }

  void open(const SafeTensors& checkpoint, size_t bytes) {
    int gpu;
    LUID luid{};
    cudaDeviceProp properties{};
    check_cuda(cudaGetDevice(&gpu));
    check_cuda(cudaGetDeviceProperties(&properties, gpu));
    std::memcpy(&luid, properties.luid, sizeof(luid));
    ComPtr<IDXGIFactory4> dxgi;
    ComPtr<IDXGIAdapter1> adapter;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&dxgi)), "DXGI factory");
    check(dxgi->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)), "CUDA adapter lookup");
    ComPtr<ID3D12Device> device;
    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)),
          "D3D12 device");
    if (device->GetNodeCount() != 1)
      throw std::runtime_error("linked D3D12 adapters are unsupported");

    ComPtr<IDStorageFactory> factory;
    check(factory_function()(IID_PPV_ARGS(&factory)), "DirectStorage factory");
    const auto path = std::filesystem::u8path(checkpoint.path());
    check(factory->OpenFile(path.c_str(), IID_PPV_ARGS(&file_)), "checkpoint open");
    BY_HANDLE_FILE_INFORMATION mapped{}, opened{};
    check(file_->GetFileInformation(&opened), "checkpoint identity");
    if (!GetFileInformationByHandle(checkpoint.file_handle(), &mapped) ||
        mapped.dwVolumeSerialNumber != opened.dwVolumeSerialNumber ||
        mapped.nFileIndexLow != opened.nFileIndexLow ||
        mapped.nFileIndexHigh != opened.nFileIndexHigh ||
        mapped.nFileSizeLow != opened.nFileSizeLow || mapped.nFileSizeHigh != opened.nFileSizeHigh)
      throw std::runtime_error("checkpoint does not match mapping");

    // A 1.4 uncompressed queue avoids reserving GPU decompression buffers.
    ComPtr<IDStorageFactory1> factory1;
    if (SUCCEEDED(factory.As(&factory1))) {
      DSTORAGE_QUEUE_DESC1 desc{};
      desc.Capacity = 1024;
      desc.Device = device.Get();
      desc.CompressionFormat = DSTORAGE_COMPRESSION_FORMAT_NONE;
      check(factory1->CreateQueue1(&desc, IID_PPV_ARGS(&queue_)), "file queue");
    } else {
      DSTORAGE_QUEUE_DESC desc{};
      desc.Capacity = 1024;
      desc.Device = device.Get();
      check(factory->CreateQueue(&desc, IID_PPV_ARGS(&queue_)), "file queue");
    }
    check(factory->CreateStatusArray(1, nullptr, IID_PPV_ARGS(&status_)), "status array");
    done_.value = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!done_.value)
      throw std::runtime_error("cannot create completion event");

    D3D12_HEAP_DESC heap{};
    heap.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.Properties.CreationNodeMask = heap.Properties.VisibleNodeMask = 1;
    heap.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
    constexpr size_t alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    heap.SizeInBytes = (bytes + alignment - 1) & ~(alignment - 1);
    check(device->CreateHeap(&heap, IID_PPV_ARGS(&heap_)), "shared weight heap");
    D3D12_RESOURCE_DESC buffer{};
    buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = buffer.SampleDesc.Count = 1;
    buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    // Keep offsets local to a small resource. Some runtime/driver combinations
    // silently wrap large destination offsets despite the 64-bit API field.
    for (size_t offset = 0; offset < bytes; offset += kWindow) {
      buffer.Width = std::min(kWindow, bytes - offset);
      ComPtr<ID3D12Resource> resource;
      check(device->CreatePlacedResource(heap_.Get(), offset, &buffer, D3D12_RESOURCE_STATE_COMMON,
                                         nullptr, IID_PPV_ARGS(&resource)),
            "weight buffer");
      resources_.push_back(std::move(resource));
    }
    Handle shared;
    check(device->CreateSharedHandle(heap_.Get(), nullptr, GENERIC_ALL, nullptr, &shared.value),
          "shared weight handle");
    cudaExternalMemoryHandleDesc external{};
    external.type = cudaExternalMemoryHandleTypeD3D12Heap;
    external.handle.win32.handle = shared.value;
    external.size = heap.SizeInBytes;
    check_cuda(cudaImportExternalMemory(&memory_, &external));
    cudaExternalMemoryBufferDesc mapping{};
    mapping.size = bytes;
    void* ptr = nullptr;
    check_cuda(cudaExternalMemoryGetMappedBuffer(&ptr, memory_, &mapping));
    ptr_ = static_cast<uint8_t*>(ptr);
    capacity_ = bytes;
    base_ = reinterpret_cast<uintptr_t>(checkpoint.mapping_base());
    file_size_ = checkpoint.file_size();
  }

  uint8_t* data() const override {
    return ptr_;
  }

  void defer(uint8_t* dst, const void* src, size_t bytes) override {
    const size_t offset = reinterpret_cast<uintptr_t>(src) - base_;
    const size_t target = reinterpret_cast<uintptr_t>(dst) - reinterpret_cast<uintptr_t>(ptr_);
    if (offset > file_size_ || bytes > file_size_ - offset || target > capacity_ ||
        bytes > capacity_ - target)
      throw std::out_of_range("DirectStorage weight range outside checkpoint or arena");
    if (bytes)
      ranges_.push_back({offset, target, bytes});
  }

  bool finish() override {
    std::sort(ranges_.begin(), ranges_.end(), [](const Range& a, const Range& b) {
      return a.file < b.file;
    });
    size_t total = 0;
    for (auto r : ranges_) {
      while (r.bytes) {
        // Each request must fit the staging buffer, even for a single tensor.
        const auto local = r.destination % kWindow;
        const auto n = static_cast<UINT32>(std::min<size_t>({r.bytes, 8u << 20, kWindow - local}));
        DSTORAGE_REQUEST request{};
        request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
        request.Source.File = {file_.Get(), r.file, n};
        request.Destination.Buffer = {resources_[r.destination / kWindow].Get(), local, n};
        request.UncompressedSize = n;
        queue_->EnqueueRequest(&request);
        r.bytes -= n;
        r.file += n;
        r.destination += n;
        total += n;
      }
    }
    // No CUDA work may access the arena until the entire batch has succeeded.
    queue_->EnqueueStatus(status_.Get(), 0);
    queue_->EnqueueSetEvent(done_.value);
    queue_->Submit();
    const HRESULT result = WaitForSingleObject(done_.value, INFINITE) == WAIT_OBJECT_0
                               ? status_->GetHResult(0)
                               : E_FAIL;
    queue_->Close();
    queue_.Reset();
    file_.Reset();
    status_.Reset();
    // The CUDA import holds the allocation alive. Release the D3D12 views
    // and the exporting heap as soon as the queue has drained.
    resources_.clear();
    heap_.Reset();
    if (FAILED(result)) {
      std::fprintf(stderr, "slopfab: DirectStorage read failed (0x%08lx), retrying via CUDA\n",
                   result);
      return false;
    }
    if (tracing())
      std::fprintf(stderr, "DirectStorage: %zu bytes in %zu tensors loaded into CUDA arena\n",
                   total, ranges_.size());
    ranges_.clear();
    return true;
  }

private:
  Handle done_;
  static constexpr size_t kWindow = 1ull << 30;
  ComPtr<ID3D12Heap> heap_;
  std::vector<ComPtr<ID3D12Resource>> resources_;
  ComPtr<IDStorageFile> file_;
  ComPtr<IDStorageStatusArray> status_;
  ComPtr<IDStorageQueue1> queue_;
  cudaExternalMemory_t memory_ = nullptr;
  uint8_t* ptr_ = nullptr;
  uintptr_t base_ = 0;
  size_t capacity_ = 0, file_size_ = 0;
  std::vector<Range> ranges_;
};
} // namespace

bool DirectStorageArena::enabled(const SafeTensors& checkpoint) {
  const char* option = std::getenv("SLOPFAB_DIRECTSTORAGE");
  if ((option && !std::strcmp(option, "0")) || !checkpoint.mapping_base() ||
      checkpoint.file_size() <= (64u << 20))
    return false;
  if (factory_function())
    return true;
  if (tracing())
    std::fprintf(stderr, "slopfab: DirectStorage runtime unavailable, using CUDA upload\n");
  return false;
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
    if (tracing())
      std::fprintf(stderr, "slopfab: DirectStorage unavailable (%s), using CUDA upload\n",
                   e.what());
    return {};
  }
}
} // namespace slopfab::dit
#endif
