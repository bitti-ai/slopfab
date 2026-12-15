#include "direct_storage.h"

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dstorage.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>

namespace slopfab::storage {
bool tracing() {
  return std::getenv("SLOPFAB_PROFILE") || std::getenv("SLOPFAB_DIRECTSTORAGE");
}

namespace {
using Microsoft::WRL::ComPtr;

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

class StorageQueue final : public Queue {
public:
  ~StorageQueue() override {
    if (queue_)
      queue_->Close();
  }

  explicit StorageQueue(const void* adapter_id) {
    LUID luid{};
    std::memcpy(&luid, adapter_id, sizeof(luid));
    ComPtr<IDXGIFactory4> dxgi;
    ComPtr<IDXGIAdapter1> adapter;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&dxgi)), "DXGI factory");
    check(dxgi->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)), "GPU adapter lookup");

    check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)),
          "D3D12 device");
    if (device->GetNodeCount() != 1)
      throw std::runtime_error("linked D3D12 adapters are unsupported");

    check(factory_function()(IID_PPV_ARGS(&factory)), "DirectStorage factory");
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
  }

  void prepare(const SafeTensors& checkpoint, size_t bytes) override {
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
    allocation_ = heap.SizeInBytes;
    check(device->CreateSharedHandle(heap_.Get(), nullptr, GENERIC_ALL, nullptr, &shared.value),
          "shared weight handle");
    capacity_ = bytes;
    base_ = reinterpret_cast<uintptr_t>(checkpoint.mapping_base());
    file_size_ = checkpoint.file_size();
  }

  void* handle() const override {
    return shared.value;
  }

  size_t allocation_size() const override {
    return allocation_;
  }

  void defer(size_t target, const void* src, size_t bytes) override {
    const size_t offset = reinterpret_cast<uintptr_t>(src) - base_;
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
      }
    }
    // No compute work may access the arena until the entire batch has succeeded.
    queue_->EnqueueStatus(status_.Get(), 0);
    queue_->EnqueueSetEvent(done_.value);
    queue_->Submit();
    HRESULT result = E_FAIL;
    if (WaitForSingleObject(done_.value, INFINITE) == WAIT_OBJECT_0) {
      result = status_->GetHResult(0);
    } else {
      // The completion event did not establish that the queue has drained.
      // Stop outstanding reads before releasing their destination resources.
      queue_->Close();
      queue_.Reset();
    }
    file_.Reset();
    CloseHandle(shared.value);
    shared.value = nullptr;
    resources_.clear();
    heap_.Reset();
    ranges_.clear();
    if (FAILED(result))
      std::fprintf(stderr,
                   "slopfab: DirectStorage read failed (0x%08lx), retrying via staged upload\n",
                   result);
    return SUCCEEDED(result);
  }

private:
  ComPtr<ID3D12Device> device;
  ComPtr<IDStorageFactory> factory;
  Handle shared;
  size_t allocation_ = 0;
  Handle done_;
  static constexpr size_t kWindow = 1ull << 30;
  ComPtr<ID3D12Heap> heap_;
  std::vector<ComPtr<ID3D12Resource>> resources_;
  ComPtr<IDStorageFile> file_;
  ComPtr<IDStorageStatusArray> status_;
  ComPtr<IDStorageQueue1> queue_;
  uintptr_t base_ = 0;
  size_t capacity_ = 0, file_size_ = 0;
  std::vector<Range> ranges_;
};
} // namespace

std::unique_ptr<Queue> Queue::create(const void* luid) {
  return std::make_unique<StorageQueue>(luid);
}

bool enabled(const SafeTensors& checkpoint) {
  const char* option = std::getenv("SLOPFAB_DIRECTSTORAGE");
  if ((option && !std::strcmp(option, "0")) || !checkpoint.mapping_base() ||
      checkpoint.file_size() <= (64u << 20))
    return false;
  if (factory_function())
    return true;
  if (tracing()) {
    // Vulkan tests eligibility for every projection in a checkpoint.
    static std::once_flag missing_runtime;
    std::call_once(missing_runtime, [] {
      std::fprintf(stderr, "slopfab: DirectStorage runtime unavailable, using staged upload\n");
    });
  }
  return false;
}

} // namespace slopfab::storage
