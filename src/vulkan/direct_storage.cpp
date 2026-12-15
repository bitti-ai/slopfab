#include "direct_storage.h"

#ifndef SLOPFAB_WITH_DIRECTSTORAGE
namespace slopfab::vulkan {
DirectStorage::~DirectStorage() = default;

bool DirectStorage::enabled(const SafeTensors&) {
  return false;
}

Buffer DirectStorage::read(BufferPool&, const SafeTensors&, const void*, size_t) {
  return {};
}

void DirectStorage::acquire(CommandList&, Buffer&) {
}
} // namespace slopfab::vulkan
#else

#include "runtime_compute_state.h"
#include <vulkan/vulkan_win32.h>
#include <cstdio>

namespace slopfab::vulkan {
namespace {
constexpr auto kHeap = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP_BIT;
constexpr auto kUsage =
    BufferUsage::kStorage | BufferUsage::kTransferSource | BufferUsage::kTransferDestination;

std::unique_ptr<storage::Queue> open_queue(const detail::DeviceState& device) {
  const auto& instance = *device.instance;
  if (!device.external_memory_win32 || !instance.get_physical_device_properties2)
    throw std::runtime_error("Win32 external memory unavailable");
  VkPhysicalDeviceIDProperties id{};
  id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
  VkPhysicalDeviceProperties2 props{};
  props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  props.pNext = &id;
  instance.get_physical_device_properties2(device.physical, &props);
  if (!id.deviceLUIDValid)
    throw std::runtime_error("Vulkan adapter has no Windows LUID");
  const auto query = detail::load_instance<PFN_vkGetPhysicalDeviceExternalBufferProperties>(
      instance.loader->get_instance_proc_addr(), instance.instance,
      "vkGetPhysicalDeviceExternalBufferProperties");
  VkPhysicalDeviceExternalBufferInfo info{};
  info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
  info.handleType = kHeap;
  info.usage = detail::buffer_usage_flags(kUsage);
  VkExternalBufferProperties external{};
  external.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
  query(device.physical, &info, &external);
  const auto features = external.externalMemoryProperties.externalMemoryFeatures;
  if (!(features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ||
      (features & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT))
    throw std::runtime_error("Vulkan cannot import D3D12 heaps for storage buffers");
  return storage::Queue::create(id.deviceLUID);
}
} // namespace

DirectStorage::~DirectStorage() {
  if (reads_ && storage::tracing())
    std::fprintf(stderr, "DirectStorage: %zu bytes in %zu Vulkan weight ranges\n", bytes_, reads_);
}

bool DirectStorage::enabled(const SafeTensors& checkpoint) {
  return storage::enabled(checkpoint);
}

Buffer DirectStorage::read(BufferPool& pool, const SafeTensors& checkpoint, const void* src,
                           size_t bytes) {
  // Avoid a dedicated GPU allocation for small scales and biases. The bounds
  // check excludes converted and deinterleaved scratch data.
  if (bytes < kMinimumBytes || bytes % 4 || !enabled(checkpoint))
    return {};
  const auto offset =
      reinterpret_cast<uintptr_t>(src) - reinterpret_cast<uintptr_t>(checkpoint.mapping_base());
  if (offset > checkpoint.file_size() || bytes > checkpoint.file_size() - offset)
    return {};

  auto& state = *pool.impl_;
  std::lock_guard<std::mutex> lock(state.mutex);
  if (!state.storage)
    state.storage = std::make_shared<DirectStorage>();
  auto& storage = *state.storage;
  if (storage.disabled_)
    return {};
  const auto& d = *state.device;
  try {
    if (!storage.queue_)
      storage.queue_ = open_queue(d);
    auto& queue = *storage.queue_;
    VkExternalMemoryBufferCreateInfo external{};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    external.handleTypes = kHeap;
    VkBufferCreateInfo desc{};
    desc.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    desc.pNext = &external;
    desc.size = bytes;
    desc.usage = detail::buffer_usage_flags(kUsage);
    desc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    auto block = std::make_shared<BufferPool::Impl::Block>();
    auto result = std::make_shared<Buffer::Impl>();
    result->pool = pool.impl_;
    result->bytes = bytes;
    result->buffer_usage = kUsage;
    detail::check(d.create_buffer(d.device, &desc, nullptr, &result->buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements{};
    d.get_buffer_requirements(d.device, result->buffer, &requirements);
    queue.prepare(checkpoint, requirements.size);
    const auto get_properties = detail::load_device<PFN_vkGetMemoryWin32HandlePropertiesKHR>(
        *d.instance, d.device, "vkGetMemoryWin32HandlePropertiesKHR");
    VkMemoryWin32HandlePropertiesKHR properties{};
    properties.sType = VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR;
    detail::check(get_properties(d.device, kHeap, queue.handle(), &properties),
                  "vkGetMemoryWin32HandlePropertiesKHR");
    block->device = state.device;
    block->memory_type = state.choose_memory_type(
        properties.memoryTypeBits & requirements.memoryTypeBits, MemoryUsage::kDevice);
    block->properties = d.memory.memoryTypes[block->memory_type].propertyFlags;
    block->bytes = block->used = queue.allocation_size();
    block->dedicated = true;
    VkImportMemoryWin32HandleInfoKHR import{};
    import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR;
    import.handleType = kHeap;
    import.handle = queue.handle();
    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.pNext = &import;
    allocation.allocationSize = block->bytes;
    allocation.memoryTypeIndex = block->memory_type;
    detail::check(d.allocate_memory(d.device, &allocation, nullptr, &block->memory),
                  "vkAllocateMemory (D3D12 heap)");
    detail::check(d.bind_buffer_memory(d.device, result->buffer, block->memory, 0),
                  "vkBindBufferMemory");
    queue.defer(0, src, bytes);
    if (!queue.finish())
      throw std::runtime_error("checkpoint read failed");
    // Publish only after all fallible operations. The destructor takes the
    // pool lock once a block has been assigned to the buffer.
    state.blocks.push_back(block);
    result->allocation_bytes = block->bytes;
    result->block = std::move(block);
    storage.bytes_ += bytes;
    ++storage.reads_;
    return Buffer(std::move(result));
  } catch (const std::runtime_error& error) {
    storage.queue_.reset();
    storage.disabled_ = true;
    if (storage::tracing())
      std::fprintf(stderr, "slopfab: Vulkan DirectStorage unavailable (%s), using staging\n",
                   error.what());
    return {};
  }
}

void DirectStorage::acquire(CommandList& list, Buffer& buffer) {
  auto& cmd = *list.impl_;
  cmd.retain(buffer.impl_);
  VkBufferMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
  barrier.dstQueueFamilyIndex = cmd.state->device->queue_family;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  barrier.buffer = buffer.impl_->buffer;
  barrier.size = VK_WHOLE_SIZE;
  cmd.state->f.cmd_pipeline_barrier(
      cmd.state->slots[cmd.slot].commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
      &barrier, 0, nullptr);
}
} // namespace slopfab::vulkan
#endif
