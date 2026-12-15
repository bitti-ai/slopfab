#pragma once

#include "../core/direct_storage.h"
#include "slopfab/vulkan/compute.h"

namespace slopfab::vulkan {

// Each pool owns one queue on its device. Reads are serialized and complete
// before the buffer is published. Only immutable checkpoint data is imported.
class DirectStorage {
public:
  static constexpr size_t kMinimumBytes = 1u << 20;
  static bool enabled(const SafeTensors& checkpoint);
  static Buffer read(BufferPool& pool, const SafeTensors& checkpoint, const void* src,
                     size_t bytes);
  static void acquire(CommandList& list, Buffer& buffer);
  ~DirectStorage();

private:
  std::unique_ptr<storage::Queue> queue_;
  bool disabled_ = false;
  size_t bytes_ = 0, reads_ = 0;
};
} // namespace slopfab::vulkan
