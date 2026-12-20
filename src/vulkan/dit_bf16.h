#pragma once

#include <algorithm>
#include <array>
#include <memory>

#include "slopfab/vulkan/tensor.h"

namespace slopfab::vulkan {

// Reserve the refiner, endpoints, driver headroom and per-token activation
// workspaces. When the whole stack cannot fit, keep one block for staging.
inline uint32_t bf16_resident_layers(uint64_t device_bytes, uint64_t layer_limit,
                                     uint64_t block_bytes, uint32_t rows, uint32_t layers) {
  const uint64_t reserve = (4ull << 30) + uint64_t(rows) * (320ull << 10);
  const uint64_t budget = std::min(layer_limit, device_bytes > reserve ? device_bytes - reserve : 0);
  const uint64_t capacity = block_bytes ? budget / block_bytes : 0;
  if (capacity >= layers)
    return layers;
  return capacity ? static_cast<uint32_t>(capacity - 1) : 0;
}

// One slot per projection, shared by every nonresident main block.
struct H3BF16Slots {
  std::shared_ptr<const void> mapping;
  uint64_t bytes = 0;
  std::array<std::shared_ptr<DeviceTensor>, 6> matrices;

  bool contains(const void* data, uint64_t size) const {
    const auto offset = reinterpret_cast<uintptr_t>(data) - reinterpret_cast<uintptr_t>(mapping.get());
    return mapping && offset <= bytes && size <= bytes - offset;
  }
};

} // namespace slopfab::vulkan
