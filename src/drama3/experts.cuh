#pragma once
#include "../dit/weight_uploader.h"
#include "slopfab/safetensors.h"
#include <algorithm>
#include <list>
#include <vector>

namespace slopfab::drama3 {
namespace {
// One cache key per (backbone layer, routed expert). Populate on demand
// instead of uploading 768 MiB per layer before the first prompt token.
// A minimum of eight slots guarantees that a whole route remains valid.
class ExpertCache {
  static constexpr size_t unit = 1u << 20, page = 3 * unit;
  static constexpr int count = 40 * 256;
  using Order = std::list<int>;

  struct Entry {
    uint8_t* ptr = nullptr;
    Order::iterator position;
  };

  std::vector<Entry> entries = std::vector<Entry>(count);
  Order lru;
  std::vector<cuda::DeviceBuffer<uint8_t>> slabs;
  size_t capacity = 0, allocated = 0;
  // Upload on the compute queue. Replacing a page cannot race an earlier
  // expert kernel. The uploader waits only when recycling a pinned slot.
  dit::Uploader uploader{nullptr, nullptr, 6 * unit};

  void grow(size_t pages) {
    slabs.emplace_back(pages * page);
    allocated += pages;
  }

  uint8_t* acquire(int key, bool& hit) {
    auto& e = entries[key];
    hit = e.ptr != nullptr;
    if (hit) {
      lru.splice(lru.begin(), lru, e.position);
      ++hits;
      return e.ptr;
    }
    if (lru.size() == allocated && allocated < capacity) {
      try {
        grow(std::min<size_t>(64, capacity - allocated));
      } catch (const cuda::Error& error) {
        if (error.status() != cudaErrorMemoryAllocation)
          throw;
        (void)cudaGetLastError();
        capacity = allocated;
      }
    }
    if (lru.size() < allocated) {
      auto& slab = slabs.back();
      e.ptr = slab.get() + slab.nbytes() - (allocated - lru.size()) * page;
    } else {
      auto& victim = entries[lru.back()];
      e.ptr = victim.ptr;
      victim.ptr = nullptr;
      lru.pop_back();
    }
    lru.push_front(key);
    e.position = lru.begin();
    ++reads;
    return e.ptr;
  }

public:
  size_t hits = 0, reads = 0;

  ExpertCache() {
    grow(8);
  }

  size_t bytes() const {
    return allocated * page;
  }

  void plan(size_t reserve) {
    size_t free = 0, total = 0;
    cuda::memory_info(free, total);
    size_t budget = free > reserve ? free - reserve : 0;
#ifdef _WIN32
    // WDDM may charge private commit for device allocations too. Leave room
    // for the host layer cache, file cache, codec and other applications.
    budget = std::min(budget, cuda::available_host_memory() / 2);
#endif
    capacity = std::min<size_t>(count, allocated + budget / page);
    // Fewer than one full route per layer cannot survive a complete pass.
    if (capacity < 40 * 8)
      capacity = allocated;
  }

  const uint8_t* get(const SafeTensors& file, int layer, int id, const uint8_t* up,
                     const uint8_t* down) {
    bool hit;
    auto* p = acquire(layer * 256 + id, hit);
    if (!hit) {
      auto read = [&](void* dst, const void* src, size_t bytes) {
        file.read_range(dst, src, bytes);
      };
      uploader.stage(p, up + id * (2 * unit), 2 * unit, read);
      uploader.stage(p + 2 * unit, down + id * unit, unit, read);
    }
    return p;
  }
};
} // namespace
} // namespace slopfab::drama3
