#pragma once

#include "slopfab/safetensors.h"
#include <memory>

namespace slopfab::dit {

// The imported buffer owns the CUDA pointer for the lifetime of the model.
// Only byte-for-byte copies into this arena may be deferred. All source
// pointers are converted to offsets before the caller releases its mapping.
class DirectStorageArena {
public:
  static bool enabled(const SafeTensors& checkpoint);
  static std::unique_ptr<DirectStorageArena> create(const SafeTensors& checkpoint, size_t bytes);
  virtual ~DirectStorageArena() = default;
  virtual uint8_t* data() const = 0;
  virtual void defer(uint8_t* dst, const void* src, size_t bytes) = 0;
  // Called after CUDA uploads have finished. On failure discard the arena.
  virtual bool finish() = 0;
};

} // namespace slopfab::dit
