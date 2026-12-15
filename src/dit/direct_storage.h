#pragma once

#include "../core/direct_storage.h"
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
  // Wait for CUDA to finish using the destination before submitting a batch.
  // A streaming caller can reuse the same heap and file after success.
  // On failure discard the arena.
  virtual bool finish(bool reuse = false) = 0;
};

// Encoders that cache or evict projections individually reuse one queue but
// give each matrix its own imported allocation.
class DirectStorageReader {
public:
  void enable(const SafeTensors& checkpoint);
  std::unique_ptr<DirectStorageArena> read(const SafeTensors& checkpoint, const void* src,
                                           size_t bytes);
  ~DirectStorageReader();

private:
  std::unique_ptr<storage::Queue> queue_;
  size_t bytes_ = 0, reads_ = 0;
  bool disabled_ = false;
};

} // namespace slopfab::dit
