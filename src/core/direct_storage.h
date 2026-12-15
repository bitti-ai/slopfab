#pragma once

#include "slopfab/safetensors.h"
#include <memory>

namespace slopfab::storage {

bool tracing();
bool enabled(const SafeTensors& checkpoint);

// One synchronous batch at a time on the adapter identified by its Windows
// LUID. The caller imports the shared heap before finish releases it.
class Queue {
public:
  virtual ~Queue() = default;
  static std::unique_ptr<Queue> create(const void* luid);
  virtual void prepare(const SafeTensors& checkpoint, size_t bytes) = 0;
  virtual void* handle() const = 0;
  virtual size_t allocation_size() const = 0;
  virtual void defer(size_t target, const void* src, size_t bytes) = 0;
  // Keep the file and placed buffers for another batch into the same heap.
  virtual bool finish(bool reuse = false) = 0;
};
} // namespace slopfab::storage
