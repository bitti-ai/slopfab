#pragma once

#include "slopfab/dit/packing.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <memory>

namespace slopfab::dit {

// Cached values are the modulated attention inputs, before QKV projection.
// The refiner, prompt, and generated modalities are always live.
class ReferenceCache {
public:
  static size_t slot_bytes(const SequenceLayout& layout, int width, int steps);
  ReferenceCache(cudaStream_t stream, const SequenceLayout& layout, const PackedIndices& indices,
                 int width, int layers, int steps);
  ~ReferenceCache();

  void begin_pass(int step);
  void begin_layer(int layer);
  void process(int start, int count, __nv_bfloat16* normalized, __nv_bfloat16* scratch);
  void end_layer(int layer);
  void finish_pass();
  bool replay() const;
  bool using_direct_storage() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

void reference_codec(cudaStream_t stream, bool decode, bool int4, int rows, int width,
                     __nv_bfloat16* data, __nv_bfloat16* scratch, uint8_t* packed);

} // namespace slopfab::dit
