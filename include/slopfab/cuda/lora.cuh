#pragma once
#include <map>
#include <vector>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include "slopfab/cuda/device.h"
#include "slopfab/lora.h"

namespace slopfab::cuda {
// Resident factors are owned here. Optional staged factors live in the
// caller's block transfer buffers; keys retain logical projection identity.
// Activation scratch is bounded to 256 rows and shared by every projection.
// The caller supplies the original, pre-ConvRot activation.
class LoraRunner {
public:
  // With only staged_host and staged_offset, resolve offsets against the
  // active FIFO slot at apply time. A fixed staged_device is also supported.
  void attach(const void* key, const std::vector<LoraFactors>& factors, int row_offset, int out,
              uint8_t* staged_host = nullptr, uint8_t* staged_device = nullptr,
              size_t* staged_offset = nullptr);
  // A grouped projection uses only the corresponding rows of each B factor.
  void apply(const void* key, const __nv_bfloat16* input, int rows, __nv_bfloat16* output,
             cublasHandle_t blas, cudaStream_t stream, bool exact,
             const uint8_t* staged_base = nullptr, int first_output = 0, int outputs = 0);
  size_t weight_bytes() const;

  size_t scratch_bytes() const {
    return hidden_.nbytes() + delta_.nbytes();
  }

private:
  struct Factors {
    int rank = 0, in = 0, out = 0;
    DeviceBuffer<__nv_bfloat16> a, b;
    const __nv_bfloat16* a_ptr = nullptr;
    const __nv_bfloat16* b_ptr = nullptr;
    size_t a_offset = 0, b_offset = 0;
    bool dynamic = false;
  };

  std::map<const void*, std::vector<Factors>> factors_;
  DeviceBuffer<__nv_bfloat16> hidden_, delta_;
};
} // namespace slopfab::cuda
