#include "gpu.h"
#include "ops.h"
#include "slopfab/cuda/cublas_dispatch.h"
#include <cuda_runtime.h>

namespace slopfab::demucs {
namespace {
__global__ void apply(Params p, float* D, const float* X, const float* Y, const float* Z) {
  int group = blockIdx.x, lane = threadIdx.x;
  __shared__ float scratch[256];
#define DM_EXP expf
#define DM_ERF erff
#define DM_SYNC __syncthreads
#include "kernels.inc"
#undef DM_SYNC
#undef DM_ERF
#undef DM_EXP
}

void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("Demucs CUDA: ") + cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Demucs cuBLAS error " + std::to_string(int(status)));
}

struct Memory final : Storage {
  float* ptr = nullptr;

  explicit Memory(int count) : Storage(count) {
    check(cudaMalloc(&ptr, size_t(count) * sizeof(float)));
  }

  ~Memory() override {
    cudaFree(ptr);
  }
};

float* ptr(const Buffer& b) {
  return b ? static_cast<Memory&>(*b).ptr : nullptr;
}

struct Cuda final : Gpu {
  cublasHandle_t handle{};

  Cuda() {
    // Reject unsupported SM targets during backend selection so auto can
    // use Vulkan or the CPU before loading any GPU weights.
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, apply));
    check(cuda::cublas_create(&handle));
  }

  ~Cuda() override {
    cuda::cublas_destroy(handle);
  }

  const char* name() const override {
    return "cuda";
  }

  Buffer create(int count) override {
    return std::make_shared<Memory>(count);
  }

  void write(const Buffer& dst, const std::vector<float>& src) override {
    check(cudaMemcpy(ptr(dst), src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
  }

  void read(const Buffer& src, std::vector<float>& dst) override {
    check(cudaMemcpy(dst.data(), ptr(src), dst.size() * sizeof(float), cudaMemcpyDeviceToHost));
  }

  void run(const Params& p, int groups, const Buffer& dst, const Buffer& x, const Buffer& y,
           const Buffer& z) override {
    apply<<<groups, 256>>>(p, ptr(dst), ptr(x), ptr(y), ptr(z));
    check(cudaGetLastError());
  }

  void gemm(const Product& g, const Buffer& dst, const Buffer& a, const Buffer& b) override {
    // Row-major C = A B becomes column-major C^T = B^T A^T.
    constexpr float one = 1, zero = 0;
    check(cuda::cublas_sgemm(handle, g.transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                             g.transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N, g.n, g.m, g.k, &one,
                             ptr(b) + g.offset_b, g.transpose_b ? g.k : g.n, ptr(a) + g.offset_a,
                             g.transpose_a ? g.m : g.k, &zero, ptr(dst) + g.offset_c,
                             g.stride ? g.stride : g.n));
  }
};
}

std::shared_ptr<Gpu> cuda_gpu() {
  return std::make_shared<Cuda>();
}
} // namespace slopfab::demucs
