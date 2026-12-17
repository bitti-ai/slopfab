#include "../upscale/backend.h"
#include "../dit/layer_stream.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "slopfab/cuda/device.h"
#include "slopfab/cuda/cublas_dispatch.h"
#include "slopfab/cuda/reference_buffer.cuh"

namespace slopfab::upscale_detail {
namespace {
struct CudaTensor : Tensor {
  std::shared_ptr<cuda::ReferenceBufferPool> pool;
  cuda::ReferenceBuffer<float> lease;
  cuda::DeviceBuffer<float> data;
  float* slice = nullptr;

  explicit CudaTensor(size_t count) : data(count) {
  }

  CudaTensor(size_t count, std::shared_ptr<cuda::ReferenceBufferPool> owner)
      : pool(std::move(owner)), lease(count, *pool) {
  }
};

float* pointer(const Buffer& b) {
  auto& t = static_cast<CudaTensor&>(*b);
  if (t.slice) return t.slice;
  return t.pool ? t.lease.get() : t.data.get();
}

__global__ void im2col(const float* x, float* col, Parameters p, unsigned offset, unsigned pixels) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned k = p.input * 9;
  if (i >= pixels * k)
    return;
  const unsigned pixel = offset + i / k, tap = i % k;
  const int y = int(pixel / p.width) + int(tap % 9 / 3) - 1;
  const int xx = int(pixel % p.width) + int(tap % 3) - 1;
  col[i] = y < 0 || xx < 0 || y >= int(p.height) || xx >= int(p.width)
               ? 0.0f
               : x[(y * p.width + xx) * p.input + tap / 9];
}

__global__ void im2col3(const float* x, float* col, Parameters p, unsigned offset,
                        unsigned pixels) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned taps = p.kernel * p.kernel * p.kernel, k = p.input * taps;
  if (i >= pixels * k)
    return;
  const unsigned pixel = offset + i / k, tap = i % k, spatial = p.height * p.width;
  const int xx = int(pixel % p.width) + int(tap % p.kernel) - int(p.kernel / 2);
  const int yy =
      int(pixel / p.width % p.height) + int(tap / p.kernel % p.kernel) - int(p.kernel / 2);
  const int tt =
      int(pixel / spatial) + int(tap / (p.kernel * p.kernel) % p.kernel) - int(p.kernel / 2);
  col[i] =
      xx < 0 || yy < 0 || tt < 0 || xx >= int(p.width) || yy >= int(p.height) || tt >= int(p.frames)
          ? 0
          : x[((tt * p.height + yy) * p.width + xx) * p.input + tap / taps];
}

__global__ void group_norm_silu(const float* x, const float* w, const float* b, float* out,
                                Parameters p) {
  const unsigned group = blockIdx.x, lane = threadIdx.x, channels = p.output / 32;
  const unsigned n = p.count / 32;
  __shared__ float sums[256];
  float sum = 0;
  for (unsigned j = lane; j < n; j += 256)
    sum += x[(j / channels) * p.output + group * channels + j % channels];
  sums[lane] = sum;
  __syncthreads();
  for (unsigned d = 128; d; d /= 2) {
    if (lane < d)
      sums[lane] += sums[lane + d];
    __syncthreads();
  }
  const float mean = sums[0] / n;
  __syncthreads();
  sum = 0;
  for (unsigned j = lane; j < n; j += 256) {
    const float v = x[(j / channels) * p.output + group * channels + j % channels] - mean;
    sum += v * v;
  }
  sums[lane] = sum;
  __syncthreads();
  for (unsigned d = 128; d; d /= 2) {
    if (lane < d)
      sums[lane] += sums[lane + d];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / n + 1e-5f);
  for (unsigned j = lane; j < n; j += 256) {
    const unsigned c = group * channels + j % channels, i = (j / channels) * p.output + c;
    const float v = (x[i] - mean) * inv * w[c] + b[c];
    out[i] = v / (1 + expf(-v));
  }
}

__global__ void pointwise(const float* x, const float* y, const float* bias, float* out,
                          Parameters p) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= p.count)
    return;
  const unsigned c = i % p.output, pixel = i / p.output;
  if (p.op == kConv || p.op == kConv3d) {
    const float v = out[i] + bias[c];
    out[i] = p.leaky && v < 0 ? v * 0.2f : v;
  } else if (p.op == kRelu) {
    out[i] = fmaxf(x[i], 0);
  } else if (p.op == kConcat) {
    out[i] = c < p.input ? x[pixel * p.input + c] : y[pixel * (p.output - p.input) + c - p.input];
  } else if (p.op == kResidual) {
    out[i] = x[i] + p.scale * y[i];
  } else if (p.op == kDepthwiseTemporal) {
    const int frame = int(pixel / (p.height * p.width));
    float v = bias[c];
    for (unsigned k = 0; k < p.kernel; ++k) {
      const int t = frame + int(k) - int(p.kernel / 2);
      if (t >= 0 && t < int(p.frames))
        v += x[(unsigned(t) * p.height * p.width + pixel % (p.height * p.width)) * p.output + c] *
             y[c * p.kernel + k];
    }
    out[i] = v;
  } else if (p.op == kBilinear) {
    const float yy =
        fmaxf(0, (float(pixel / p.width % p.height) + .5f) * p.source_height / p.height - .5f);
    const float xx = fmaxf(0, (float(pixel % p.width) + .5f) * p.source_width / p.width - .5f);
    const unsigned y0 = unsigned(yy), x0 = unsigned(xx);
    const unsigned y1 = min(y0 + 1, p.source_height - 1), x1 = min(x0 + 1, p.source_width - 1);
    const unsigned base = (pixel / (p.height * p.width)) * p.source_height * p.source_width;
    const float fy = yy - y0, fx = xx - x0;
    const float a = x[(base + y0 * p.source_width + x0) * p.output + c] * (1 - fx) +
                    x[(base + y0 * p.source_width + x1) * p.output + c] * fx;
    const float b = x[(base + y1 * p.source_width + x0) * p.output + c] * (1 - fx) +
                    x[(base + y1 * p.source_width + x1) * p.output + c] * fx;
    out[i] = a * (1 - fy) + b * fy;
  } else {
    out[i] = x[((pixel / p.width / 2) * (p.width / 2) + pixel % p.width / 2) * p.output + c];
  }
}

void blas_check(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Real-ESRGAN: cuBLAS error " + std::to_string(int(status)));
}

__global__ void expand_weights(const void* src, DType type, float* dst, size_t count, int* invalid) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float value = type == DType::kF16 ? __half2float(static_cast<const __half*>(src)[i])
                      : type == DType::kBF16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(src)[i])
                                              : static_cast<const float*>(src)[i];
  if (!isfinite(value))
    atomicExch(invalid, 1);
  if (type != DType::kF32)
    dst[i] = value;
}

class CudaBackend final : public Backend {
  cublasHandle_t handle_ = nullptr;
  cuda::DeviceBuffer<float> columns_;
  std::shared_ptr<cuda::ReferenceBufferPool> pool_;

  struct Record {
    std::shared_ptr<CudaTensor> tensor;
    std::string name;
    DType dtype;
    size_t count;
  };
  std::unique_ptr<dit::LayerWeights> layers_;
  std::vector<std::vector<Record>> records_;
  cuda::DeviceBuffer<float> expanded_;
  cuda::DeviceBuffer<int> invalid_;

  Buffer plan_weight(size_t count, size_t layer, const TensorView& t) override {
    if (!layers_) {
      layers_ = std::make_unique<dit::LayerWeights>(count);
      records_.resize(count);
    }
    auto handle = std::make_shared<CudaTensor>(0);
    layers_->add(layer, t.name, t.data, t.nbytes);
    records_.at(layer).push_back({handle, t.name, t.dtype, size_t(t.numel())});
    return handle;
  }

  void reserve(const SafeTensors& file, const char* label) override {
    size_t maximum = 0;
    for (const auto& layer : records_) {
      size_t count = 0;
      for (const auto& r : layer)
        if (r.dtype != DType::kF32)
          count += r.count;
      maximum = std::max(maximum, count);
    }
    if (maximum) expanded_.allocate(maximum);
    invalid_.allocate(1);
    layers_->reserve(file, nullptr, label);
  }

  void acquire(size_t layer) override {
    if (!layer) {
      layers_->begin_pass();
      SLOPFAB_CUDA_CHECK(cudaMemset(invalid_.get(), 0, sizeof(int)));
    }
    layers_->acquire(layer);
    size_t offset = 0;
    for (const auto& r : records_.at(layer)) {
      auto* src = layers_->find(r.name);
      if (r.dtype == DType::kF32)
        r.tensor->slice = static_cast<float*>(const_cast<void*>(src));
      else {
        r.tensor->slice = expanded_.get() + offset;
        offset += r.count;
      }
      expand_weights<<<(r.count + 255) / 256, 256>>>(src, r.dtype, r.tensor->slice, r.count,
                                                     invalid_.get());
      SLOPFAB_CUDA_CHECK(cudaGetLastError());
    }
  }

  void finish() override {
    layers_->finish();
  }

public:
  CudaBackend() {
    int device = 0;
    SLOPFAB_CUDA_CHECK(cudaGetDevice(&device));
    // Returned buffers keep the pool alive. Reuse is ordered on the default stream.
    pool_ = std::shared_ptr<cuda::ReferenceBufferPool>(new cuda::ReferenceBufferPool,
                                                       [device](cuda::ReferenceBufferPool* pool) {
                                                         int previous = 0;
                                                         cudaGetDevice(&previous);
                                                         cudaSetDevice(device);
                                                         cudaStreamSynchronize(nullptr);
                                                         delete pool;
                                                         cudaSetDevice(previous);
                                                       });
    blas_check(cuda::cublas_create(&handle_));
    // FP32 accumulation without TF32 truncation is important for deep RRDBs.
    const auto status = cuda::cublas_set_math_mode(handle_, CUBLAS_PEDANTIC_MATH);
    if (status != CUBLAS_STATUS_SUCCESS) {
      cuda::cublas_destroy(handle_);
      blas_check(status);
    }
  }

  ~CudaBackend() override {
    cuda::cublas_destroy(handle_);
  }

  Buffer allocate(size_t count) override {
    return std::make_shared<CudaTensor>(count, pool_);
  }

  Buffer upload(const std::vector<float>& v) override {
    // Persistent weights must not occupy slots in the activation reuse pool.
    auto t = std::make_shared<CudaTensor>(v.size());
    SLOPFAB_CUDA_CHECK(
        cudaMemcpy(pointer(t), v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
    return t;
  }

  std::vector<float> download(const Buffer& t, size_t count) override {
    if (layers_) {
      int invalid = 0;
      SLOPFAB_CUDA_CHECK(cudaMemcpy(&invalid, invalid_.get(), sizeof(int), cudaMemcpyDeviceToHost));
      if (invalid) throw std::invalid_argument("upscaler: non-finite checkpoint weight");
    }
    std::vector<float> v(count);
    SLOPFAB_CUDA_CHECK(
        cudaMemcpy(v.data(), pointer(t), count * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
  }

  void run(const Parameters& p, const Buffer& x, const Buffer& y, const Buffer& bias,
           const Buffer& out) override {
    if (p.op == kGroupNormSilu) {
      group_norm_silu<<<32, 256>>>(pointer(x), pointer(y), pointer(bias), pointer(out), p);
      SLOPFAB_CUDA_CHECK(cudaGetLastError());
      return;
    }
    if (p.op == kConv || p.op == kConv3d) {
      const unsigned kChunkPixels = p.op == kConv ? 32768 : 2048;
      const unsigned pixels = p.height * p.width * p.frames;
      const unsigned k = p.input * (p.op == kConv ? 9 : p.kernel * p.kernel * p.kernel);
      const size_t count = size_t(std::min(pixels, kChunkPixels)) * k;
      if (columns_.size() < count)
        columns_.allocate(count);
      const float alpha = 1, beta = 0;
      // Row-major [pixels,K] * [output,K]^T -> [pixels,output].
      for (unsigned offset = 0; offset < pixels; offset += kChunkPixels) {
        const unsigned rows = std::min(pixels - offset, kChunkPixels);
        const unsigned elements = rows * k;
        if (p.op == kConv)
          im2col<<<(elements + 255) / 256, 256>>>(pointer(x), columns_.get(), p, offset, rows);
        else
          im2col3<<<(elements + 255) / 256, 256>>>(pointer(x), columns_.get(), p, offset, rows);
        SLOPFAB_CUDA_CHECK(cudaGetLastError());
        blas_check(cuda::cublas_sgemm(handle_, CUBLAS_OP_T, CUBLAS_OP_N, int(p.output), int(rows),
                                      int(k), &alpha, pointer(y), int(k), columns_.get(), int(k),
                                      &beta, pointer(out) + size_t(offset) * p.output,
                                      int(p.output)));
      }
    }
    pointwise<<<(p.count + 255) / 256, 256>>>(pointer(x), pointer(y), pointer(bias), pointer(out),
                                              p);
    SLOPFAB_CUDA_CHECK(cudaGetLastError());
  }
};
} // namespace

std::unique_ptr<Backend> make_cuda_backend() {
  return std::make_unique<CudaBackend>();
}
} // namespace slopfab::upscale_detail
