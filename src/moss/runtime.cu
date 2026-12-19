#include "../dit/layer_tensors.h"
#include "runtime.cuh"
#include "../dit/layer_stream.h"
#include "slopfab/cuda/gemm.cuh"
#include "slopfab/int8_weight.h"
#include "slopfab/w4a8.h"
#include "slopfab/tensor_convert.h"
#include "slopfab/text/encoder.h"
#include "slopfab/text/clip_projection.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace slopfab::moss {
namespace {
thread_local std::shared_ptr<cuda::ReferenceBufferPool> activation_pool, temporary_pool;

__device__ float f(BFloat x) {
  return __bfloat162float(x);
}

__device__ float bf(float x) {
  return f(__float2bfloat16(x));
}

__device__ float silu(float x) {
  return x / (1.f + expf(-x));
}

__global__ void fused_bias(const float* x, const BFloat* bias, BFloat* y, int n, int cols) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float2bfloat16(x[i] + f(bias[i % cols]));
}

__device__ float sum_block(float x) {
  __shared__ float sums[32];
  for (int d = 16; d; d /= 2)
    x += __shfl_down_sync(0xffffffff, x, d);
  if ((threadIdx.x & 31) == 0)
    sums[threadIdx.x / 32] = x;
  __syncthreads();
  x = threadIdx.x < blockDim.x / 32 ? sums[threadIdx.x] : 0;
  if (threadIdx.x < 32)
    for (int d = 16; d; d /= 2)
      x += __shfl_down_sync(0xffffffff, x, d);
  if (threadIdx.x == 0)
    sums[0] = x;
  __syncthreads();
  return sums[0];
}

__global__ void norm_kernel(const BFloat* x, const BFloat* w, BFloat* y, int width, int cols,
                            bool offset, const BFloat* mod, int shift, const BFloat* gate,
                            float epsilon) {
  const int row = blockIdx.x;
  float sum = 0;
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    float a = f(x[size_t(row) * width + i]);
    sum += a * a;
  }
  const float inv = rsqrtf(sum_block(sum) / width + epsilon);
  for (int i = threadIdx.x; i < width; i += blockDim.x) {
    const size_t index = size_t(row) * width + i;
    float a = f(x[index]) * inv;
    // Qwen3.5 offset RMSNorm multiplies in float before the final cast.
    a = offset ? bf(a * (1.f + f(w[i]))) : bf(bf(a) * f(w[i]));
    if (mod) {
      const int c = index % cols;
      a = bf(bf(a * bf(1.f + f(mod[(shift + 1) * cols + c]))) + f(mod[shift * cols + c]));
    }
    if (gate)
      a *= silu(f(gate[index]));
    y[index] = __float2bfloat16(a);
  }
}

__global__ void slice_kernel(const BFloat* x, BFloat* y, int rows, int source_cols, int offset,
                             int cols, int groups) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * cols)
    return;
  const int c = i % cols, group_width = cols / groups;
  y[i] = x[size_t(i / cols) * source_cols + (c / group_width) * (source_cols / groups) + offset +
           c % group_width];
}

__global__ void residual_kernel(BFloat* x, const BFloat* y, int n, int cols, const BFloat* mod,
                                int gate) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    x[i] =
        __float2bfloat16(f(x[i]) + (mod ? bf(f(y[i]) * f(mod[gate * cols + i % cols])) : f(y[i])));
}

__global__ void act_kernel(const BFloat* x, const BFloat* gate, BFloat* y, int n, bool situ,
                           bool sigmoid_gate) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float a = f(x[i]);
  if (gate) {
    const float g = f(gate[i]);
    if (situ) {
      // Preserve the BF16 operations used by the PyTorch reference.
      float gg = bf(4.f * bf(tanhf(bf(g / 4.f))));
      gg = bf(gg * bf(1.f / (1.f + expf(-g))));
      a = bf(25.f * bf(tanhf(bf(a / 25.f)))) * gg;
    } else
      a *= bf(sigmoid_gate ? 1.f / (1.f + expf(-g)) : silu(g));
  } else
    a = silu(a);
  y[i] = __float2bfloat16(a);
}

__global__ void rope_kernel(BFloat* x, const BFloat* rope, int rows, int heads, int dim,
                            int rotary_dim) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int half = rotary_dim / 2;
  if (i >= rows * heads * half)
    return;
  const int j = i % half, h = (i / half) % heads, r = i / (half * heads);
  const int index = (r * heads + h) * dim + j;
  const float a = f(x[index]), b = f(x[index + half]);
  const float s = f(rope[r * rotary_dim + j]), c = f(rope[r * rotary_dim + half + j]);
  x[index] = __float2bfloat16(bf(a * c) - bf(b * s));
  x[index + half] = __float2bfloat16(bf(b * c) + bf(a * s));
}
}

Runtime::Runtime(const std::string& path) {
  checkpoint.open(path);
  SLOPFAB_CUBLAS_CHECK(cuda::cublas_create(&blas));
  linear.init(blas, nullptr);
}

TemporaryBufferScope::TemporaryBufferScope()
    : activations_(std::make_shared<cuda::ReferenceBufferPool>()),
      temporaries_(std::make_shared<cuda::ReferenceBufferPool>()),
      previous_activations_(std::move(activation_pool)),
      previous_temporaries_(std::move(temporary_pool)) {
  activation_pool = activations_;
  temporary_pool = temporaries_;
}

TemporaryBufferScope::~TemporaryBufferScope() {
  activation_pool = std::move(previous_activations_);
  temporary_pool = std::move(previous_temporaries_);
}

std::shared_ptr<cuda::ReferenceBufferPool> temporary_buffer_pool(TemporaryBufferKind kind) {
  return kind == TemporaryBufferKind::kActivation ? activation_pool : temporary_pool;
}

Runtime::~Runtime() {
  if (blas)
    cuda::cublas_destroy(blas);
}

const void* Runtime::layer_weight(const std::string& key) const {
  return layers_ ? layers_->find(key) : nullptr;
}

std::vector<float> normalized_conv(const SafeTensors& file, const std::string& name) {
  auto v = to_f32(file.at(name));
  auto g = to_f32(file.at(name.substr(0, name.size() - 1) + "g"));
  if (g.empty() || v.size() % g.size())
    throw std::invalid_argument("music VAE weight normalization shape");
  size_t width = v.size() / g.size();
  for (size_t r = 0; r < g.size(); ++r) {
    double sum = 0;
    for (size_t c = 0; c < width; ++c) {
      double a = v[r * width + c];
      sum += a * a;
    }
    float scale = g[r] / float(std::sqrt(sum));
    for (size_t c = 0; c < width; ++c)
      v[r * width + c] *= scale;
  }
  return v;
}

dit::LayerWeights* Runtime::reserve_layers(const std::string& prefix, int count, const char* label,
                                           bool fp32, int first, bool reverse, bool single_pass,
                                           bool early) {
  auto& stack = stacks_[prefix];
  if (!stack) {
    size_t dense_bytes = 0;
    auto weights = std::make_unique<dit::LayerWeights>(count);
    for (int i = 0; i < count; ++i) {
      const auto p = prefix + std::to_string(first + (reverse ? -i : i)) + ".";
      dit::for_each_layer_tensor(checkpoint, p, [&](const std::string& name, const TensorView& t) {
        auto ends = [&](const std::string& suffix) {
          return name.size() >= suffix.size() &&
                 name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
        };
        // Match the exact representations used by project(), weight() and
        // float_weight(). Quantization tags stay on the CPU for validation.
        if (fp32) {
          if (ends(".weight_v") && checkpoint.find(name.substr(0, name.size() - 1) + "g")) {
            weights->add(i, name + ":f32", nullptr, t.numel() * sizeof(float),
                         [this, name](void* dst) {
                           const auto values = normalized_conv(checkpoint, name);
                           std::memcpy(dst, values.data(), values.size() * sizeof(float));
                         });
          } else if (t.dtype == DType::kF16 || t.dtype == DType::kBF16 || t.dtype == DType::kF32)
            weights->add_float(i, name + ":f32", t);
          return;
        }
        if (cache_dense_weights && ends(".weight") && t.shape.size() >= 2)
          dense_bytes += size_t(t.numel()) * sizeof(BFloat);
        if (ends(".weight") && t.dtype == DType::kI8) {
          const bool packed = is_packed_int8_weight(checkpoint, name);
          weights->add(i, name.substr(0, name.size() - 7) + (packed ? ":packed" : ":int8"), t.data,
                       t.nbytes);
        } else if (ends(".weight_s_rel")) {
          weights->add(i, name, t.data, t.nbytes);
        } else if (ends(".weight_s_channel") || ends(".weight_codebook") ||
                   (ends(".A_log") && !cache_dense_weights) ||
                   (ends(".weight_scale") &&
                    checkpoint.at(name.substr(0, name.size() - 6)).dtype == DType::kI8)) {
          weights->add_float(i, name + ":f32", t);
        } else if (ends(".weight") || ends(".bias") || ends(".dt_bias") || ends(".scale") ||
                   ends(".gamma") || ends(".beta") || ends(".A_log")) {
          if (t.dtype == DType::kBF16)
            weights->add(i, name, t.data, t.nbytes);
          else
            weights->add(i, name, nullptr, t.numel() * sizeof(BFloat), [this, name](void* dst) {
              convert_weight(name, static_cast<BFloat*>(dst));
            });
        }
      });
    }
    if (!weights->reserve(checkpoint, nullptr, label, size_t(-1), dense_bytes, single_pass, early))
      return nullptr;
    stack = std::move(weights);
  }
  return stack.get();
}

void Runtime::prefetch_layers(const std::string& prefix, int count, const char* label, bool fp32,
                              int first, bool reverse) {
  if (!count)
    return;
  if (auto* stack = reserve_layers(prefix, count, label, fp32, first, reverse, false, true))
    stack->prefetch_resident();
}

void Runtime::begin_layers(const std::string& prefix, int count, const char* label, bool fp32,
                           int first, bool reverse, bool single_pass) {
  if (!count)
    return; // A ClipProj tap at zero uses only token embeddings.
  layers_ = reserve_layers(prefix, count, label, fp32, first, reverse, single_pass);
  layer_prefix_ = prefix;
  layer_first_ = first;
  layer_step_ = reverse ? -1 : 1;
  all_prepared_ = cache_dense_weights && layers_->cache_dense();
  layers_->begin_pass(single_pass);
}

bool Runtime::can_capture_layers() const {
  return layers_ && all_prepared_ && active_prefix_.empty();
}

void Runtime::set_capture_stream(cudaStream_t stream) {
  linear.init(blas, stream);
  capture_stream_ = stream;
}

void Runtime::acquire_layer(int index, int next) {
  layers_->acquire((index - layer_first_) * layer_step_,
                   next < 0 ? dit::LayerFifo::missing : size_t((next - layer_first_) * layer_step_));
  active_prefix_ = layer_prefix_ + std::to_string(index) + ".";
}

const void* Runtime::upload(const std::string& key, const void* data, size_t bytes) {
  if (const auto* ptr = layer_weight(key))
    return ptr;
  auto it = storage_.find(key);
  if (it != storage_.end())
    return it->second.get();
  Weight weight;
  weight.imported = reader_.read(checkpoint, data, bytes);
  if (!weight.imported) {
    weight.buffer.allocate(bytes);
    dit::upload_weight(checkpoint, weight.get(), data, bytes);
  }
  return storage_.emplace(key, std::move(weight)).first->second.get();
}

const BFloat* Runtime::weight(const std::string& name) {
  if (const auto* ptr = layer_weight(name))
    return static_cast<const BFloat*>(ptr);
  auto it = storage_.find(name);
  if (it != storage_.end())
    return reinterpret_cast<const BFloat*>(it->second.get());
  const auto& tensor = checkpoint.at(name);
  if (tensor.dtype == DType::kBF16)
    return static_cast<const BFloat*>(upload(name, tensor.data, tensor.nbytes));
  std::vector<BFloat> bits(tensor.numel());
  convert_weight(name, bits.data());
  return static_cast<const BFloat*>(upload(name, bits.data(), bits.size() * 2));
}

void Runtime::convert_weight(const std::string& name, BFloat* dst) const {
  const auto& tensor = checkpoint.at(name);
  const auto values = allow_clip_fp8 && tensor.dtype == DType::kF8E4M3
                          ? text::clip_dense_values(checkpoint, name)
                          : to_f32(tensor);
  for (size_t i = 0; i < values.size(); ++i)
    dst[i] = __float2bfloat16(values[i]);
}

const float* Runtime::float_weight(const std::string& name) {
  const auto key = name + ":f32";
  if (const auto* ptr = layer_weight(key))
    return static_cast<const float*>(ptr);
  auto it = storage_.find(key);
  if (it != storage_.end())
    return reinterpret_cast<const float*>(it->second.get());
  const auto values = to_f32(checkpoint.at(name));
  return static_cast<const float*>(upload(key, values.data(), values.size() * 4));
}

Tensor Runtime::project(ProjectionInput& input, const std::string& name) {
  const auto& x = input.x;
  // Only specialize single-token decoding after the dense matrix has been
  // prepared. Streamed, packed, biased and unrotated weights use normal dispatch.
  if (x.rows == 1 && cache_dense_weights) {
    auto it = linears_.find(name);
    if (it != linears_.end()) {
      auto w = it->second;
      if (w.format == cuda::QuantFormat::kBF16 && w.convrot && !w.has_bias() &&
          !w.pre_quant_scale && x.cols == w.in_features) {
        if (input.group != w.convrot_group) {
          input.rotated = Tensor(1, x.cols);
          cuda::launch_convrot(x.ptr(), input.rotated.ptr(), 1, x.cols, w.convrot_group,
                               capture_stream_);
          input.group = w.convrot_group;
        }
        w.convrot = false;
        Tensor y(1, w.out_features);
        linear.forward_prepared(w, static_cast<const BFloat*>(w.data), input.rotated.ptr(),
                                1, y.ptr(), scratch);
        return y;
      }
    }
  }
  return project(x, name);
}

Tensor Runtime::project(const Tensor& x, const std::string& name, bool fuse_bias) {
  auto it = linears_.find(name);
  if (it == linears_.end()) {
    const auto& tensor = checkpoint.at(name + ".weight");
    const bool packed =
        tensor.dtype == DType::kI8 && is_packed_int8_weight(checkpoint, name + ".weight");
    if (tensor.shape.size() < 2 || tensor.shape[0] <= 0 ||
        (!packed && tensor.numel() / tensor.shape[0] != x.cols))
      throw std::invalid_argument("linear shape mismatch: " + name);
    cuda::QuantWeight w;
    w.in_features = x.cols;
    w.out_features = int(tensor.shape[0]);
    if (packed) {
      if (checkpoint.find(name + ".bias"))
        throw std::invalid_argument("packed projection with bias: " + name);
      const auto u = read_packed_int8_weight(checkpoint, name + ".weight", w.out_features, x.cols);
      w.format = u.format == LinearWeightFormat::kW6A8 ? cuda::QuantFormat::kW6A8
                                                       : cuda::QuantFormat::kW4A8;
      w.packed_group_size = u.packed_group_size;
      w.data = upload(name + ":packed", u.data, u.data_bytes);
      w.block_scale = static_cast<const uint8_t*>(
          upload(name + ".weight_s_rel", u.block_scale, u.block_scale_count));
      w.weight_scale = float_weight(name + ".weight_s_channel");
      if (u.w4_codebook)
        w.w4_codebook = float_weight(name + ".weight_codebook");
      w.convrot = u.convrot;
      w.convrot_group = u.convrot_group;
    } else if (tensor.dtype == DType::kI8) {
      const auto state = read_int8_weight(checkpoint, name + ".weight", "CUDA model runtime");
      w.format = cuda::QuantFormat::kI8;
      w.data = upload(name + ":int8", tensor.data, tensor.nbytes);
      w.weight_scale = float_weight(name + ".weight_scale");
      w.per_channel_scale = true;
      w.convrot = state.rotation_group > 1;
      w.convrot_group = state.rotation_group;
    } else if (tensor.dtype == DType::kBF16 || tensor.dtype == DType::kF32 ||
               tensor.dtype == DType::kF16 || (allow_clip_fp8 && tensor.dtype == DType::kF8E4M3)) {
      w.format = cuda::QuantFormat::kBF16;
      w.data = weight(name + ".weight");
    } else
      throw std::invalid_argument("unsupported model weight dtype: " + name);
    if (checkpoint.find(name + ".bias")) {
      if (checkpoint.at(name + ".bias").shape != std::vector<int64_t>{w.out_features})
        throw std::invalid_argument("linear bias shape mismatch: " + name);
      w.bias = weight(name + ".bias");
      w.bias_format = cuda::QuantFormat::kBF16;
    }
    it = linears_.emplace(name, w).first;
  }
  auto& w = it->second;
  if (x.cols != w.in_features)
    throw std::invalid_argument("linear input mismatch: " + name);
  Tensor y(x.rows, w.out_features);
  scratch.reserve(cuda::linear_workspace_bytes(w, x.rows, cuda::ComputeType::kBF16));
  cuda::Workspace::Scope scope(scratch);
  const BFloat* cached = nullptr;
  if (cache_dense_weights && (active_prefix_.empty() || layers_->cache_dense()) &&
      !cuda::is_packed_int8(w.format)) {
    auto prepared = prepared_.find(name);
    if (prepared == prepared_.end()) {
      const auto* dense = linear.prepare(w, scratch);
      cuda::DeviceBuffer<BFloat> copy(size_t(w.in_features) * w.out_features);
      SLOPFAB_CUDA_CHECK(cudaMemcpy(copy.get(), dense, copy.nbytes(), cudaMemcpyDeviceToDevice));
      prepared = prepared_.emplace(name, std::move(copy)).first;
      if (w.format == cuda::QuantFormat::kI8)
        storage_.erase(name + ":int8");
      // The dense copy owns the matrix independently of the layer slot.
      // Keep ConvRot, but drop the original matrix and scale pointers.
      w.data = prepared->second.get();
      w.format = cuda::QuantFormat::kBF16;
      w.weight_scale = nullptr;
      w.per_channel_scale = false;
    }
    cached = prepared->second.get();
  }
  if (w.has_bias() && fuse_bias) {
    // torch.nn.Linear adds bias to the FP32 accumulator before BF16 rounding.
    // H3's existing runner deliberately uses its own post-rounding bias contract.
    const auto* dense = cached ? cached : linear.prepare(w, scratch);
    const BFloat* input = x.ptr();
    if (w.convrot) {
      auto* rotated = scratch.alloc_n<BFloat>(size_t(x.rows) * x.cols);
      cuda::launch_convrot(input, rotated, x.rows, x.cols, w.convrot_group, nullptr);
      input = rotated;
    }
    TemporaryBuffer<float> accumulator(size_t(x.rows) * w.out_features,
                                       TemporaryBufferKind::kScratch);
    const float alpha = 1.f, beta = 0.f;
    SLOPFAB_CUBLAS_CHECK(cuda::cublas_gemm_ex(
        blas, CUBLAS_OP_T, CUBLAS_OP_N, w.out_features, x.rows, w.in_features, &alpha, dense,
        CUDA_R_16BF, w.in_features, input, CUDA_R_16BF, w.in_features, &beta, accumulator.get(),
        CUDA_R_32F, w.out_features, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    const int n = x.rows * w.out_features;
    fused_bias<<<(n + 255) / 256, 256>>>(accumulator.get(), static_cast<const BFloat*>(w.bias),
                                         y.ptr(), n, w.out_features);
  } else if (cached)
    linear.forward_prepared(w, cached, x.ptr(), x.rows, y.ptr(), scratch);
  else
    linear.forward(w, x.ptr(), x.rows, y.ptr(), scratch);
  return y;
}

Tensor Runtime::norm(const Tensor& x, const std::string& name, int width, bool offset,
                     const Tensor* mod, int shift, const Tensor* gate, float epsilon) {
  if (!width)
    width = x.cols;
  if (width <= 0 || x.cols % width || checkpoint.at(name).numel() != width ||
      (mod && (shift < 0 || size_t(shift + 2) * x.cols > mod->data.size())) ||
      (gate && (gate->rows != x.rows || gate->cols != x.cols)))
    throw std::invalid_argument("normalization shape mismatch: " + name);
  Tensor y(x.rows, x.cols);
  norm_kernel<<<x.rows * x.cols / width, 256, 0, capture_stream_>>>(
      x.ptr(), weight(name), y.ptr(), width, x.cols, offset, mod ? mod->ptr() : nullptr, shift,
      gate ? gate->ptr() : nullptr, epsilon);
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
  return y;
}

namespace {
template <typename T>
__global__ void cross_softmax(const float* scores, T* probabilities, int keys) {
  __shared__ float reduce[256];
  int q = blockIdx.x, t = threadIdx.x;
  float maximum = -INFINITY;
  for (int k = t; k < keys; k += 256)
    maximum = fmaxf(maximum, scores[size_t(q) * keys + k]);
  reduce[t] = maximum;
  __syncthreads();
  for (int d = 128; d; d /= 2) {
    if (t < d)
      reduce[t] = fmaxf(reduce[t], reduce[t + d]);
    __syncthreads();
  }
  maximum = reduce[0];
  __syncthreads(); // broadcast must finish before reusing reduction storage
  float sum = 0;
  for (int k = t; k < keys; k += 256)
    sum += expf(scores[size_t(q) * keys + k] - maximum);
  reduce[t] = sum;
  __syncthreads();
  for (int d = 128; d; d /= 2) {
    if (t < d)
      reduce[t] += reduce[t + d];
    __syncthreads();
  }
  sum = reduce[0];
  for (int k = t; k < keys; k += 256)
    probabilities[size_t(q) * keys + k] = T(expf(scores[size_t(q) * keys + k] - maximum) / sum);
}

template <typename T, typename U> __global__ void cast_attention(const T* x, U* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = U(x[i]);
}
}

Tensor Runtime::attend(const Tensor& q, const Tensor& k, const Tensor& v, int heads, int kv_heads,
                       bool causal, bool float_probabilities) {
  if ((causal && q.rows != k.rows) || k.rows != v.rows || k.cols != v.cols || q.cols % heads ||
      k.cols % kv_heads || q.cols / heads != k.cols / kv_heads)
    throw std::invalid_argument("attention tensor shape mismatch");
  if (causal) {
    text::CausalAttentionConfig config;
    config.seq_len = q.rows;
    config.num_heads = heads;
    config.num_kv_heads = kv_heads;
    config.head_dim = q.cols / heads;
    scratch.reserve(text::causal_attention_workspace_bytes(config));
    Tensor out(q.rows, q.cols);
    cuda::Workspace::Scope scope(scratch);
    text::causal_attention_forward(blas, nullptr, q.ptr(), k.ptr(), v.ptr(), out.ptr(), config,
                                   scratch);
    return out;
  }
  if (q.rows != k.rows && q.rows >= 128 && !float_probabilities &&
      q.cols / heads == 256 && heads == kv_heads) {
    // Batch full query tiles; retain the established arithmetic for tiny sequences.
    // Wide image heads: submit independent heads together instead of issuing
    // QK/softmax/PV separately for every head and every 128-query tile. Keep
    // FP32 scores and BF16 probabilities, matching the original dense path.
    // Bound workspace even for the largest image/reference token budgets.
    constexpr int tile = 128;
    const size_t head_bytes = size_t(std::min(tile, q.rows)) * k.rows * 6;
    const int limit = std::min(heads, int(std::max(size_t(1), (size_t(384) << 20) / head_bytes)));
    const int groups = (heads + limit - 1) / limit;
    // Balance groups: 9+9 uses less scratch and avoids a slow 17+1 tail.
    const int batch = (heads + groups - 1) / groups;
    Tensor out(q.rows, q.cols);
    TemporaryBuffer<float> scores(size_t(batch) * std::min(tile, q.rows) * k.rows,
                                  TemporaryBufferKind::kScratch);
    TemporaryBuffer<BFloat> probabilities(scores.size(), TemporaryBufferKind::kScratch);
    const float scale = 1.f / 16, one = 1, zero = 0;
    for (int first = 0; first < q.rows; first += tile) {
      const int count = std::min(tile, q.rows - first);
      const long long stride = static_cast<long long>(count) * k.rows;
      for (int head = 0; head < heads; head += batch) {
        const int count_heads = std::min(batch, heads - head);
        SLOPFAB_CUBLAS_CHECK(cuda::cublas_gemm_strided_batched_ex(
            blas, CUBLAS_OP_T, CUBLAS_OP_N, k.rows, count, 256, &scale,
            k.ptr() + head * 256, CUDA_R_16BF, k.cols, 256,
            q.ptr() + size_t(first) * q.cols + head * 256, CUDA_R_16BF, q.cols, 256,
            &zero, scores.get(), CUDA_R_32F, k.rows, stride, count_heads,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        cross_softmax<<<count * count_heads, 256>>>(scores.get(), probabilities.get(), k.rows);
        SLOPFAB_CUDA_CHECK(cudaGetLastError());
        SLOPFAB_CUBLAS_CHECK(cuda::cublas_gemm_strided_batched_ex(
            blas, CUBLAS_OP_N, CUBLAS_OP_N, 256, count, k.rows, &one,
            v.ptr() + head * 256, CUDA_R_16BF, v.cols, 256,
            probabilities.get(), CUDA_R_16BF, k.rows, stride, &zero,
            out.ptr() + size_t(first) * out.cols + head * 256, CUDA_R_16BF, out.cols, 256,
            count_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      }
    }
    return out;
  }
  if (q.rows == 1 && k.rows > 1 && !float_probabilities && heads % kv_heads == 0 &&
      temporary_buffer_pool(TemporaryBufferKind::kScratch)) {
    // Music AR decodes one query against its KV prefix. Batch the same query
    // position within each KV group across all KV heads. This preserves the
    // existing score/softmax/PV precision while reducing 3 * heads submissions
    // to 2 * (heads / kv_heads) + 1. Prefill and flow retain their own paths.
    const int dim = q.cols / heads, group = heads / kv_heads;
    const long long score_stride = static_cast<long long>(group) * k.rows;
    Tensor out(1, q.cols);
    TemporaryBuffer<float> scores(size_t(heads) * k.rows, TemporaryBufferKind::kScratch);
    TemporaryBuffer<BFloat> probabilities(scores.size(), TemporaryBufferKind::kScratch);
    const float scale = 1 / std::sqrt(float(dim)), one = 1, zero = 0;
    for (int g = 0; g < group; ++g)
      SLOPFAB_CUBLAS_CHECK(cuda::cublas_gemm_strided_batched_ex(
          blas, CUBLAS_OP_T, CUBLAS_OP_N, k.rows, 1, dim, &scale, k.ptr(), CUDA_R_16BF, k.cols, dim,
          q.ptr() + g * dim, CUDA_R_16BF, q.cols, group * dim, &zero,
          scores.get() + size_t(g) * k.rows, CUDA_R_32F, k.rows, score_stride, kv_heads,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    cross_softmax<<<heads, 256>>>(scores.get(), probabilities.get(), k.rows);
    SLOPFAB_CUDA_CHECK(cudaGetLastError());
    for (int g = 0; g < group; ++g)
      SLOPFAB_CUBLAS_CHECK(cuda::cublas_gemm_strided_batched_ex(
          blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, 1, k.rows, &one, v.ptr(), CUDA_R_16BF, v.cols, dim,
          probabilities.get() + size_t(g) * k.rows, CUDA_R_16BF, k.rows, score_stride, &zero,
          out.ptr() + g * dim, CUDA_R_16BF, out.cols, group * dim, kv_heads, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT));
    return out;
  }
  // Keep the tiled GEMM path for cross-attention, FP32 probabilities and widths
  // outside the fused contract. Ideogram's 256-wide self-attention is fused.
  if (q.rows != k.rows || float_probabilities ||
      (q.cols / heads != 64 && q.cols / heads != 128 && q.cols / heads != 256)) {
    const int dim = q.cols / heads, tile = 128;
    Tensor out(q.rows, q.cols);
    TemporaryBuffer<float> scores(size_t(std::min(tile, q.rows)) * k.rows,
                                  TemporaryBufferKind::kScratch);
    TemporaryBuffer<BFloat> probabilities(scores.size(), TemporaryBufferKind::kScratch);
    TemporaryBuffer<float> fp, fv, fo;
    if (float_probabilities) {
      fp = TemporaryBuffer<float>(scores.size(), TemporaryBufferKind::kScratch);
      fv = TemporaryBuffer<float>(size_t(v.rows) * v.cols, TemporaryBufferKind::kScratch);
      fo = TemporaryBuffer<float>(size_t(q.rows) * q.cols, TemporaryBufferKind::kScratch);
      cast_attention<<<(v.rows * v.cols + 255) / 256, 256>>>(v.ptr(), fv.get(), v.rows * v.cols);
    }
    const float scale = 1 / std::sqrt(float(dim)), one = 1, zero = 0;
    for (int head = 0; head < heads; ++head)
      for (int first = 0; first < q.rows; first += tile) {
        const int count = std::min(tile, q.rows - first), kh = head / (heads / kv_heads);
        SLOPFAB_CUBLAS_CHECK(cuda::cublas_gemm_ex(
            blas, CUBLAS_OP_T, CUBLAS_OP_N, k.rows, count, dim, &scale, k.ptr() + kh * dim,
            CUDA_R_16BF, k.cols, q.ptr() + size_t(first) * q.cols + head * dim, CUDA_R_16BF, q.cols,
            &zero, scores.get(), CUDA_R_32F, k.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (float_probabilities) {
          cross_softmax<<<count, 256>>>(scores.get(), fp.get(), k.rows);
          SLOPFAB_CUBLAS_CHECK(cuda::cublas_gemm_ex(
              blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, count, k.rows, &one, fv.get() + kh * dim,
              CUDA_R_32F, v.cols, fp.get(), CUDA_R_32F, k.rows, &zero,
              fo.get() + size_t(first) * out.cols + head * dim, CUDA_R_32F, out.cols,
              CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        } else {
          cross_softmax<<<count, 256>>>(scores.get(), probabilities.get(), k.rows);
          SLOPFAB_CUBLAS_CHECK(cuda::cublas_gemm_ex(
              blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, count, k.rows, &one, v.ptr() + kh * dim,
              CUDA_R_16BF, v.cols, probabilities.get(), CUDA_R_16BF, k.rows, &zero,
              out.ptr() + size_t(first) * out.cols + head * dim, CUDA_R_16BF, out.cols,
              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
      }
    if (float_probabilities)
      cast_attention<<<(q.rows * q.cols + 255) / 256, 256>>>(fo.get(), out.ptr(), q.rows * q.cols);
    return out;
  }
  AttentionDescriptor desc;
  desc.query_tokens = q.rows;
  desc.key_value_tokens = k.rows;
  desc.query_heads = heads;
  desc.key_value_heads = kv_heads;
  desc.head_dim = q.cols / heads;
  desc.mask = causal ? AttentionMask::kCausal : AttentionMask::kFull;
  cuda::AttentionExecutionPolicy policy;
  const auto plan = cuda::AttentionPlan::compile(desc, policy);
  scratch.reserve(plan.workspace_bytes());
  Tensor out(q.rows, q.cols);
  cuda::Workspace::Scope scope(scratch);
  plan.forward(blas, nullptr, q.ptr(), k.ptr(), v.ptr(), out.ptr(), scratch);
  return out;
}

void Runtime::finish_layer() {
  if (layers_->prefetched() && (!cache_dense_weights || !layers_->cache_dense())) {
    // The producer publishes immutable addresses. Even when only the INT8
    // weights fit, their descriptors and scales stay valid across visits.
    active_prefix_.clear();
    layers_->finish();
  } else if (layers_->cache_dense()) {
    // A failed DirectStorage heap can be replaced on any upload. Only retain
    // descriptors backed entirely by our own dense copy. Rebuilding these
    // would parse quantization metadata and scan every scale on every token.
    for (auto it = linears_.lower_bound(active_prefix_);
         it != linears_.end() && it->first.rfind(active_prefix_, 0) == 0;) {
      if (!it->second.has_bias() && prepared_.count(it->first))
        ++it;
      else {
        all_prepared_ = false;
        it = linears_.erase(it);
      }
    }
    active_prefix_.clear();
    layers_->finish();
  } else {
    const auto prefix = active_prefix_;
    release_prefix(prefix);
  }
}

void Runtime::release_prefix(const std::string& prefix) {
  for (auto it = prepared_.begin(); it != prepared_.end();)
    if (it->first.rfind(prefix, 0) == 0)
      it = prepared_.erase(it);
    else
      ++it;
  // DeviceBuffer destruction waits for outstanding uses before freeing storage.
  for (auto it = linears_.begin(); it != linears_.end();)
    if (it->first.rfind(prefix, 0) == 0)
      it = linears_.erase(it);
    else
      ++it;
  for (auto it = storage_.begin(); it != storage_.end();)
    if (it->first.rfind(prefix, 0) == 0)
      it = storage_.erase(it);
    else
      ++it;
  for (auto it = stacks_.begin(); it != stacks_.end();) {
    if (it->first.rfind(prefix, 0) == 0) {
      if (layers_ == it->second.get())
        layers_ = nullptr;
      it = stacks_.erase(it);
    } else
      ++it;
  }
  if (layers_ && prefix == active_prefix_) {
    active_prefix_.clear();
    layers_->finish();
  }
}

Tensor from_host(const std::vector<float>& values, int rows, int cols) {
  if (values.size() != size_t(rows) * cols)
    throw std::invalid_argument("tensor upload shape");
  Tensor result(rows, cols);
  std::vector<BFloat> bits(values.size());
  for (size_t i = 0; i < bits.size(); ++i)
    bits[i] = __float2bfloat16(values[i]);
  SLOPFAB_CUDA_CHECK(
      cudaMemcpy(result.ptr(), bits.data(), bits.size() * 2, cudaMemcpyHostToDevice));
  return result;
}

std::vector<float> to_host(const Tensor& x) {
  std::vector<BFloat> bits(size_t(x.rows) * x.cols);
  SLOPFAB_CUDA_CHECK(cudaMemcpy(bits.data(), x.ptr(), bits.size() * 2, cudaMemcpyDeviceToHost));
  std::vector<float> values(bits.size());
  for (size_t i = 0; i < bits.size(); ++i)
    values[i] = __bfloat162float(bits[i]);
  return values;
}

Tensor slice(const Tensor& x, int offset, int cols, int groups) {
  if (groups <= 0 || cols <= 0 || x.cols % groups || cols % groups || offset < 0 ||
      offset + cols / groups > x.cols / groups)
    throw std::invalid_argument("slice shape mismatch");
  Tensor out(x.rows, cols);
  slice_kernel<<<(x.rows * cols + 255) / 256, 256>>>(x.ptr(), out.ptr(), x.rows, x.cols, offset,
                                                     cols, groups);
  return out;
}

Tensor concatenate(const Tensor& a, const Tensor& b) {
  if (a.cols != b.cols)
    throw std::invalid_argument("concatenate width mismatch");
  Tensor out(a.rows + b.rows, a.cols);
  SLOPFAB_CUDA_CHECK(cudaMemcpy(out.ptr(), a.ptr(), a.data.nbytes(), cudaMemcpyDeviceToDevice));
  SLOPFAB_CUDA_CHECK(cudaMemcpy(out.ptr() + size_t(a.rows) * a.cols, b.ptr(), b.data.nbytes(),
                                cudaMemcpyDeviceToDevice));
  return out;
}

void residual(Tensor& x, const Tensor& update, const Tensor* mod, int gate, cudaStream_t stream) {
  if (x.rows != update.rows || x.cols != update.cols ||
      (mod && (gate < 0 || size_t(gate + 1) * x.cols > mod->data.size())))
    throw std::invalid_argument("residual shape mismatch");
  const int n = x.rows * x.cols;
  residual_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x.ptr(), update.ptr(), n, x.cols,
                                                       mod ? mod->ptr() : nullptr, gate);
}

Tensor activate(const Tensor& x, const Tensor* gate, bool situ, bool sigmoid_gate,
                cudaStream_t stream) {
  if (gate && (x.rows != gate->rows || x.cols != gate->cols))
    throw std::invalid_argument("activation gate shape mismatch");
  Tensor y(x.rows, x.cols);
  const int n = x.rows * x.cols;
  act_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x.ptr(), gate ? gate->ptr() : nullptr, y.ptr(), n,
                                                  situ, sigmoid_gate);
  return y;
}

void activate_gated_in_place(Tensor& x, const Tensor& gate) {
  if (x.rows != gate.rows || x.cols != gate.cols)
    throw std::invalid_argument("activation gate shape mismatch");
  const int n = x.rows * x.cols;
  act_kernel<<<(n + 255) / 256, 256>>>(x.ptr(), gate.ptr(), x.ptr(), n, false, false);
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
}

void rotary(Tensor& x, int heads, const Tensor& rope, int dim) {
  const int n = x.rows * heads * dim / 2;
  rope_kernel<<<(n + 255) / 256, 256>>>(x.ptr(), rope.ptr(), x.rows, heads, x.cols / heads, dim);
}

Tensor image_rope(int height, int width, int length, bool text_only) {
  const int pixels = text_only ? 0 : height * width, rows = pixels + length;
  std::vector<float> table(size_t(rows) * 128);
  for (int r = 0; r < rows; ++r) {
    const float pos[] = {0.f, float(r < pixels ? length : r - pixels),
                         r < pixels ? r / width - (height - 1) * .5f : 0.f,
                         r < pixels ? r % width - (width - 1) * .5f : 0.f};
    for (int axis = 0; axis < 4; ++axis)
      for (int i = 0; i < 16; ++i) {
        float phase = pos[axis] / std::pow(10000.f, i / 16.f);
        table[r * 128 + axis * 16 + i] = std::sin(phase);
        table[r * 128 + 64 + axis * 16 + i] = std::cos(phase);
      }
  }
  return from_host(table, rows, 128);
}

Tensor text_rope(int length) {
  std::vector<float> table(size_t(length) * 64);
  for (int r = 0; r < length; ++r)
    for (int i = 0; i < 32; ++i) {
      float phase = r / std::pow(10000000.f, i / 32.f);
      table[r * 64 + i] = std::sin(phase);
      table[r * 64 + 32 + i] = std::cos(phase);
    }
  return from_host(table, length, 64);
}
} // namespace slopfab::moss
