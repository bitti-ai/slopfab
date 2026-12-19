// Causal DAC codec for the consolidated Drama 3 checkpoint. Activations use
// [time, channels] throughout. The checkpoint uses PyTorch convolution layouts.
#include "drama3.h"
#include "../dit/layer_stream.h"
#include "slopfab/cuda/device.h"
#include "slopfab/cuda/gemm.cuh"
#include "slopfab/safetensors.h"
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace slopfab::drama3 {
namespace {
using Buffer = cuda::DeviceBuffer<float>;

struct Matrix {
  int n, c;
  Buffer data;

  Matrix(int rows, int cols) : n(rows), c(cols), data(size_t(n) * c) {
  }

  float* ptr() const {
    return const_cast<float*>(data.get());
  }

  int blocks() const {
    return (n * c + 255) / 256;
  }
};

__global__ void point(float* x, const float* w, const float* other, const float* scale, int n,
                      int c, int op) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)
    return;
  float v = x[i], a = w ? w[i % c] : 0;
  if (op == 0)
    v += a;
  else if (op == 1) {
    float s = sinf(v * a);
    v += s * s / (a + 1e-9f);
  } else if (op == 2)
    v += other[i] * (scale ? scale[i % c] : 1.f);
  else if (op == 3)
    v = v / (1.f + expf(-v)) * other[i];
  else if (op == 4)
    v = .5f * v * (1.f + erff(.70710678118f * v));
  else if (op == 5)
    v = tanhf(v);
  x[i] = v;
}

__global__ void patch(const float* x, float* y, int count, int first, int width, int kernel,
                      int stride, int dilation) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count)
    return;
  int row = first + i / (kernel * width);
  int t = (row + 1) * stride - 1 - (kernel - 1 - i % kernel) * dilation;
  y[i] = t < 0 ? 0.f : x[t * width + (i / kernel) % width];
}

__global__ void fold(const float* x, float* y, const float* bias, int count, int width, int kernel,
                     int stride) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count)
    return;
  int t = i / width, c = i % width;
  float a = bias[c];
  for (int j = t % stride; j < kernel && j <= t; j += stride)
    a += x[((t - j) / stride * width + c) * kernel + j];
  y[i] = a;
}

__global__ void depth(const float* x, float* y, const float* w, const float* b, int count) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < count) {
    float a = b[i % 1024];
    for (int k = 0; k < 7 && k <= i / 1024; k++)
      a += x[i - k * 1024] * w[i % 1024 * 7 + 6 - k];
    y[i] = a;
  }
}

__global__ void normalize(const float* x, float* y, const float* w, const float* bias) {
  int t = threadIdx.x, r = blockIdx.x * 1024;
  __shared__ float a[256], b[256];
  float sum = 0, sq = 0;
  for (int j = t; j < 1024; j += 256) {
    float v = x[r + j];
    sum += v;
    sq += v * v;
  }
  a[t] = sum;
  b[t] = sq;
  __syncthreads();
  for (int d = 128; d; d /= 2) {
    if (t < d) {
      a[t] += a[t + d];
      b[t] += b[t + d];
    }
    __syncthreads();
  }
  float m = bias ? a[0] / 1024 : 0;
  float inv = rsqrtf(fmaxf(b[0] / 1024 - m * m, 0.f) + (bias ? 1e-6f : 1e-5f));
  for (int j = t; j < 1024; j += 256)
    y[r + j] = (x[r + j] - m) * inv * w[j] + (bias ? bias[j] : 0);
}

__global__ void rope(float* x) {
  int pos = blockIdx.x;
  for (int i = threadIdx.x; i < 1024; i += 256) {
    float angle = pos * powf(10000.f, -float(i % 32) / 32);
    float c = __bfloat162float(__float2bfloat16(cosf(angle)));
    float s = __bfloat162float(__float2bfloat16(sinf(angle)));
    float* pair = x + pos * 3072 + 2 * i;
    float u = pair[0], v = pair[1];
    pair[0] = c * u - s * v;
    pair[1] = s * u + c * v;
  }
}

// One warp per query head, sharing its local causal softmax.
__global__ void window_attention(const float* qkv, float* out, int window) {
  int t = threadIdx.x, pos = blockIdx.x / 16, h = blockIdx.x % 16;
  int begin = max(0, pos + 1 - window);
  qkv += h * 64;
  auto q = qkv + pos * 3072;
  __shared__ float scores[512];
  float peak = -3.402823466e38f;
  for (int i = begin; i <= pos; i++) {
    auto k = qkv + i * 3072 + 1024;
    float v = (q[t] * k[t] + q[t + 32] * k[t + 32]) * .125f;
    for (int j = 16; j; j /= 2)
      v += __shfl_xor_sync(0xffffffff, v, j);
    if (!t)
      scores[i - begin] = v;
    peak = fmaxf(peak, v);
  }
  __syncwarp();
  float sum = 0;
  for (int i = t; i <= pos - begin; i += 32)
    sum += scores[i] = expf(scores[i] - peak);
  for (int j = 16; j; j /= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, j);
  __syncwarp();
  float a = 0, b = 0;
  for (int i = begin; i <= pos; i++) {
    auto v = qkv + i * 3072 + 2048;
    a += scores[i - begin] * v[t];
    b += scores[i - begin] * v[t + 32];
  }
  out[blockIdx.x * 64 + t] = a / sum;
  out[blockIdx.x * 64 + t + 32] = b / sum;
}

class Codec {
  SafeTensors file;
  cublasHandle_t blas = nullptr;

  // Only the active half of the codec is needed. A retained stack avoids
  // allocating and re-uploading every convolution for each waveform window.
  dit::LayerWeights weights{1};
  bool resident = false;

  struct Parameter {
    const float* view = nullptr;
    Buffer temporary;

    const float* get() const {
      return view ? view : temporary.get();
    }
  };

  Parameter load(const std::string& name, size_t count) {
    const auto& w = file.at(name);
    if (w.dtype != DType::kF32 || w.nbytes != count * sizeof(float))
      throw std::invalid_argument("invalid Drama 3 codec tensor: " + name);
    Parameter result;
    if (resident) {
      result.view = static_cast<const float*>(weights.find(name));
      if (!result.view)
        throw std::logic_error("Drama 3 codec parameter was not scheduled: " + name);
    } else {
      result.temporary.allocate(count);
      dit::upload_weight(file, result.temporary.get(), w.data, w.nbytes);
    }
    return result;
  }

  void activate(Matrix& x, int op, const std::string& name = {}, const Matrix* other = nullptr) {
    auto w = name.empty() ? Parameter{} : load(name, x.c);
    point<<<x.blocks(), 256>>>(x.ptr(), w.get(), other ? other->ptr() : nullptr,
                               op == 2 ? w.get() : nullptr, x.n * x.c, x.c, op);
  }

  Matrix conv(const Matrix& x, const std::string& p, int width, int k, int stride = 1,
              int dilation = 1, bool trans = false, bool bias = true) {
    auto w = load(p + ".weight", size_t(x.c) * width * k);
    Matrix y(trans ? x.n * stride : x.n / stride, width);
    if (trans) {
      Matrix cols(x.n, width * k);
      cuda::gemm_nn(blas, x.ptr(), w.get(), cols.ptr(), x.n, width * k, x.c);
      auto b = load(p + ".bias", width);
      fold<<<y.blocks(), 256>>>(cols.ptr(), y.ptr(), b.get(), y.n * y.c, width, k, stride);
    } else {
      // Tile the unfolded convolution so a long clip does not need a full
      // waveform-sized im2col buffer for every tap.
      int tile = std::min(y.n, std::max(1, (16 << 20) / (x.c * k)));
      Buffer cols(k == 1 ? 0 : tile * x.c * k);
      for (int start = 0; start < y.n; start += tile) {
        int n = std::min(tile, y.n - start), count = n * x.c * k;
        if (k != 1)
          patch<<<(count + 255) / 256, 256>>>(x.ptr(), cols.get(), count, start, x.c, k, stride,
                                              dilation);
        cuda::gemm_nt(blas, k == 1 ? x.ptr() + start * x.c : cols.get(), w.get(),
                      y.ptr() + start * width, n, width, x.c * k);
      }
      if (bias)
        activate(y, 0, p + ".bias");
    }
    return y;
  }

  Matrix linear(const Matrix& x, const std::string& p, int width, bool bias = false) {
    return conv(x, p, width, 1, 1, 1, false, bias);
  }

  Matrix norm(const Matrix& x, const std::string& p, bool layer = false) {
    auto w = load(p + ".weight", 1024), b = layer ? load(p + ".bias", 1024) : Parameter{};
    Matrix y(x.n, 1024);
    normalize<<<x.n, 256>>>(x.ptr(), y.ptr(), w.get(), b.get());
    return y;
  }

  Matrix transform(Matrix x, const std::string& p, int layers, int window) {
    for (int i = 0; i < layers; i++) {
      auto name = p + ".layers." + std::to_string(i) + ".";
      auto qkv = linear(norm(x, name + "attention_norm"), name + "attention.wqkv", 3072);
      rope<<<x.n, 256>>>(qkv.ptr());
      Matrix att(x.n, 1024);
      window_attention<<<x.n * 16, 32>>>(qkv.ptr(), att.ptr(), window);
      auto projected = linear(att, name + "attention.wo", 1024);
      activate(x, 2, name + "attention_layer_scale.gamma", &projected);
      auto f = norm(x, name + "ffn_norm");
      auto gate = linear(f, name + "feed_forward.w1", 3072);
      auto up = linear(f, name + "feed_forward.w3", 3072);
      activate(gate, 3, {}, &up);
      auto down = linear(gate, name + "feed_forward.w2", 1024);
      activate(x, 2, name + "ffn_layer_scale.gamma", &down);
    }
    return norm(x, p + ".norm");
  }

  Matrix resample(Matrix x, bool up) {
    for (int i = 0; i < 2; ++i) {
      auto p = std::string(up ? "quantizer.upsample." : "quantizer.downsample.") +
               std::to_string(i) + ".";
      x = conv(x, p + "0.conv", 1024, 2, 2, 1, up);
      p += "1.";
      Matrix y(x.n, 1024);
      auto w = load(p + "dwconv.conv.weight", 7168), b = load(p + "dwconv.conv.bias", 1024);
      depth<<<x.blocks(), 256>>>(x.ptr(), y.ptr(), w.get(), b.get(), x.n * 1024);
      y = linear(norm(y, p + "norm", true), p + "pwconv1", 4096, true);
      activate(y, 4);
      y = linear(y, p + "pwconv2", 1024, true);
      activate(x, 2, p + "gamma", &y);
    }
    return x;
  }

  void residuals(Matrix& x, const std::string& p, int start) {
    int dilation = 1;
    for (int i = start; i < start + 3; i++, dilation *= 3) {
      auto q = p + std::to_string(i) + ".block.";
      Matrix y(x.n, x.c);
      SLOPFAB_CUDA_CHECK(
          cudaMemcpyAsync(y.ptr(), x.ptr(), x.data.nbytes(), cudaMemcpyDeviceToDevice));
      activate(y, 1, q + "0.alpha");
      y = conv(y, q + "1.conv", x.c, 7, 1, dilation);
      activate(y, 1, q + "2.alpha");
      y = linear(y, q + "3.conv", x.c, true);
      activate(x, 2, {}, &y);
    }
  }

  // RVQ operates on just eight coordinates per code. Keep the small tables on
  // the host and use the exact cosine nearest neighbor for voice references.
  std::vector<float> quantize(Codes* codes, int count, std::vector<float>* residual) {
    std::vector<float> latent(size_t(count) * 1024);
    for (int book = 0; book < 10; book++) {
      std::string p = book ? "quantizer.quantizer.quantizers." + std::to_string(book - 1) + "."
                           : "quantizer.semantic_quantizer.quantizers.0.";
      auto read = [&](const std::string& name, int n) {
        const auto& w = file.at(p + name);
        if (w.dtype != DType::kF32 || w.numel() != n)
          throw std::invalid_argument("invalid Drama 3 codebook: " + p + name);
        return static_cast<const float*>(w.data);
      };
      int size = book ? 1024 : 4096;
      auto table = read("codebook.weight", size * 8);
      auto w = read("out_proj.weight", 8192), b = read("out_proj.bias", 1024);
      for (int t = 0; t < count; t++) {
        if (residual) {
          auto proj = read("in_proj.weight", 8192), bias = read("in_proj.bias", 8);
          float z[8];
          for (int i = 0; i < 8; i++) {
            z[i] = bias[i];
            for (int j = 0; j < 1024; j++)
              z[i] += (*residual)[t * 1024 + j] * proj[i * 1024 + j];
          }
          float best = std::numeric_limits<float>::lowest();
          for (int k = 0; k < size; k++) {
            float dot = 0, sq = 0;
            for (int j = 0; j < 8; j++) {
              float v = table[k * 8 + j];
              dot += v * z[j];
              sq += v * v;
            }
            float score = dot / std::sqrt(std::max(1e-24f, sq));
            if (score > best) {
              best = score;
              codes[t][book] = k;
            }
          }
        }
        auto v = table + 8 * codes[t][book];
        for (int i = 0; i < 1024; i++) {
          float y = b[i];
          for (int j = 0; j < 8; j++)
            y += v[j] * w[i * 8 + j];
          latent[t * 1024 + i] += y;
          if (residual)
            (*residual)[t * 1024 + i] -= y;
        }
      }
    }
    return latent;
  }

public:
  Codec(const Options& o, bool encoder) {
    file.open(o.codec);
    for (const auto& [key, tensor] : file.tensors()) {
      if (key.rfind(encoder ? "encoder." : "decoder.", 0) == 0 ||
          key.rfind(encoder ? "quantizer.pre_module." : "quantizer.post_module.", 0) == 0 ||
          key.rfind(encoder ? "quantizer.downsample." : "quantizer.upsample.", 0) == 0)
        weights.add(0, key, tensor.data, tensor.nbytes);
    }
    // Leave room for full-rate residuals and transposed-convolution scratch.
    resident = weights.reserve(file, nullptr, "Drama 3 codec", size_t(-1), 0, false, true,
                               size_t(2560) << 20);
    if (resident) {
      weights.begin_pass();
      weights.acquire(0);
    }
    SLOPFAB_CUBLAS_CHECK(cuda::cublas_create(&blas));
  }

  ~Codec() {
    if (blas)
      cuda::cublas_destroy(blas);
  }

  std::vector<Codes> reference(const std::vector<float>& audio) {
    int frames = int((audio.size() + hop - 1) / hop);
    Matrix x(frames * hop, 1);
    SLOPFAB_CUDA_CHECK(cudaMemset(x.ptr(), 0, x.data.nbytes()));
    SLOPFAB_CUDA_CHECK(cudaMemcpy(x.ptr(), audio.data(), audio.size() * 4, cudaMemcpyHostToDevice));
    x = conv(x, "encoder.block.0.conv", 64, 7);
    int index = 1;
    for (int stride : {2, 4, 8, 8}) {
      auto p = "encoder.block." + std::to_string(index++) + ".block.";
      residuals(x, p, 0);
      activate(x, 1, p + "3.alpha");
      x = conv(x, p + "4.conv", x.c * 2, 2 * stride, stride);
    }
    x = transform(std::move(x), "encoder.block.4.block.5", 4, 512);
    activate(x, 1, "encoder.block.5.alpha");
    x = conv(x, "encoder.block.6.conv", 1024, 3);
    x = transform(resample(std::move(x), false), "quantizer.pre_module", 8, 128);
    std::vector<float> residual(x.data.size());
    SLOPFAB_CUDA_CHECK(
        cudaMemcpy(residual.data(), x.ptr(), x.data.nbytes(), cudaMemcpyDeviceToHost));
    std::vector<Codes> codes(frames);
    quantize(codes.data(), frames, &residual);
    return codes;
  }

  std::vector<float> waveform(Codes* codes, int count) {
    auto z = quantize(codes, count, nullptr);
    Matrix x(count, 1024);
    SLOPFAB_CUDA_CHECK(cudaMemcpy(x.ptr(), z.data(), x.data.nbytes(), cudaMemcpyHostToDevice));
    x = resample(transform(std::move(x), "quantizer.post_module", 8, 128), true);
    x = conv(x, "decoder.model.0.conv", 1536, 7);
    int index = 1;
    for (int stride : {8, 8, 4, 2}) {
      auto p = "decoder.model." + std::to_string(index++) + ".block.";
      activate(x, 1, p + "0.alpha");
      x = conv(x, p + "1.conv", x.c / 2, 2 * stride, stride, 1, true);
      residuals(x, p, 2);
    }
    activate(x, 1, "decoder.model.5.alpha");
    x = conv(x, "decoder.model.6.conv", 1, 7);
    activate(x, 5);
    std::vector<float> pcm(x.n);
    SLOPFAB_CUDA_CHECK(cudaMemcpy(pcm.data(), x.ptr(), x.data.nbytes(), cudaMemcpyDeviceToHost));
    if (!std::all_of(pcm.begin(), pcm.end(), [](float v) {
          return std::isfinite(v);
        }))
      throw std::runtime_error("Drama 3 codec produced non-finite audio");
    return pcm;
  }
};
} // namespace

std::vector<Codes> encode(const Options& o, const std::vector<float>& pcm) {
  return Codec(o, true).reference(pcm);
}

std::vector<float> decode(const Options& o, const std::vector<Codes>& frames) {
  Codec codec(o, false);
  std::vector<float> result;
  result.reserve(frames.size() * hop);
  // Retain causal history across windows without buffering a whole-recording activation.
  for (int i = 0; i < int(frames.size()); i += 256) {
    o.progress("codec", i, int(frames.size()));
    int first = std::max(0, i - 320), end = std::min(int(frames.size()), i + 256);
    std::vector<Codes> window(frames.begin() + first, frames.begin() + end);
    auto audio = codec.waveform(window.data(), int(window.size()));
    result.insert(result.end(), audio.begin() + (i - first) * hop, audio.end());
  }
  return result;
}
} // namespace slopfab::drama3
