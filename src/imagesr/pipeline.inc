#include "backend.h"
#include "../fibo/runtime.cuh"
#include <cmath>
#include <limits>

namespace slopfab::imagesr {
namespace {
namespace gpu = slopfab::SLOPFAB_MOSS_NS;
namespace ops = slopfab::SLOPFAB_FIBO_NS;
using gpu::Runtime;
using gpu::Tensor;

#ifdef SLOPFAB_IMAGE_VULKAN
using Tables = vulkan::DeviceTensor;
enum ImageSrOp { AdaptiveLayerNorm = 39, GatedAdd = 40 }; // tensor_krea.comp

void rotate(Tensor& x, Tables& c, Tables& s) {
  uint32_t n = x.rows * x.cols / 2;
  gpu::dispatch(*x.engine, x.data, c, s, x.data,
                {krea_vulkan::Rotary, n, width / heads, heads, 1}, (n + 255) / 256);
}

Tensor adaln(const Tensor& x, Tables& m, int offset) {
  Tensor y(x.rows, x.cols);
  gpu::dispatch(*x.engine, x.data, m, m, y.data,
                {AdaptiveLayerNorm, uint32_t(x.rows), width, uint32_t(offset), 0, 0, gpu::float_bits(1e-5f)},
                x.rows);
  return y;
}

void update(Tensor& x, const Tensor& y, Tables& m, int gate, int bias = 0) {
  uint32_t n = x.rows * x.cols;
  gpu::dispatch(*x.engine, x.data, y.data, m, x.data,
                {GatedAdd, n, width, uint32_t(gate), uint32_t(bias)}, (n + 255) / 256);
}
#else
using Tables = cuda::DeviceBuffer<float>;
using gpu::BFloat;

void rotate(Tensor& x, Tables& c, Tables& s) {
  ops::rope(x, heads, c, s, true);
}

struct DeviceScope {
  int previous;
  explicit DeviceScope(int device) {
    SLOPFAB_CUDA_CHECK(cudaGetDevice(&previous));
    SLOPFAB_CUDA_CHECK(cudaSetDevice(device));
  }
  ~DeviceScope() { cudaSetDevice(previous); }
};

__global__ void normalize(const BFloat* x, BFloat* y, const float* shift) {
  __shared__ float sum[256], square[256];
  const int t = threadIdx.x, row = blockIdx.x * width;
  float s = 0, ss = 0;
  for (int c = t; c < width; c += 256) {
    const float a = __bfloat162float(x[row + c]);
    s += a;
    ss += a * a;
  }
  sum[t] = s;
  square[t] = ss;
  __syncthreads();
  for (int d = 128; d; d /= 2) {
    if (t < d) {
      sum[t] += sum[t + d];
      square[t] += square[t + d];
    }
    __syncthreads();
  }
  const float mean = sum[0] / width;
  const float inv = rsqrtf(fmaxf(square[0] / width - mean * mean, 0.f) + 1e-5f);
  for (int c = t; c < width; c += 256) {
    const float a = (__bfloat162float(x[row + c]) - mean) * inv;
    y[row + c] = __float2bfloat16(a * (1.f + shift[width + c]) + shift[c]);
  }
}

__global__ void gated_add(BFloat* x, const BFloat* y, int n, const float* gate, const float* bias) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int c = i % width;
    BFloat a = __float2bfloat16(fmaf(__bfloat162float(y[i]), gate[c], __bfloat162float(x[i])));
    x[i] = bias ? __float2bfloat16(__bfloat162float(a) + bias[c]) : a;
  }
}

Tensor adaln(const Tensor& x, Tables& m, int offset) {
  Tensor y(x.rows, x.cols);
  normalize<<<x.rows, 256>>>(x.ptr(), y.ptr(), m.get() + offset);
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
  return y;
}

void update(Tensor& x, const Tensor& y, Tables& m, int gate, int bias = 0) {
  const int n = x.rows * x.cols;
  gated_add<<<(n + 255) / 256, 256>>>(x.ptr(), y.ptr(), n, m.get() + gate,
                                     bias ? m.get() + bias : nullptr);
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
}
#endif

// Only the selected timestep is needed. Pack two (shift, scale, gate) triples
// and the baked cross-attention bias per block, followed by the final AdaLN.
Values select_rows(const SafeTensors& file, int row) {
  Values out;
  auto append = [&](const std::string& name, int fields) {
    const int n = fields * width;
    const auto* data = static_cast<const float*>(file.at(name).data) + row * n;
    out.insert(out.end(), data, data + n);
  };
  for (int i = 0; i < blocks; ++i) {
    auto p = prefix + std::to_string(i) + ".";
    append(p + "modulation_table", 6);
    append(p + "xattn_bias_table", 1);
  }
  append("out_layer.modulation_table", 2);
  return out;
}

struct Pipeline final : Backend {
#ifndef SLOPFAB_IMAGE_VULKAN
  DeviceScope device;
#endif
  Runtime vae;
  int side;
  std::unique_ptr<Runtime> transformer;
  Tables tables, cosine, sine;
  bool stream = false;

  Pipeline(const std::string& model, const std::string& path, int latent_side, int ordinal)
#ifdef SLOPFAB_IMAGE_VULKAN
      : vae(path, ordinal), side(latent_side) {
#else
      : device(ordinal), vae(path), side(latent_side) {
#endif
    validate_vae(vae.checkpoint);
    transformer = std::make_unique<Runtime>(model);
    validate_model(transformer->checkpoint);
  }

  Values encode(const Values& input) override {
    return gpu::encode_flux1(vae, input, side * 8, side * 8);
  }

  void begin_transformer(Schedule step, bool streaming) override {
    vae.release_prefix("encoder.");
    auto& rt = *transformer;
    stream = streaming;
    // Interleaved 3D RoPE, axes (time=0, y, x), dimensions (32,48,48).
    const int grid = side / 2;
    Values c(grid * grid * 64), s(c.size());
    for (int r = 0; r < grid * grid; ++r)
      for (int j = 0; j < 64; ++j) {
        const int pos = j < 40 ? r / grid : r % grid;
        const float angle = j < 16 ? 0.f : pos * std::pow(10000.f, -float((j - 16) % 24) / 24);
        c[r * 64 + j] = std::cos(angle);
        s[r * 64 + j] = std::sin(angle);
      }
    auto upload = [&](Tables& dst, const Values& values) {
#ifdef SLOPFAB_IMAGE_VULKAN
      dst = rt.engine->upload(values, 1, int(values.size()), true);
#else
      dst.allocate(values.size());
      dst.copy_from_host(values.data(), values.size());
#endif
    };
    upload(tables, select_rows(rt.checkpoint, step.row));
    upload(cosine, c);
    upload(sine, s);
#ifndef SLOPFAB_IMAGE_VULKAN
    if (!stream)
      rt.prefetch_layers(prefix, blocks, "ImageSR");
#endif
  }

  Values predict(const Values& patches, const std::function<void()>& poll) override {
    auto& rt = *transformer;
#ifndef SLOPFAB_IMAGE_VULKAN
    moss::TemporaryBufferScope buffers;
    rt.begin_layers(prefix, blocks, "ImageSR", false, 0, false, stream);
#endif
    auto x = rt.project(gpu::from_host(patches, side * side / 4, 64), "visual_embeddings.in_layer");
    for (int i = 0; i < blocks; ++i) {
      poll();
#ifndef SLOPFAB_IMAGE_VULKAN
      rt.acquire_layer(i, i + 1);
#endif
      const auto p = prefix + std::to_string(i) + ".";
      const auto attn = p + "self_attention.";
      const int offset = i * 7 * width;
      {
        const auto qkv = rt.project(adaln(x, tables, offset), attn + "to_qkv");
        auto normalized = [&](int start, const char* name) {
          auto t = rt.norm(gpu::slice(qkv, start, width), attn + name, 128, false, nullptr, 0,
                           nullptr, std::numeric_limits<float>::epsilon());
          rotate(t, cosine, sine);
          return t;
        };
        auto q = normalized(0, "query_norm.weight");
        auto k = normalized(width, "key_norm.weight");
        auto v = gpu::slice(qkv, 2 * width, width);
        auto y = rt.project(rt.attend(q, k, v, heads, heads), attn + "out_layer");
        update(x, y, tables, offset + 2 * width, offset + 6 * width);
      }
      auto hidden = rt.project(adaln(x, tables, offset + 3 * width), p + "feed_forward.in_layer");
      auto y = rt.project(ops::gelu(hidden, false), p + "feed_forward.out_layer");
      update(x, y, tables, offset + 5 * width);
#ifdef SLOPFAB_IMAGE_VULKAN
      rt.release_prefix(p);
#else
      rt.finish_layer();
#endif
    }
    return gpu::to_host(rt.project(adaln(x, tables, blocks * 7 * width), "out_layer.out_layer"));
  }

  void end_transformer() override {
    transformer.reset();
    tables = Tables{};
    cosine = Tables{};
    sine = Tables{};
  }

  Values decode(const Values& latent) override {
    return gpu::decode_flux1(vae, latent, side, side);
  }
};
} // namespace

#ifdef SLOPFAB_IMAGE_VULKAN
std::unique_ptr<Backend> make_vulkan(const std::string& model, const std::string& vae, int side, int device) {
#else
std::unique_ptr<Backend> make_cuda(const std::string& model, const std::string& vae, int side, int device) {
#endif
  return std::make_unique<Pipeline>(model, vae, side, device);
}
} // namespace slopfab::imagesr
