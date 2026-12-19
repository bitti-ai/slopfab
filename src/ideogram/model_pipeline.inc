#include "runtime.cuh"
#include "slopfab/text/tokenizer.h"
#include "slopfab/tensor_convert.h"
#ifndef SLOPFAB_IMAGE_VULKAN
#include "slopfab/cuda/gemm.cuh"
#include "slopfab/cuda/profile.h"
#endif
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slopfab::SLOPFAB_IDEOGRAM_NS {
namespace ops = SLOPFAB_MOSS_NS;
namespace image_ops = SLOPFAB_FIBO_NS;

namespace {
float round_bf(float value) {
  return bf16_to_f32(f32_to_bf16(value));
}
#ifndef SLOPFAB_IMAGE_VULKAN
__global__ void capture_text_kernel(moss::BFloat* dst, const moss::BFloat* src, int n, int tap,
                                    int taps) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i * taps + tap] = src[i];
}

__global__ void residual_rows_kernel(moss::BFloat* x, const moss::BFloat* update, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(update[i]));
}

__global__ void indicator_kernel(moss::BFloat* x, const moss::BFloat* image,
                                 const moss::BFloat* ref, int n, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    // Two rounded additions, exactly as with the previous expanded tensors.
    const auto a = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(image[i % width]));
    x[i] = __float2bfloat16(__bfloat162float(a) + __bfloat162float(ref[i % width]));
  }
}

__global__ void scale_kernel(moss::BFloat* x, const moss::BFloat* modulation, int n, int width,
                             int field, bool gate) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = __bfloat162float(modulation[field * width + i % width]);
    const float scale = __bfloat162float(__float2bfloat16(gate ? tanhf(v) : 1 + v));
    x[i] = __float2bfloat16(__bfloat162float(x[i]) * scale);
  }
}
#endif
void modulate(Tensor& x, const Tensor& m, int field, bool gate) {
#ifdef SLOPFAB_IMAGE_VULKAN
  // The shared Fibo operation accepts two time rows; both are identical here.
  image_ops::modulate(x, image_ops::join(m, m), 0, 0, field, gate);
#else
  scale_kernel<<<(x.rows * x.cols + 255) / 256, 256>>>(x.ptr(), m.ptr(), x.rows * x.cols, x.cols,
                                                       field, gate);
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
#endif
}

Tensor norm(Runtime& rt, const Tensor& x, const std::string& p, int width = 0, float eps = 1e-5f) {
  return rt.norm(x, p + ".weight", width, false, nullptr, 0, nullptr, eps);
}

Tensor dit_norm(Runtime& rt, const Tensor& x, const std::string& p, int width = 0,
                float eps = 1e-5f) {
  // Upstream Ideogram uses F.rms_norm: multiply the learned weight before
  // rounding. Qwen's RMSNorm above rounds its normalized activation first.
  if (!width || width == x.cols)
    return image_ops::layer_norm(rt, x, p, true, eps);
#ifdef SLOPFAB_IMAGE_VULKAN
  auto heads = image_ops::reshape(x, x.rows * x.cols / width, width);
  return image_ops::reshape(image_ops::layer_norm(rt, heads, p, true, eps), x.rows, x.cols);
#else
  return image_ops::layer_norm(rt, x, p, true, eps, width);
#endif
}

Tensor rotary_table(const std::vector<float>& cosine, const std::vector<float>& sine, int rows) {
  const int half = int(cosine.size()) / rows;
  std::vector<float> table(cosine.size() * 2);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < half; ++j) {
      table[size_t(r) * half * 2 + j] = sine[size_t(r) * half + j];
      table[size_t(r) * half * 2 + half + j] = cosine[size_t(r) * half + j];
    }
  return from_host(table, rows, half * 2);
}

void add_indicator(Runtime& rt, Tensor& x, bool output, bool reference) {
#ifndef SLOPFAB_IMAGE_VULKAN
  const auto* image = rt.weight("embed_image_indicator.weight") + int(output) * x.cols;
  const auto* ref = rt.weight("reference_latent_indicator.weight") + int(reference) * x.cols;
  indicator_kernel<<<(x.rows * x.cols + 255) / 256, 256>>>(x.ptr(), image, ref, x.rows * x.cols,
                                                           x.cols);
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
#else
  const auto image = to_f32(rt.checkpoint.at("embed_image_indicator.weight"));
  const auto ref = to_f32(rt.checkpoint.at("reference_latent_indicator.weight"));
  std::vector<float> a(size_t(x.rows) * x.cols), b(a.size());
  for (int r = 0; r < x.rows; ++r)
    for (int c = 0; c < x.cols; ++c) {
      a[size_t(r) * x.cols + c] = image[int(output) * x.cols + c];
      b[size_t(r) * x.cols + c] = ref[int(reference) * x.cols + c];
    }
  // Preserve the two BF16 additions of the inherited embedding convention.
  ops::residual(x, from_host(a, x.rows, x.cols));
  ops::residual(x, from_host(b, x.rows, x.cols));
#endif
}
}

void configure_precision(Runtime& rt) {
#ifndef SLOPFAB_IMAGE_VULKAN
  // BF16 inputs/outputs still use tensor cores, but split-K partial sums must
  // stay FP32. Default cuBLAS may round partial reductions back to BF16.
  SLOPFAB_CUBLAS_CHECK(
      cuda::cublas_set_math_mode(rt.blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
#else
  (void)rt;
#endif
}

Tensor text_rotary(int tokens) {
  std::vector<float> c, s;
  for (int r = 0; r < tokens; ++r)
    for (int j = 0; j < 64; ++j) {
      const float angle = float(r) * float(std::pow(5000000., -double(j) / 64));
      c.push_back(round_bf(std::cos(angle)));
      s.push_back(round_bf(std::sin(angle)));
    }
  return rotary_table(c, s, tokens);
}

Tensor text_block(Runtime& rt, Tensor x, const Tensor& rope, const std::string& prefix, int layer,
                  const TextTrace& trace) {
  const auto p = prefix + "layers." + std::to_string(layer) + ".";
  const auto capture = [&](const char* name, const Tensor& value) {
    if (trace)
      trace(layer, name, value);
  };
  capture("input", x);
  auto y = norm(rt, x, p + "input_layernorm", 0, 1e-6f);
  capture("input_norm", y);
  auto q = rt.project(y, p + "self_attn.q_proj");
  auto k = rt.project(y, p + "self_attn.k_proj");
  auto v = rt.project(y, p + "self_attn.v_proj");
  capture("q_proj", q);
  capture("k_proj", k);
  capture("v_proj", v);
  q = norm(rt, q, p + "self_attn.q_norm", 128, 1e-6f);
  k = norm(rt, k, p + "self_attn.k_norm", 128, 1e-6f);
  capture("q_norm", q);
  capture("k_norm", k);
  ops::rotary(q, 32, rope, 128);
  ops::rotary(k, 8, rope, 128);
  capture("q_rope", q);
  capture("k_rope", k);
  auto attention = rt.attend(q, k, v, 32, 8, true);
  capture("attention", attention);
  auto update = rt.project(attention, p + "self_attn.o_proj");
  capture("o_proj", update);
  ops::residual(x, update);
  capture("attention_residual", x);
  y = norm(rt, x, p + "post_attention_layernorm", 0, 1e-6f);
  capture("post_norm", y);
  auto gate = rt.project(y, p + "mlp.gate_proj"), up = rt.project(y, p + "mlp.up_proj");
  capture("gate", gate);
  capture("up", up);
  auto activated = ops::activate(up, &gate);
  capture("activated", activated);
  update = rt.project(activated, p + "mlp.down_proj");
  capture("down", update);
  ops::residual(x, update);
  capture("output", x);
  return x;
}

#ifndef SLOPFAB_IMAGE_VULKAN
void capture_text(Tensor& result, const Tensor& hidden, int tap) {
  constexpr int taps = int(ideogram::text_layers.size());
  if (tap < 0 || tap >= taps || hidden.rows != result.rows || hidden.cols * taps != result.cols)
    throw std::invalid_argument("Ideogram text capture dimensions");
  const int n = hidden.rows * hidden.cols;
  capture_text_kernel<<<(n + 255) / 256, 256>>>(result.ptr(), hidden.ptr(), n, tap, taps);
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
}
#endif

Tensor encode_prompt(const std::string& path, const std::string& tokenizer_path,
                     const std::string& prompt, bool has_references,
                     const std::function<void()>& check_cancel, const TextTrace& trace) {
  Runtime rt(path);
  rt.enable_direct_storage();
  configure_precision(rt);
  const auto prefix = ideogram::text_prefix(rt.checkpoint);
#ifndef SLOPFAB_IMAGE_VULKAN
  rt.begin_prompt_layers(prefix + "layers.", 36);
#endif
  text::Tokenizer tokenizer;
  if (tokenizer_path.empty())
    tokenizer.load_embedded();
  else
    tokenizer.load(tokenizer_path);
  if (tokenizer.token_to_id("<|im_start|>") != 151644)
    throw std::invalid_argument("Ideogram requires the Qwen3-VL tokenizer");
  const auto ids = tokenizer.encode(ideogram::format_prompt(prompt, has_references));
  if (prompt.empty() || ids.size() > ideogram::max_text_tokens)
    throw std::invalid_argument("Ideogram requires a nonempty prompt, at most 4096 chat tokens");
  const auto& embedding = rt.checkpoint.at(prefix + "embed_tokens.weight");
  std::vector<float> values(ids.size() * 4096);
  for (size_t r = 0; r < ids.size(); ++r) {
    if (ids[r] < 0 || ids[r] >= 151936)
      throw std::invalid_argument("Ideogram token outside vocabulary");
    auto row = embedding;
    row.shape = {4096};
    row.nbytes = 4096 * dtype_size(row.dtype);
    row.data = static_cast<const uint8_t*>(embedding.data) + size_t(ids[r]) * row.nbytes;
    const auto data = to_f32(row);
    std::copy(data.begin(), data.end(), values.begin() + r * 4096);
  }
  auto x = from_host(values, int(ids.size()), 4096);
  auto text_rope = text_rotary(int(ids.size()));
  int tap = 0;
#ifdef SLOPFAB_IMAGE_VULKAN
  std::vector<float> captured(ids.size() * ideogram::text_width);
#else
  // Keep the returned context independent of the encoder's temporary pool.
  Tensor captured(int(ids.size()), ideogram::text_width);
  ops::TemporaryBufferScope buffers;
#endif
  for (int layer = 0; layer < 36; ++layer) {
#ifndef SLOPFAB_IMAGE_VULKAN
    rt.acquire_layer(layer, layer + 1);
#endif
    check_cancel();
    const auto p = prefix + "layers." + std::to_string(layer) + ".";
    x = text_block(rt, std::move(x), text_rope, prefix, layer, trace);
    if (tap < int(ideogram::text_layers.size()) && layer == ideogram::text_layers[tap]) {
      // Upstream stacks [layer,batch,token,channel], then permutes to
      // [batch,token,channel,layer]. Consecutive layer bundles are incorrect.
#ifdef SLOPFAB_IMAGE_VULKAN
      const auto hidden = to_host(x);
      for (size_t i = 0; i < hidden.size(); ++i)
        captured[i * ideogram::text_layers.size() + tap] = hidden[i];
#else
      capture_text(captured, x, tap);
#endif
      ++tap;
    }
    rt.release_prefix(p);
  }
#ifdef SLOPFAB_IMAGE_VULKAN
  return from_host(captured, int(ids.size()), ideogram::text_width);
#else
  return captured;
#endif
}

Conditioning prepare_conditioning(Runtime& rt, const Tensor& context, int h, int w,
                                  const std::vector<ImageLatent>& refs) {
  configure_precision(rt);
  if (h < 1 || w < 1 || context.cols != ideogram::text_width || context.rows < 1 ||
      context.rows > ideogram::max_text_tokens)
    throw std::invalid_argument("Ideogram conditioning dimensions");
  int ref_rows = 0;
  for (const auto& ref : refs) {
    if (ref.height < 1 || ref.width < 1 ||
        ref.values.size() != size_t(ref.height) * ref.width * 512)
      throw std::invalid_argument("Ideogram reference dimensions");
    ref_rows += ref.height * ref.width;
  }
  if (ref_rows > ideogram::max_reference_tokens)
    throw std::invalid_argument("Ideogram reference budget exceeded");
  auto x = rt.project(dit_norm(rt, context, "llm_cond_norm", 0, 1e-6f), "llm_cond_proj");
  add_indicator(rt, x, false, false);
  std::vector<float> cosine, sine;
  ideogram::append_rope(cosine, sine, context.rows, 0, 0);
  int reference_start = context.rows;
  for (size_t i = 0; i < refs.size(); ++i) {
    const auto& ref = refs[i];
    auto projected =
        rt.project(from_host(ref.values, ref.height * ref.width, 512), "ref_latent_proj");
    add_indicator(rt, projected, false, true);
    x = image_ops::join(x, projected);
    ideogram::append_rope(cosine, sine, 0, ref.height, ref.width, reference_start);
    reference_start += std::max(ref.height, ref.width) + 1;
  }
  ideogram::append_rope(cosine, sine, 0, h, w);
  for (auto& v : cosine)
    v = round_bf(v);
  for (auto& v : sine)
    v = round_bf(v);
  auto rope = rotary_table(cosine, sine, x.rows + h * w);
  return {std::move(x), std::move(rope), h, w};
}

Tensor predict(Runtime& rt, const Tensor& latent, const Conditioning& conditioning, float time,
               bool streaming, const std::function<void()>& check_cancel) {
  const auto profile_tick = [](const char* label) {
#ifndef SLOPFAB_IMAGE_VULKAN
    cuda::StepProfiler::instance().tick(label, nullptr);
#else
    (void)label;
#endif
  };
  if (latent.rows != conditioning.height * conditioning.width || latent.cols != 128)
    throw std::invalid_argument("Ideogram prediction dimensions");
  std::vector<float> embedding(4608);
  time = round_bf(time);
  const float exponent_step = float(-std::log(10000.) / 2303);
  for (int j = 0; j < 2304; ++j) {
    const float angle = time * 10000.f * std::exp(float(j) * exponent_step);
    embedding[j] = std::sin(angle);
    embedding[j + 2304] = std::cos(angle);
  }
  auto t =
      rt.project(ops::activate(rt.project(from_host(embedding, 1, 4608), "t_embedding.mlp_in")),
                 "t_embedding.mlp_out");
  auto adaln = ops::activate(rt.project(t, "adaln_proj"));
  auto img = rt.project(latent, "input_proj");
  add_indicator(rt, img, true, false);
  auto x = image_ops::join(conditioning.prefix, img);
  img = Tensor();
  profile_tick("embedding");
#ifdef __CUDACC__
  rt.begin_layers("layers.", 34, "Ideogram");
#endif
  for (int i = 0; i < 34; ++i) {
    check_cancel();
    const auto p = "layers." + std::to_string(i) + ".";
#ifdef __CUDACC__
    rt.acquire_layer(i, i + 1);
#endif
    auto m = rt.project(adaln, p + "adaln_modulation");
    auto y = dit_norm(rt, x, p + "attention_norm1");
    modulate(y, m, 0, false);
    Tensor q, k, v;
    const bool fused = rt.checkpoint.find(p + "attention.qkv.weight") != nullptr;
    if (fused) {
      auto qkv = rt.project(y, p + "attention.qkv");
      q = ops::slice(qkv, 0, 4608);
      k = ops::slice(qkv, 4608, 4608);
      v = ops::slice(qkv, 9216, 4608);
    } else {
      q = rt.project(y, p + "attention.to_q");
      k = rt.project(y, p + "attention.to_k");
      v = rt.project(y, p + "attention.to_v");
    }
    q = dit_norm(rt, q, p + "attention.norm_q", 256);
    k = dit_norm(rt, k, p + "attention.norm_k", 256);
    ops::rotary(q, 18, conditioning.rope, 256);
    ops::rotary(k, 18, conditioning.rope, 256);
    profile_tick("attention projections");
    auto attended = rt.attend(q, k, v, 18, 18);
    profile_tick("attention core");
    y = dit_norm(
        rt,
        rt.project(attended, p + (fused ? "attention.o" : "attention.to_out.0")),
        p + "attention_norm2");
    attended = Tensor();
    q = Tensor();
    k = Tensor();
    v = Tensor();
    modulate(y, m, 1, true);
    ops::residual(x, y);
    profile_tick("attention output");
    y = dit_norm(rt, x, p + "ffn_norm1");
    modulate(y, m, 2, false);
#ifdef SLOPFAB_IMAGE_VULKAN
    auto gate = rt.project(y, p + "feed_forward.w1"), up = rt.project(y, p + "feed_forward.w3");
    y = dit_norm(rt, rt.project(ops::activate(up, &gate), p + "feed_forward.w2"), p + "ffn_norm2");
    modulate(y, m, 3, true);
    ops::residual(x, y);
#else
    // FFN rows are independent. Bound its 12288-wide intermediates
    // without changing attention or the number of denoising steps.
    for (int first = 0; first < x.rows; first += 4096) {
      const int count = std::min(4096, x.rows - first);
      auto part = image_ops::rows(y, first, count);
      auto gate = rt.project(part, p + "feed_forward.w1");
      auto up = rt.project(part, p + "feed_forward.w3");
      ops::activate_gated_in_place(up, gate);
      gate = Tensor();
      auto update = dit_norm(rt, rt.project(up, p + "feed_forward.w2"), p + "ffn_norm2");
      modulate(update, m, 3, true);
      // Add directly into this row range without copying the full x.
      const int n = count * x.cols;
      residual_rows_kernel<<<(n + 255) / 256, 256>>>(x.ptr() + size_t(first) * x.cols, update.ptr(),
                                                     n);
      SLOPFAB_CUDA_CHECK(cudaGetLastError());
    }
#endif
    profile_tick("feed forward");
#ifndef __CUDACC__
    if (streaming)
      rt.release_prefix(p);
#endif
#ifdef __CUDACC__
    rt.finish_layer();
#endif
  }
  x = image_ops::layer_norm(rt, image_ops::rows(x, conditioning.prefix.rows, latent.rows), "");
  auto m = rt.project(ops::activate(adaln), "final_layer.adaln_modulation");
  // Final modulation has one field; use the shared scale primitive on Vulkan.
#ifdef SLOPFAB_IMAGE_VULKAN
  image_ops::scale(x, m);
#else
  modulate(x, m, 0, false);
#endif
  auto output = rt.project(x, "final_layer.linear");
  profile_tick("final projection");
  return output;
}
}
