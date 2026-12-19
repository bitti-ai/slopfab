#include "ace.cuh"
#include "slopfab/tensor_convert.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace slopfab::music::ace {
// Only the three recurrent layers between successive attention layers have
// fixed shapes and addresses. Each visit uses its own convolution and delta
// state, including the two traversals of the shared eight-layer core.
struct DecodeGraphs {
  Tensor hidden{1, 2048};
  size_t workspace = 0;
  cudaGraphExec_t groups[8]{};

  ~DecodeGraphs() {
    for (auto graph : groups)
      if (graph)
        cudaGraphExecDestroy(graph);
  }
};

namespace {
__device__ float f(BFloat v) {
  return __bfloat162float(v);
}

__global__ void conv(const BFloat* in, const BFloat* w, BFloat* out, int rows) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= rows * 6144)
    return;
  float x = 0;
  for (int j = 0; j < 4; ++j)
    x += f(in[i + j * 6144]) * f(w[(i % 6144) * 4 + j]);
  out[i] = __float2bfloat16(x / (1 + expf(-x)));
}

// Single-token decoding only needs one column of each of the four rows per
// thread. Update the three cached rows in place instead of assembling a
// four-row tensor and copying the tail back on every recurrent layer.
__global__ void conv_step(const BFloat* in, const BFloat* w, BFloat* history, BFloat* out) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  float x = 0;
  for (int j = 0; j < 3; ++j) {
    const BFloat v = history[c + j * 6144];
    x += f(v) * f(w[c * 4 + j]);
    if (j)
      history[c + (j - 1) * 6144] = v;
  }
  history[c + 2 * 6144] = in[c];
  x += f(in[c]) * f(w[c * 4 + 3]);
  out[c] = __float2bfloat16(x / (1 + expf(-x)));
}

__device__ float warp_sum(float x) {
  for (int n = 16; n; n /= 2)
    x += __shfl_xor_sync(0xffffffff, x, n);
  return x;
}

// One warp owns a column of a head's 128x128 fast weight matrix.
// Keep the scan in FP32, persisting the final state only for LM decoding.
__global__ void delta(const BFloat* qkv, const BFloat* a, const BFloat* b, const BFloat* bias,
                      const BFloat* log_a, BFloat* out, int rows, float* cache, bool resume) {
  const int lane = threadIdx.x % 32, c = blockIdx.x * 4 + threadIdx.x / 32, head = c / 128;
  float state[4];
  for (int j = 0; j < 4; ++j)
    state[j] = resume ? cache[c * 128 + lane + 32 * j] : 0;
  float rate = expf(f(log_a[head]));
  for (int r = 0; r < rows; ++r) {
    const auto* row = qkv + r * 6144;
    float q[4], k[4], q2 = 0, k2 = 0;
    for (int j = 0; j < 4; ++j) {
      int i = head * 128 + lane + 32 * j;
      q[j] = f(row[i]);
      k[j] = f(row[2048 + i]);
      q2 += q[j] * q[j];
      k2 += k[j] * k[j];
    }
    const float iq = rsqrtf(warp_sum(q2) + 1e-6f) * rsqrtf(128.f);
    const float ik = rsqrtf(warp_sum(k2) + 1e-6f);
    float dt = f(a[r * 16 + head]) + f(bias[head]);
    float decay = expf(-rate * (dt > 20 ? dt : log1pf(expf(dt))));
    float beta = f(__float2bfloat16(1.f / (1.f + expf(-f(b[r * 16 + head])))));
    float prediction = 0;
    for (int j = 0; j < 4; ++j) {
      state[j] *= decay;
      k[j] *= ik;
      prediction += state[j] * k[j];
    }
    float change = (f(row[4096 + c]) - warp_sum(prediction)) * beta;
    float y = 0;
    for (int j = 0; j < 4; ++j) {
      state[j] += k[j] * change;
      y += state[j] * q[j];
    }
    y = warp_sum(y);
    if (!lane)
      out[r * 2048 + c] = __float2bfloat16(y * iq);
  }
  if (cache)
    for (int j = 0; j < 4; ++j)
      cache[c * 128 + lane + 32 * j] = state[j];
}

__global__ void flip_rows(const BFloat* x, BFloat* y, int rows, int cols) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < rows * cols)
    y[i] = x[(rows - 1 - i / cols) * cols + i % cols];
}

void reverse(Tensor& x) {
  Tensor y(x.rows, x.cols);
  flip_rows<<<(x.rows * x.cols + 255) / 256, 256>>>(x.ptr(), y.ptr(), x.rows, x.cols);
  x = std::move(y);
}

__global__ void add_refiner(BFloat* x, const BFloat* delta, float scale, int count) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < count)
    x[i] = __float2bfloat16(f(x[i]) + f(__float2bfloat16(scale * f(delta[i]))));
}

// Remove the component parallel to the learned write vector before adding it.
__global__ void inject(BFloat* hidden, BFloat* write, const BFloat* initial, const BFloat* scale,
                       const BFloat* decay) {
  int r = blockIdx.x * 2048, t = threadIdx.x;
  float dot = 0, norm = 0;
  __shared__ float dots[256], norms[256];
  for (int j = t; j < 2048; j += 256) {
    int i = r + j;
    if (initial)
      write[i] = __float2bfloat16(f(write[i]) * f(scale[j]));
    hidden[i] = __float2bfloat16(f(initial ? initial[i] : hidden[i]) * f(decay[j]));
    dot += f(hidden[i]) * f(write[i]);
    norm += f(write[i]) * f(write[i]);
  }
  dots[t] = dot;
  norms[t] = norm;
  __syncthreads();
  for (int n = 128; n; n /= 2) {
    if (t < n) {
      dots[t] += dots[t + n];
      norms[t] += norms[t + n];
    }
    __syncthreads();
  }
  float factor = dots[0] / (norms[0] + 1e-6f);
  for (int j = t; j < 2048; j += 256) {
    int i = r + j;
    float w = f(write[i]);
    hidden[i] = __float2bfloat16(f(__float2bfloat16(f(hidden[i]) - factor * w)) + w);
  }
}

const BFloat* weight(Runtime& rt, const std::string& name, int count) {
  if (rt.checkpoint.at(name).numel() != count)
    throw std::invalid_argument("ACE Music weight size mismatch: " + name);
  return rt.weight(name);
}

Tensor rows(const Tensor& x, int first, int count) {
  Tensor result(count, x.cols);
  gpu_copy_rows(x, result, first, 0, count);
  return result;
}

Tensor linear_attention(Runtime& rt, const Tensor& x, const std::string& p, Cache* cache,
                        Tensor* query) {
  moss::ProjectionInput projections{x};
  auto mixed = rt.project(projections, p + "in_proj_qkv");
  auto a = rt.project(projections, p + "in_proj_a"), b = rt.project(projections, p + "in_proj_b");
  if (mixed.cols != 6144 || a.cols != 16 || b.cols != 16)
    throw std::invalid_argument("ACE Music linear attention dimensions");
  bool resume = cache && cache->history.rows;
  Tensor qkv(x.rows, 6144), out(x.rows, 2048);
  const auto* kernel = weight(rt, p + "conv1d.weight", 6144 * 4);
  if (resume && x.rows == 1) {
    conv_step<<<24, 256, 0, rt.capture_stream()>>>(mixed.ptr(), kernel, cache->history.ptr(),
                                                   qkv.ptr());
  } else {
    Tensor input(x.rows + 3, 6144);
    if (resume)
      gpu_copy_rows(cache->history, input, 0, 0, 3);
    else
      SLOPFAB_CUDA_CHECK(cudaMemset(input.ptr(), 0, 3 * 6144 * sizeof(BFloat)));
    gpu_copy_rows(mixed, input, 0, 3, x.rows);
    if (cache) {
      if (!resume) {
        cache->history = Tensor(3, 6144);
        cache->state = moss::TemporaryBuffer<float>(2048 * 128);
      }
      gpu_copy_rows(input, cache->history, x.rows, 0, 3);
    }
    conv<<<x.rows * 24, 256>>>(input.ptr(), kernel, qkv.ptr(), x.rows);
  }
  delta<<<512, 128, 0, rt.capture_stream()>>>(
      qkv.ptr(), a.ptr(), b.ptr(), weight(rt, p + "dt_bias", 16), weight(rt, p + "A_log", 16),
      out.ptr(), x.rows, cache ? cache->state.get() : nullptr, resume);
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
  if (query)
    *query = moss::slice(qkv, 0, 2048);
  auto z = rt.project(projections, p + "in_proj_z");
  return rt.project(rt.norm(out, p + "norm.weight", 128, false, nullptr, 0, &z), p + "out_proj");
}

Tensor attention(Runtime& rt, const Tensor& x, const std::string& p, const Tensor& rotary,
                 LanguageModel* model, Cache* cache, bool causal, Tensor* query) {
  moss::ProjectionInput projections{x};
  auto both = rt.project(projections, p + "q_proj");
  auto q = rt.norm(moss::slice(both, 0, 2048, 8), p + "q_norm.weight", 256, true);
  auto gate = moss::slice(both, 256, 2048, 8);
  auto k = rt.norm(rt.project(projections, p + "k_proj"), p + "k_norm.weight", 256, true);
  auto v = rt.project(projections, p + "v_proj");
  if (k.cols != 512 || v.cols != 512)
    throw std::invalid_argument("ACE Music self attention dimensions");
  moss::rotary(q, 8, rotary, 64);
  moss::rotary(k, 2, rotary, 64);
  if (cache) {
    auto append = [&](Tensor& dest, const Tensor& src) {
      if (!model->offset)
        dest = Tensor(model->capacity, 512);
      gpu_copy_rows(src, dest, 0, model->offset, x.rows);
      dest.rows = model->offset + x.rows;
    };
    append(cache->keys, k);
    append(cache->values, v);
  }
  auto out =
      rt.attend(q, cache ? cache->keys : k, cache ? cache->values : v, 8, 2, causal && x.rows > 1);
  if (query)
    *query = std::move(q);
  return rt.project(moss::activate(out, &gate, false, true), p + "o_proj");
}

void refine(Runtime& rt, Tensor& update, const Tensor& query, const std::string& p, int first,
            int heads) {
  auto bank = [&](const std::string& key) {
    return moss::from_host(to_f32(rt.checkpoint.at(p + key)), 16, 2048);
  };
  auto q = rows(query, first, query.rows - first);
  auto extra = rt.attend(q, bank("refiner_key"), bank("refiner_value"), heads, heads);
  float scale = to_f32(rt.checkpoint.at(p + "refiner_scale")).at(0);
  add_refiner<<<q.rows * 8, 256>>>(update.ptr() + first * 2048, extra.ptr(), scale, q.rows * 2048);
}

void feed_forward(Runtime& rt, Tensor& x, const Tensor& update, const std::string& p) {
  const auto stream = rt.capture_stream();
  moss::residual(x, update, nullptr, 0, stream);
  auto h = rt.norm(x, p + "post_attention_layernorm.weight", 0, true);
  moss::ProjectionInput mlp{h};
  auto gate = rt.project(mlp, p + "mlp.gate_proj");
  auto up = rt.project(mlp, p + "mlp.up_proj");
  auto activated = moss::activate(up, &gate, false, false, stream);
  moss::residual(x, rt.project(activated, p + "mlp.down_proj"), nullptr, 0, stream);
}

int layer_index(int visit) {
  return visit >= 16 ? visit - 8 : visit;
}

Tensor transform(Runtime& rt, Tensor input, const std::string& prefix, Progress& progress,
                 int audio_start, LanguageModel* model) {
  auto* graphs = model ? model->graphs.get() : nullptr;
  Tensor& x = graphs ? graphs->hidden : input;
  int offset = model ? model->offset : 0;
  auto rotary = rope(x.rows, offset, 64, 10000000.f);
  Tensor write;
  // Only the prompt and lyric towers run once. Keep the recurrent LM
  // and repeated flow passes eligible for resident, prepared projections.
  const bool single_pass = !model && !audio_start;
  rt.begin_layers(prefix + "layers.", 24, "ACE Music", false, 0, false, single_pass);
  for (int visit = 0; visit < (model ? 32 : 24); ++visit) {
    progress.poll();
    if (model && (visit == 8 || visit == 16)) {
      if (visit == 8)
        write = rt.project(x, lm + "projection");
      if (write.cols != 2048 || x.cols != 2048)
        throw std::invalid_argument("ACE Music loop projection dimensions");
      const auto* initial =
          visit == 8 ? weight(rt, lm + "initial_state.weight", context * 2048) + offset * 2048
                     : nullptr;
      inject<<<x.rows, 256>>>(x.ptr(), write.ptr(), initial, weight(rt, lm + "scale", 2048),
                              weight(rt, lm + "decay", 2048));
    }
    if (graphs && visit % 4 == 0 && graphs->workspace == rt.scratch.capacity()) {
      SLOPFAB_CUDA_CHECK(cudaGraphLaunch(graphs->groups[visit / 4], nullptr));
      visit += 2;
      continue;
    }
    int layer = model ? layer_index(visit) : visit;
    auto p = prefix + "layers." + std::to_string(layer) + ".";
    // The LM visits 0..15, then 8..23. In particular a streamed stack
    // must fetch layer 8 after the first visit to 15, and 16 after the second.
    rt.acquire_layer(layer, model ? layer_index(visit + 1) : layer + 1);
    Cache* cache = model ? &model->visits[visit] : nullptr;
    auto h = rt.norm(x, p + "input_layernorm.weight", 0, true);
    bool flip = audio_start && layer % 4 == 1;
    bool full = layer % 4 == 3;
    Tensor query;
    Tensor* capture = audio_start && layer >= 18 ? &query : nullptr;
    if (flip)
      reverse(h);
    auto update =
        full ? attention(rt, h, p + "self_attn.", rotary, model, cache, !audio_start, capture)
             : linear_attention(rt, h, p + "linear_attn.", cache, capture);
    if (flip) {
      reverse(update);
      if (capture)
        reverse(query);
    }
    if (capture) {
      if (update.cols != 2048)
        throw std::invalid_argument("ACE Music refiner dimensions");
      refine(rt, update, query, p, audio_start, full ? 8 : 16);
    }
    feed_forward(rt, x, update, p);
    rt.finish_layer();
  }
  if (model && x.rows > 1)
    x = rows(x, x.rows - 1, 1);
  if (audio_start)
    x = rows(x, audio_start, x.rows - audio_start);
  return rt.norm(x, prefix + (audio_start ? "final_norm.weight" : "norm.weight"), 0, true);
}
} // namespace

Tensor tower(Runtime& rt, Tensor x, const std::string& prefix, Progress& progress,
             int audio_start) {
  return transform(rt, std::move(x), prefix, progress, audio_start, nullptr);
}

void LanguageModel::prepare_decode() {
  if (!offset || !rt.can_capture_layers() || std::getenv("SLOPFAB_ACE_NO_GRAPHS") ||
      rt.checkpoint.at(lm + "embed_tokens.weight").dtype != DType::kBF16)
    return;
  // The prefill has already materialized every projection and cache. Keep
  // the graph's temporary addresses private, separate from growing KV scratch.
  moss::TemporaryBufferScope buffers;
  buffers.activations()->retain_addresses();
  auto result = std::make_shared<DecodeGraphs>();
  result->workspace = rt.scratch.capacity();
  cuda::Stream stream;
  rt.set_capture_stream(stream.get());
  try {
    for (int first = 0; first < 32; first += 4) {
      progress.poll();
      cudaGraph_t graph = nullptr;
      SLOPFAB_CUDA_CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeRelaxed));
      try {
        for (int visit = first; visit < first + 3; ++visit) {
          const int layer = layer_index(visit);
          const auto p = lm + "layers." + std::to_string(layer) + ".";
          rt.acquire_layer(layer);
          auto h = rt.norm(result->hidden, p + "input_layernorm.weight", 0, true);
          auto update = linear_attention(rt, h, p + "linear_attn.", &visits[visit], nullptr);
          feed_forward(rt, result->hidden, update, p);
          rt.finish_layer();
        }
      } catch (...) {
        cudaStreamEndCapture(stream.get(), &graph);
        if (graph)
          cudaGraphDestroy(graph);
        throw;
      }
      SLOPFAB_CUDA_CHECK(cudaStreamEndCapture(stream.get(), &graph));
      auto status = cudaGraphInstantiate(&result->groups[first / 4], graph, 0);
      cudaGraphDestroy(graph);
      SLOPFAB_CUDA_CHECK(status);
    }
  } catch (const std::runtime_error& e) {
    // Capture records operations without executing them. A driver or BLAS
    // without capture support can still run the original per-layer path.
    (void)cudaGetLastError();
    rt.set_capture_stream(nullptr);
    if (std::getenv("SLOPFAB_PROFILE"))
      std::fprintf(stderr, "ACE Music CUDA graph capture unavailable: %s\n", e.what());
    return;
  } catch (...) {
    rt.set_capture_stream(nullptr);
    throw;
  }
  rt.set_capture_stream(nullptr);
  if (result->workspace == rt.scratch.capacity()) {
    if (std::getenv("SLOPFAB_PROFILE"))
      std::fprintf(stderr, "ACE Music captured 8 recurrent CUDA graphs\n");
    graphs = std::move(result);
  }
}

std::vector<float> LanguageModel::logits(const std::vector<int32_t>& ids, bool music) {
  if (ids.empty() || (offset && ids.size() != 1) || ids.size() + offset > size_t(capacity) ||
      capacity > context)
    throw std::invalid_argument("ACE Music exceeds 24576-token context");
  auto name = lm + "embed_tokens.weight";
  Tensor input;
  if (graphs) {
    // The tied head already owns the BF16 rows on device. Keep the graph's
    // input address stable without a host lookup or another host upload.
    if (ids.front() < 0 || ids.front() >= rt.checkpoint.at(name).shape.at(0))
      throw std::invalid_argument("music token outside vocabulary");
    SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(graphs->hidden.ptr(),
                                       rt.weight(name) + size_t(ids.front()) * 2048,
                                       2048 * sizeof(BFloat), cudaMemcpyDeviceToDevice));
  } else
    input = embedding(rt, name, ids);
  auto x = transform(rt, std::move(input), lm, progress, 0, this);
  offset += int(ids.size());
  // The head is tied. During music sampling evaluate only EOS and codec rows.
  int first = music ? eos : 0, count = music_start + codec_size - first;
  Tensor result(1, count);
  const float one = 1, zero = 0;
  SLOPFAB_CUBLAS_CHECK(cuda::cublas_gemm_ex(
      rt.blas, CUBLAS_OP_T, CUBLAS_OP_N, count, 1, 2048, &one, rt.weight(name) + first * 2048,
      CUDA_R_16BF, 2048, x.ptr(), CUDA_R_16BF, 2048, &zero, result.ptr(), CUDA_R_16BF, count,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  return moss::to_host(result);
}
} // namespace slopfab::music::ace
