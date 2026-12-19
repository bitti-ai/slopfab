// Fish Omni 35B-A3B single-sequence inference for Drama 3's consolidated FP8 export.
#include "drama3.h"
#include "slopfab/cuda/device.h"
#include "slopfab/safetensors.h"
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <unordered_map>

namespace slopfab::drama3 {
namespace {
using cuda::DeviceBuffer;
using Buf = DeviceBuffer<float>;
using Bytes = DeviceBuffer<uint8_t>;

Frame frame(const Row& r) {
  Frame f{};
  f.audio = r.audio();
  std::copy(r.codes.begin(), r.codes.end(), f.codes);
  return f;
}

class Sampler {
  std::mt19937_64 rng;
  const Options& o;

public:
  Sampler(const Options& options) : rng(options.seed), o(options) {
  }

  int draw(const float* gpu, int n, bool retry = false) {
    std::vector<float> logits(n);
    SLOPFAB_CUDA_CHECK(cudaMemcpy(logits.data(), gpu, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (float a : logits)
      if (!std::isfinite(a))
        throw std::runtime_error("non-finite Drama 3 logits");
    int k = std::min(n, retry ? 30 : o.top_k);
    float p = retry ? .95f : o.top_p, temp = retry ? 1.f : o.temperature;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
      return logits[a] > logits[b];
    });
    if (!temp || k == 1)
      return order[0];
    float peak = logits[order[0]];
    double total = 0;
    for (auto& a : logits)
      total += a = std::exp((a - peak) / temp);
    double kept = logits[order[0]];
    int end = 1;
    while (end < k && kept + logits[order[end]] <= p * total)
      kept += logits[order[end++]];
    double target = std::generate_canonical<double, 53>(rng) * kept;
    for (int i = 0; i < end; i++)
      if ((target -= logits[order[i]]) <= 0)
        return order[i];
    return order[0];
  }
};

struct Bank {
  const uint8_t* host = nullptr;
  Bytes gpu;
  const float* scale = nullptr;
};

struct Layer {
  std::string prefix;
  Buf cache;
  Bank up, down;
};

struct Weight {
  Bytes storage;
  DType dtype;
};

class Model {
  const Options& o;
  Sampler sampler;
  SafeTensors file;
  std::unordered_map<std::string, Weight> weights;
  std::array<Layer, 53> layers;
  Buf hidden{2048}, normed{4096}, qkv{9216}, z{4096}, ab{64}, mixed{4096}, ffn{12288};
  Buf scores, logits{4097}, shared{2048}, gate{1}, pairs{8192}, acts{4096}, routed{16384};
  DeviceBuffer<Routes> routes{1};
  Bytes stage{8 * 3 * 1024 * 1024};
  int pos = 0;

  const void* weight(const std::string& name, DType dtype, size_t bytes) const {
    auto it = weights.find(name);
    if (it == weights.end() || it->second.dtype != dtype || it->second.storage.nbytes() != bytes)
      throw std::invalid_argument("invalid Drama 3 weight: " + name);
    return it->second.storage.get();
  }

  const BF* bf(const std::string& name, size_t count) const {
    return static_cast<const BF*>(weight(name, DType::kBF16, count * 2));
  }

  void linear(const std::string& name, const float* x, float* y, int m, int n = 2048,
              bool add = false) {
    auto w = bf(name + ".weight", size_t(m) * n);
    matvec<<<(m + 7) / 8, 256>>>(w, x, y, m, n, add);
  }

  void norm(const std::string& name, const float* x, float* y) {
    rms<<<1, 256>>>(x, bf(name + ".weight", 2048), y, 2048);
  }

  void full(Layer& l, bool tower) {
    auto p = l.prefix + (tower ? "attention." : "self_attn.");
    if (tower)
      linear(p + "wqkv", normed.get(), qkv.get(), 9216);
    else {
      linear(p + "q_proj", normed.get(), qkv.get(), 8192);
      linear(p + "k_proj", normed.get(), qkv.get() + 8192, 512);
      linear(p + "v_proj", normed.get(), qkv.get() + 8704, 512);
    }
    rotate_heads<<<18, 256>>>(qkv.get(), bf(p + "q_norm.weight", 256), bf(p + "k_norm.weight", 256),
                              l.cache.get(), pos, tower);
    attend<<<16, 256>>>(qkv.get(), l.cache.get(), scores.get(), mixed.get(), pos, tower);
    linear(p + (tower ? "wo" : "o_proj"), mixed.get(), hidden.get(), 2048, 4096, true);
  }

  void recurrent(Layer& l) {
    auto p = l.prefix + "linear_attn.";
    linear(p + "in_proj_qkv", normed.get(), qkv.get(), 8192);
    linear(p + "in_proj_z", normed.get(), z.get(), 4096);
    linear(p + "in_proj_a", normed.get(), ab.get(), 32);
    linear(p + "in_proj_b", normed.get(), ab.get() + 32, 32);
    conv_step<<<32, 256>>>(qkv.get(), bf(p + "conv1d.weight", 8192 * 4), l.cache.get());
    delta<<<512, 256>>>(qkv.get(), ab.get(), bf(p + "A_log", 32), bf(p + "dt_bias", 32),
                        l.cache.get() + 3 * 8192, mixed.get());
    gated_norm<<<32, 128>>>(mixed.get(), z.get(), bf(p + "norm.weight", 128));
    linear(p + "out_proj", mixed.get(), hidden.get(), 2048, 4096, true);
  }

  void moe(Layer& l) {
    auto p = l.prefix + "mlp.";
    auto x = normed.get();
    linear(p + "gate", x, logits.get(), 256);
    route<<<1, 256>>>(logits.get(), routes.get());
    const uint8_t* up = l.up.gpu.get();
    const uint8_t* down = l.down.gpu.get();
    bool staged = !up;
    if (staged) {
      Routes selection;
      SLOPFAB_CUDA_CHECK(
          cudaMemcpy(&selection, routes.get(), sizeof(selection), cudaMemcpyDeviceToHost));
      constexpr int unit = 1024 * 1024;
      auto a = stage.get(), b = a + 16 * unit;
      for (int k = 0; k < 8; k++) {
        int id = selection.id[k];
        SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(a + k * 2 * unit, l.up.host + id * 2 * unit, 2 * unit,
                                           cudaMemcpyHostToDevice));
        SLOPFAB_CUDA_CHECK(
            cudaMemcpyAsync(b + k * unit, l.down.host + id * unit, unit, cudaMemcpyHostToDevice));
      }
      up = a;
      down = b;
    }
    experts<1024, 2048>
        <<<dim3(128, 8), 256>>>(up, l.up.scale, routes.get(), x, pairs.get(), staged);
    expert_act<<<16, 256>>>(pairs.get(), acts.get());
    experts<2048, 512>
        <<<dim3(256, 8), 256>>>(down, l.down.scale, routes.get(), acts.get(), routed.get(), staged);
    linear(p + "shared_expert_gate", x, gate.get(), 1);
    linear(p + "shared_expert.gate_up_proj", x, ffn.get(), 1024);
    swiglu<<<2, 256>>>(ffn.get(), 512);
    linear(p + "shared_expert.down_proj", ffn.get(), shared.get(), 2048, 512);
    combine<<<8, 256>>>(hidden.get(), routed.get(), routes.get(), shared.get(), gate.get());
  }

  void backbone(const Row& r) {
    auto word = bf("model.embed_tokens.weight", 252288 * 2048) + size_t(r.token) * 2048;
    embed<<<8, 256>>>(hidden.get(), word, bf("tower.codebook_embeddings.weight", 40960 * 2048),
                      frame(r));
    for (int i = 0; i < 40; i++) {
      auto& l = layers[i];
      norm(l.prefix + "input_layernorm", hidden.get(), normed.get());
      if (i % 4 == 3)
        full(l, false);
      else
        recurrent(l);
      norm(l.prefix + "post_attention_layernorm", hidden.get(), normed.get());
      moe(l);
    }
    norm("model.norm", hidden.get(), hidden.get());
  }

  // At position p, condition the codebook tower on the label at p+1.
  // Reference and text prompt rows fill the exact same caches as sampled rows.
  void tower(const Row& r, Row& next, bool sample) {
    for (int i = 0; i < 13; i++) {
      auto& l = layers[40 + i];
      auto p = l.prefix;
      int code = next.codes[std::max(0, i - 4)];
      auto embedding = bf(p + "embedding.weight", 4096 * 2048) + code * 2048;
      auto books = i ? nullptr : bf("tower.codebook_embeddings.weight", 40960 * 2048);
      tower_input<<<8, 256>>>(normed.get(), embedding, books, frame(r), next.audio());
      norm(p + "enorm", normed.get(), normed.get());
      norm(p + "hnorm", hidden.get(), normed.get() + 2048);
      linear(p + "eh_proj", normed.get(), hidden.get(), 2048, 4096);
      norm(p + "attention_norm", hidden.get(), normed.get());
      full(l, true);
      norm(p + "ffn_norm", hidden.get(), normed.get());
      linear(p + "feed_forward.w13", normed.get(), ffn.get(), 12288);
      swiglu<<<24, 256>>>(ffn.get(), 6144);
      linear(p + "feed_forward.w2", ffn.get(), hidden.get(), 2048, 6144, true);
      norm(p + "final_layernorm", hidden.get(), hidden.get());
      if (sample && i >= 4) {
        linear("tower.heads." + std::to_string(i - 4), hidden.get(), logits.get(), 4096);
        next.codes[i - 3] = sampler.draw(logits.get(), 1024);
      }
    }
  }

public:
  Model(const Options& options, int capacity) : o(options), sampler(o), scores(16 * capacity) {
    o.progress("loading", 0, 40);
    file.open(o.model);
    // Keep offloaded experts demand-paged. Reading the entire 36 GiB
    // checkpoint up front can evict the dense weights before their upload.
    for (const auto& item : file.tensors()) {
      auto& v = item.second;
      if (v.dtype == DType::kF8E4M3)
        continue;
      auto& w = weights[item.first];
      w.dtype = v.dtype;
      w.storage.allocate(v.nbytes);
      SLOPFAB_CUDA_CHECK(cudaMemcpy(w.storage.get(), v.data, v.nbytes, cudaMemcpyHostToDevice));
    }
    for (int i = 0; i < 53; i++) {
      auto& l = layers[i];
      if (i < 40)
        l.prefix = "model.layers." + std::to_string(i) + ".";
      else if (i < 44)
        l.prefix = "tower.shared_layers." + std::to_string(i - 40) + ".";
      else
        l.prefix = "tower.residual_layers." + std::to_string(i - 44) + ".";
      if (i >= 40 || i % 4 == 3)
        l.cache.allocate(size_t(capacity) * 1024);
      else {
        l.cache.allocate(3 * 8192 + 4096 * 128);
        SLOPFAB_CUDA_CHECK(cudaMemset(l.cache.get(), 0, l.cache.nbytes()));
      }
    }
    // Keep headroom for the driver. The codec runs after releasing this model.
    size_t available, total;
    cuda::memory_info(available, total);
    constexpr size_t layer_bytes = size_t(768) << 20;
    const size_t reserve = std::max<size_t>(size_t(1536) << 20, total / 12);
    size_t resident = available > reserve ? (available - reserve) / layer_bytes : 0;
    for (int i = 0; i < 40; i++) {
      o.progress("loading", i + 1, 40);
      auto& l = layers[i];
      auto bank = [&](Bank& b, const std::string& name, int rows, int cols) {
        auto key = l.prefix + "mlp.experts." + name;
        auto& v = file.at(key + "_weight");
        if (v.dtype != DType::kF8E4M3 || v.shape != std::vector<int64_t>{256, rows, cols})
          throw std::invalid_argument("expected Drama 3 FP8 experts: " + key);
        b.host = static_cast<const uint8_t*>(v.data);
        b.scale =
            static_cast<const float*>(weight(key + "_scale", DType::kF32, v.nbytes / 16384 * 4));
        if (size_t(i) < resident) {
          b.gpu.allocate(v.nbytes);
          SLOPFAB_CUDA_CHECK(cudaMemcpy(b.gpu.get(), b.host, v.nbytes, cudaMemcpyHostToDevice));
        }
      };
      bank(l.up, "gate_up", 1024, 2048);
      bank(l.down, "down", 2048, 512);
    }
  }

  Speech run(const std::vector<Row>& prompt) {
    Speech result;
    for (; pos < int(prompt.size()) - 1; pos++) {
      o.progress("prompt", pos, int(prompt.size()));
      backbone(prompt[pos]);
      Row next = prompt[pos + 1];
      tower(prompt[pos], next, false);
    }
    Row r = prompt.back();
    for (int step = 0; step < o.max_frames; step++, pos++) {
      o.progress("speech", step, o.max_frames);
      backbone(r);
      linear("audio_head", hidden.get(), logits.get(), 4097);
      int draw = sampler.draw(logits.get(), 4097);
      auto& frames = result.frames;
      for (int j = int(frames.size()) - 1; draw && j >= std::max(0, int(frames.size()) - 16); --j)
        if (frames[j][0] == draw - 1) {
          draw = sampler.draw(logits.get(), 4097, true);
          break;
        }
      if (!draw)
        break;
      Row next{first_code + draw - 1};
      next.codes[0] = draw - 1;
      tower(r, next, true);
      frames.push_back(next.codes);
      r = next;
    }
    if (result.frames.empty())
      throw std::runtime_error("Drama 3 ended without generating speech");
    result.truncated = int(result.frames.size()) == o.max_frames;
    return result;
  }
};
} // namespace

Speech generate(const Options& o, const std::vector<Row>& rows) {
  return Model(o, int(rows.size()) + o.max_frames).run(rows);
}
} // namespace slopfab::drama3
