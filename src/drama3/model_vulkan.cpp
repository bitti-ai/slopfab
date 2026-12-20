// Autoregressive Drama 3. Dense weights and routed experts stay in their
// on-disk BF16/E4M3 representations all the way to the matrix-vector shader.
#include "sampling.h"
#include "../core/memory_budget.h"
#include "vulkan.h"
#include "vulkan/drama_shaders.h"
#include <list>
#include <unordered_map>

namespace slopfab::drama3 {
namespace {
using namespace gpu;

// Float offsets in the per-token scratch buffer, shared by every layer.
enum Offset {
  Hidden = 0,
  Norm = Hidden + 2048,
  Qkv = Norm + 4096,
  Z = Qkv + 9216,
  AB = Z + 4096,
  Mixed = AB + 64,
  Ffn = Mixed + 4096,
  Logits = Ffn + 12288,
  Shared = Logits + 4097,
  Gate = Shared + 2048,
  Pairs = Gate + 1,
  Acts = Pairs + 8192,
  Routed = Acts + 4096,
  Prob = Routed + 16384,
  Scores = Prob + 8
};

enum Operation { Linear, Expert, Rms, Rotate, Attention, Conv, Delta, Gated, SwiGLU, Combine };

struct Params {
  int op, dst, src, weight = 0, m = 0, n = 0, extra = 0, pos = 0, aux = 0;
};

// Each bank fits a 128 MiB storage binding, even on the large residual tower.
struct Bank {
  size_t bytes = 0;
  Buffer data;
  std::unordered_map<std::string, std::pair<const TensorView*, int>> weights;

  void add(const std::string& name, const TensorView& t) {
    if (t.nbytes % 4 || t.nbytes > 128 * MiB - bytes)
      throw std::invalid_argument("invalid Drama 3 weight size: " + name);
    weights.emplace(name, std::make_pair(&t, int(bytes / 4)));
    bytes += t.nbytes;
  }

  int offset(const std::string& name, size_t count, DType type = DType::kBF16) const {
    auto it = weights.find(name);
    if (it == weights.end() || it->second.first->dtype != type ||
        size_t(it->second.first->numel()) != count)
      throw std::invalid_argument("invalid Drama 3 weight: " + name);
    return it->second.second;
  }

  void upload(Gpu& gpu, const SafeTensors& file, Buffer& dst) const {
    gpu.stage(dst, 0, bytes, [&](uint8_t* out) {
      for (const auto& entry : weights) {
        auto [t, offset] = entry.second;
        file.read_range(out + offset * 4, t->data, t->nbytes);
      }
    });
  }
};

struct Layer {
  Bank main, ffn;
  Buffer state;
  const uint8_t* up = nullptr;
  const uint8_t* down = nullptr;
};

// A page contains both projections of one expert. At least eight entries keep
// the whole current route live. Reuse is ordered on the same compute queue.
class Experts {
  using Order = std::list<int>;

  struct Slot {
    Buffer data;
    Order::iterator where;
  };

  Order order;
  std::unordered_map<int, Slot> pages;
  size_t limit = 8;

public:
  static constexpr size_t page = 3 * MiB;
  size_t hits = 0, reads = 0;

  size_t bytes() const {
    return pages.size() * page;
  }

  void plan(size_t bytes) {
    // A sub-pass LRU would evict everything before the next token.
    if (bytes / page >= 40 * 8)
      limit = std::min<size_t>(bytes / page, 40 * 256);
  }

  Buffer& get(Gpu& gpu, const SafeTensors& file, Layer& l, int layer, int id) {
    int key = layer * 256 + id;
    auto it = pages.find(key);
    if (it != pages.end()) {
      ++hits;
      order.splice(order.begin(), order, it->second.where);
      return it->second.data;
    }
    Buffer data;
    if (pages.size() < limit) {
      data = gpu.allocate(page);
    } else {
      int old = order.back();
      data = std::move(pages.at(old).data);
      order.pop_back();
      pages.erase(old);
    }
    gpu.stage(data, 0, page, [&](uint8_t* p) {
      file.read_range(p, l.up + id * (2 * MiB), 2 * MiB);
      file.read_range(p + 2 * MiB, l.down + id * MiB, MiB);
    });
    ++reads;
    order.push_front(key);
    return pages.emplace(key, Slot{std::move(data), order.begin()}).first->second.data;
  }
};

class Model {
  const Options& o;
  Gpu gpu;
  vk::ComputePipeline pipeline = gpu.pipeline(model_spv, 4, sizeof(Params));
  SafeTensors file;
  std::array<Layer, 53> layers;
  Bank output;
  Buffer work, stream;
  Bank* bank = nullptr;
  Buffer* dense = nullptr;
  Buffer* state = nullptr;
  Experts experts;
  size_t dense_bytes = 0;
  int pos = 0;
  Sampler sampler;

  void use(Bank& b) {
    bank = &b;
    dense = b.data ? &b.data : &stream;
    if (!b.data)
      b.upload(gpu, file, stream);
  }

  void run(Params p, int groups, Buffer* fp8 = nullptr) {
    gpu.run(pipeline, p, {{0, &work}, {1, dense}, {2, state}, {3, fp8 ? fp8 : dense}}, groups);
    if (p.op == Rotate || p.op == Conv || p.op == Delta)
      gpu.batch().barrier(*state, Access::kComputeWrite, Access::kComputeReadWrite);
  }

  void linear(const std::string& key, int input, int out, int m, int n = 2048, bool add = false) {
    int w = bank->offset(key + ".weight", size_t(m) * n);
    run({Linear, out, input, w, m, n, int(add)}, (m + 7) / 8);
  }

  void norm(const std::string& key, int input, int out) {
    run({Rms, out, input, bank->offset(key + ".weight", 2048)}, 1);
  }

  // Fetch only the rows used this step. Neither the 1 GiB token table nor
  // the thirteen per-layer code embedding tables need device residency.
  void embedding(float* dst, const std::string& key, int index, int count) {
    const auto& t = file.at(key);
    if (index < 0 || index >= count || t.dtype != DType::kBF16 ||
        t.shape != std::vector<int64_t>{count, 2048})
      throw std::invalid_argument("invalid Drama 3 embedding: " + key);
    uint16_t row[2048];
    file.read_range(row, static_cast<const uint8_t*>(t.data) + size_t(index) * sizeof(row),
                    sizeof(row));
    for (int j = 0; j < 2048; ++j) {
      uint32_t bits = uint32_t(row[j]) << 16;
      float v;
      std::memcpy(&v, &bits, sizeof(v));
      dst[j] += v;
    }
  }

  void full(bool tower) {
    std::string p = tower ? "attention." : "self_attn.";
    if (tower)
      linear(p + "wqkv", Norm, Qkv, 9216);
    else {
      linear(p + "q_proj", Norm, Qkv, 8192);
      linear(p + "k_proj", Norm, Qkv + 8192, 512);
      linear(p + "v_proj", Norm, Qkv + 8704, 512);
    }
    run({Rotate, Qkv, Qkv, bank->offset(p + "q_norm.weight", 256), 0, 0, int(tower), pos,
         bank->offset(p + "k_norm.weight", 256)},
        18);
    run({Attention, Mixed, Qkv, 0, 0, 0, int(tower), pos, Scores}, 16);
    linear(p + (tower ? "wo" : "o_proj"), Mixed, Hidden, 2048, 4096, true);
  }

  void recurrent() {
    const std::string p = "linear_attn.";
    linear(p + "in_proj_qkv", Norm, Qkv, 8192);
    linear(p + "in_proj_z", Norm, Z, 4096);
    linear(p + "in_proj_a", Norm, AB, 32);
    linear(p + "in_proj_b", Norm, AB + 32, 32);
    run({Conv, Qkv, Qkv, bank->offset(p + "conv1d.weight", 8192 * 4)}, 32);
    run({Delta, Mixed, Qkv, bank->offset(p + "A_log", 32), 0, 0, AB, 0,
         bank->offset(p + "dt_bias", 32)},
        512);
    run({Gated, Mixed, Z, bank->offset(p + "norm.weight", 128)}, 16);
    linear(p + "out_proj", Mixed, Hidden, 2048, 4096, true);
  }

  void moe(Layer& l, int layer) {
    linear("mlp.gate", Norm, Logits, 256);
    // Routing must be visible to the host before staging selected experts.
    auto logits = gpu.read(work, Logits, 256);
    int order[256];
    std::iota(order, order + 256, 0);
    for (float v : logits)
      if (!std::isfinite(v))
        throw std::runtime_error("non-finite Drama 3 routing logits");
    std::partial_sort(order, order + 8, order + 256, [&](int a, int b) {
      return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    float probs[8], sum = 0;
    Buffer* slots[8];
    for (int k = 0; k < 8; ++k) {
      sum += probs[k] = std::exp(logits[order[k]] - logits[order[0]]);
      slots[k] = &experts.get(gpu, file, l, layer, order[k]);
    }
    for (float& p : probs)
      p /= sum;
    gpu.upload(work, probs, sizeof(probs), Prob * 4);
    int up = bank->offset("mlp.experts.gate_up_scale", 256 * 8 * 16, DType::kF32);
    int down = bank->offset("mlp.experts.down_scale", 256 * 16 * 4, DType::kF32);
    for (int k = 0; k < 8; ++k)
      run({Expert, Pairs + k * 1024, Norm, up, 1024, 2048, order[k]}, 128, slots[k]);
    run({SwiGLU, Acts, Pairs, 0, 0, 512}, 16);
    for (int k = 0; k < 8; ++k)
      run({Expert, Routed + k * 2048, Acts + k * 512, down, 2048, 512, order[k], 0,
           int(2 * MiB / 4)},
          256, slots[k]);
    linear("mlp.shared_expert_gate", Norm, Gate, 1);
    linear("mlp.shared_expert.gate_up_proj", Norm, Ffn, 1024);
    run({SwiGLU, Ffn, Ffn, 0, 0, 512}, 2);
    linear("mlp.shared_expert.down_proj", Ffn, Shared, 2048, 512);
    run({Combine, Hidden, Shared, Prob, 0, 0, Gate, 0, Routed}, 8);
  }

  void backbone(const Row& r) {
    float x[2048]{};
    embedding(x, "model.embed_tokens.weight", r.token, 252288);
    if (r.audio()) {
      embedding(x, "tower.codebook_embeddings.weight", 4096 + r.codes[1], 40960);
      for (float& v : x)
        v *= .70710678118f;
    }
    gpu.upload(work, x, sizeof(x));
    for (int i = 0; i < 40; ++i) {
      auto& l = layers[i];
      use(l.main);
      state = &l.state;
      norm("input_layernorm", Hidden, Norm);
      if (i % 4 == 3)
        full(false);
      else
        recurrent();
      norm("post_attention_layernorm", Hidden, Norm);
      moe(l, i);
    }
    use(output);
    norm("model.norm", Hidden, Hidden);
  }

  static std::string prefix(int i) {
    if (i < 40)
      return "model.layers." + std::to_string(i) + ".";
    if (i < 44)
      return "tower.shared_layers." + std::to_string(i - 40) + ".";
    return "tower.residual_layers." + std::to_string(i - 44) + ".";
  }

  void tower(const Row& r, Row& next, bool sample) {
    for (int i = 0; i < 13; ++i) {
      auto& l = layers[40 + i];
      use(l.main);
      state = &l.state;
      float x[2048]{};
      if (next.audio())
        embedding(x, prefix(40 + i) + "embedding.weight", next.codes[std::max(0, i - 4)], 4096);
      if (!i && r.audio())
        for (int j = 2; j < 10; ++j)
          embedding(x, "tower.codebook_embeddings.weight", 4096 * j + r.codes[j], 40960);
      gpu.upload(work, x, sizeof(x), Norm * 4);
      norm("enorm", Norm, Norm);
      norm("hnorm", Hidden, Norm + 2048);
      linear("eh_proj", Norm, Hidden, 2048, 4096);
      norm("attention_norm", Hidden, Norm);
      full(true);
      norm("ffn_norm", Hidden, Norm);
      use(l.ffn);
      linear("feed_forward.w13", Norm, Ffn, 12288);
      run({SwiGLU, Ffn, Ffn, 0, 0, 6144}, 24);
      linear("feed_forward.w2", Ffn, Hidden, 2048, 6144, true);
      norm("final_layernorm", Hidden, Hidden);
      if (sample && i >= 4) {
        linear("head", Hidden, Logits, 4096);
        next.codes[i - 3] = sampler.draw(gpu.read(work, Logits, 1024));
      }
    }
  }

public:
  Model(const Options& options, int capacity) : o(options), sampler(o) {
    o.progress("loading", 0, 1 + 40 + 2 * 13);
    file.open(o.model);
    work = gpu.allocate((Scores + 16 * capacity) * 4);
    output.add("model.norm.weight", file.at("model.norm.weight"));
    output.add("audio_head.weight", file.at("audio_head.weight"));
    std::vector<Bank*> banks{&output};
    size_t max_bank = output.bytes;
    for (int i = 0; i < 53; ++i) {
      auto& l = layers[i];
      bool recurrent = i < 40 && i % 4 != 3;
      l.state = gpu.allocate(4 * (recurrent ? 3 * 8192 + 4096 * 128 : size_t(capacity) * 1024));
      if (recurrent)
        gpu.stage(l.state, 0, l.state.size(), [&](void* dst) {
          std::memset(dst, 0, l.state.size());
        });
      auto p = prefix(i);
      for (auto it = file.tensors().lower_bound(p);
           it != file.tensors().end() && it->first.compare(0, p.size(), p) == 0; ++it) {
        auto name = it->first.substr(p.size());
        if (name == "embedding.weight" || name == "mlp.experts.gate_up_weight" ||
            name == "mlp.experts.down_weight")
          continue;
        auto& b =
            name.find("feed_forward.") == 0 || name == "final_layernorm.weight" ? l.ffn : l.main;
        b.add(name, it->second);
      }
      if (i >= 44)
        l.ffn.add("head.weight", file.at("tower.heads." + std::to_string(i - 44) + ".weight"));
      banks.push_back(&l.main);
      if (i >= 40)
        banks.push_back(&l.ffn);
      max_bank = std::max({max_bank, l.main.bytes, l.ffn.bytes});
      if (i >= 40)
        continue;
      auto expert = [&](std::string key, int m, int n) {
        const auto& t = file.at(p + "mlp.experts." + key + "_weight");
        if (t.dtype != DType::kF8E4M3 || t.shape != std::vector<int64_t>{256, m, n})
          throw std::invalid_argument("invalid Drama 3 expert bank: " + p + key);
        return static_cast<const uint8_t*>(t.data);
      };
      l.up = expert("gate_up", 1024, 2048);
      l.down = expert("down", 2048, 512);
    }
    gpu.flush();
    gpu.pool.trim();
    // Account for KV/state, staging and desktop headroom before caching weights.
    size_t budget = size_t(gpu.device.info().device_local_bytes());
    if (auto limit = memory::vram_limit())
      budget = std::min(budget, limit);
    if (o.vram_mib)
      budget = std::min(budget, size_t(o.vram_mib) * MiB);
    size_t reserve = std::max<size_t>(budget / 6, 1536 * MiB);
    size_t fixed = gpu.pool.reserved_bytes() + reserve + 8 * Experts::page + max_bank;
    if (budget < fixed)
      throw std::runtime_error(
          "not enough Vulkan memory for Drama 3 state and streaming workspace");
    size_t available = budget - fixed;
    int loaded = 0;
    bool streaming = false;
    for (auto b : banks) {
      if (!b->bytes)
        throw std::invalid_argument("empty Drama 3 layer");
      if (b->bytes <= available) {
        b->data = gpu.allocate(b->bytes);
        b->upload(gpu, file, b->data);
        available -= b->bytes;
        dense_bytes += b->bytes;
      } else {
        streaming = true;
      }
      o.progress("loading", ++loaded, int(banks.size()));
    }
    if (streaming) {
      stream = gpu.allocate(max_bank);
      dense_bytes += max_bank;
    }
    gpu.flush();
    gpu.pool.trim();
    size_t expert_budget = std::min<size_t>(available + 8 * Experts::page, 8192 * MiB);
    if (auto ram = memory::ram_limit())
      expert_budget = std::min(expert_budget, ram / 2);
    experts.plan(expert_budget);
  }

  Speech run(const std::vector<Row>& prompt) {
    auto result = sample_speech(
        o, prompt, pos, sampler,
        [&](const Row& row) {
          backbone(row);
        },
        [&](const Row& row, Row& next, bool sample) {
          tower(row, next, sample);
        },
        [&] {
          linear("audio_head", Hidden, Logits, 4097);
          return gpu.read(work, Logits, 4097);
        });
    result.dense_device_bytes = dense_bytes;
    result.expert_device_bytes = experts.bytes();
    result.expert_hits = experts.hits;
    result.expert_reads = experts.reads;
    return result;
  }
};
} // namespace

Speech generate_vulkan(const Options& o, const std::vector<Row>& rows) {
  return Model(o, int(rows.size()) + o.max_frames).run(rows);
}
} // namespace slopfab::drama3
