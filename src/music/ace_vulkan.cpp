#define SLOPFAB_MUSIC_VULKAN 1
#include "ace_pipeline.inc"
#include "ace_lm.inc"

namespace slopfab::music_vulkan::ace {
Runtime::Runtime(const std::string& path) : music_gpu::Runtime(path) {
  engine->flush();
  engine->context.prepare_pipeline_sets(engine->device, vulkan::TensorPipelineSet::kAceMusic);
}

Tensor Runtime::norm(const Tensor& x, const std::string& name, int width, bool offset,
                     const Tensor* gate) {
  if (!width)
    width = x.cols;
  if (width <= 0 || x.cols % width || checkpoint.at(name).numel() != width ||
      offset == bool(gate) || (gate && (gate->rows != x.rows || gate->cols != x.cols)))
    throw std::invalid_argument("ACE Music RMSNorm shape: " + name);
  Tensor y(x.rows, x.cols);
  auto& w = weight(name);
  uint32_t rows = x.rows * x.cols / width;
  engine->op(x.data, w, gate ? gate->data : w, y.data, {23, rows, uint32_t(width), uint32_t(!offset)},
             rows);
  return y;
}

vulkan::DeviceTensor& Runtime::delta_parameters(const std::string& p) {
  auto it = delta_parameters_.find(p);
  if (it != delta_parameters_.end())
    return it->second;
  auto bias = to_f32(checkpoint.at(p + "dt_bias"));
  auto log_a = to_f32(checkpoint.at(p + "A_log"));
  if (bias.size() != 16 || log_a.size() != 16)
    throw std::invalid_argument("ACE Music delta parameters");
  bias.insert(bias.end(), log_a.begin(), log_a.end());
  return delta_parameters_.emplace(p, engine->upload(bias, 1, 32)).first->second;
}

void Runtime::release_prefix(const std::string& prefix) {
  music_gpu::Runtime::release_prefix(prefix);
  for (auto it = delta_parameters_.begin(); it != delta_parameters_.end();)
    if (it->first.rfind(prefix, 0) == 0)
      it = delta_parameters_.erase(it);
    else
      ++it;
}

namespace {
vulkan::DeviceTensor& weight(Runtime& rt, const std::string& name, int count) {
  if (rt.checkpoint.at(name).numel() != count)
    throw std::invalid_argument("ACE Music weight size mismatch: " + name);
  return rt.weight(name);
}

Tensor linear_attention(Runtime& rt, const Tensor& x, const std::string& p, Cache* cache,
                        Tensor* query) {
  auto mixed = rt.project(x, p + "in_proj_qkv");
  auto a = rt.project(x, p + "in_proj_a"), b = rt.project(x, p + "in_proj_b");
  if (mixed.cols != 6144 || a.cols != 16 || b.cols != 16)
    throw std::invalid_argument("ACE Music linear attention dimensions");
  const bool resume = cache && cache->history.rows;
  Tensor input(x.rows + 3, 6144), qkv(x.rows, 6144), out(x.rows, 2048);
  if (resume)
    gpu_copy_rows(cache->history, input, 0, 0, 3);
  else
    gpu_zero(input);
  gpu_copy_rows(mixed, input, 0, 3, x.rows);
  if (cache) {
    if (!resume) {
      cache->history = Tensor(3, 6144);
      cache->state = rt.engine->allocate(2048, 128, ScalarType::kFloat32);
    }
    gpu_copy_rows(input, cache->history, x.rows, 0, 3);
  }
  auto& kernel = weight(rt, p + "conv1d.weight", 6144 * 4);
  rt.engine->op(input.data, kernel, kernel, qkv.data, {20, uint32_t(x.rows * 6144)}, x.rows * 24);
  auto& params = rt.delta_parameters(p);
  auto decay = rt.engine->allocate(x.rows, 32, ScalarType::kFloat32);
  rt.engine->op(a.data, b.data, params, decay, {21, uint32_t(x.rows * 16)}, (x.rows + 15) / 16);
  rt.engine->op(qkv.data, decay, cache ? cache->state : decay, out.data,
                {22, uint32_t(x.rows), uint32_t(resume), uint32_t(cache != nullptr)}, 256);
  if (query)
    *query = moss::slice(qkv, 0, 2048);
  auto z = rt.project(x, p + "in_proj_z");
  return rt.project(rt.norm(out, p + "norm.weight", 128, false, &z), p + "out_proj");
}

Tensor sigmoid_gate(const Tensor& x, const Tensor& gate) {
  if (gate.rows != x.rows || gate.cols != x.cols)
    throw std::invalid_argument("ACE Music attention gate shape");
  Tensor out(x.rows, x.cols);
  uint32_t n = x.rows * x.cols;
  x.engine->op(x.data, gate.data, gate.data, out.data, {24, n}, (n + 255) / 256);
  return out;
}

void reverse(Tensor& x) {
  Tensor y(x.rows, x.cols);
  uint32_t n = x.rows * x.cols;
  x.engine->op(x.data, x.data, x.data, y.data, {25, n, uint32_t(x.cols)}, (n + 255) / 256);
  x = std::move(y);
}

void add_refiner(Tensor& x, const Tensor& extra, float scale, int first) {
  uint32_t bits, n = extra.rows * extra.cols;
  std::memcpy(&bits, &scale, sizeof(bits));
  x.engine->op(x.data, extra.data, extra.data, x.data, {26, n, uint32_t(first * 2048), bits},
               (n + 255) / 256);
}

void inject(Runtime& rt, Tensor& x, Tensor& write, int offset, bool first) {
  if (first) {
    auto& scale = weight(rt, lm + "scale", 2048);
    rt.engine->op(write.data, scale, scale, write.data, {27, uint32_t(x.rows * 2048)}, x.rows * 8);
  }
  auto& initial = first ? weight(rt, lm + "initial_state.weight", context * 2048) : x.data;
  auto& decay = weight(rt, lm + "decay", 2048);
  rt.engine->op(initial, write.data, decay, x.data,
                {28, uint32_t(x.rows), uint32_t(first ? offset * 2048 : 0)}, x.rows);
}

#include "ace_transformer.inc"

std::vector<float> LanguageModel::logits(const std::vector<int32_t>& ids, bool music) {
  if (ids.empty() || (offset && ids.size() != 1) || ids.size() + offset > size_t(capacity) ||
      capacity > context)
    throw std::invalid_argument("ACE Music exceeds 24576-token context");
  auto input = embedding(rt, lm + "embed_tokens.weight", ids);
  auto x = transform(rt, std::move(input), lm, progress, 0, this);
  offset += int(ids.size());
  int first = music ? eos : 0, count = music_start + codec_size - first;
  auto head = rt.project(x, lm + "embed_tokens", true, first);
  if (head.cols < count)
    throw std::invalid_argument("ACE Music tied vocabulary dimensions");
  auto logits = moss::to_host(head);
  logits.resize(count);
  return logits;
}
} // namespace slopfab::music_vulkan::ace
