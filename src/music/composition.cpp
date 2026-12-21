#include "composition.h"
#include "slopfab/safetensors.h"
#include "slopfab/model_profile.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <iomanip>
#include <stdexcept>

namespace slopfab {
namespace {
void require(bool ok, const char* message) {
  if (!ok)
    throw std::invalid_argument(std::string("invalid music composition: ") + message);
}

template <typename T> T number(const std::string& value) {
  T n{};
  auto end = value.data() + value.size();
  auto result = std::from_chars(value.data(), end, n);
  require(result.ec == std::errc{} && result.ptr == end, "invalid number");
  return n;
}

void splice(std::vector<float>& audio, const MusicRender& edit) {
  const auto& old = edit.source_pcm;
  const size_t end = std::min(old.size(), audio.size());
  const size_t start = std::min(size_t(edit.cut) * music::stereo_values, end);
  std::copy_n(old.begin(), start, audio.begin());
  if (start == end && start >= 2 && start < audio.size()) {
    // At the original end there is no overlap. Match the last sample, then
    // taper the offset over the first 5 ms of the new stereo audio.
    // Keep the gain curve fixed even on partial decodes of a previous edit.
    constexpr size_t taper = 480;
    const size_t count = std::min(taper, audio.size() - start);
    for (size_t ch = 0; ch < 2; ++ch) {
      float delta = old[start - 2 + ch] - audio[start + ch];
      for (size_t i = 0; i < count; i += 2)
        audio[start + i + ch] += delta * (1.f - float(i) / taper);
    }
  }
  for (size_t i = start; i + 2 < end; i += 2) {
    float gain = float(i - start) / float(end - start - 2);
    for (size_t j : {i, i + 1})
      audio[j] = (1 - gain) * old[j] + gain * audio[j];
  }
}
}

std::shared_ptr<const MusicRender> music::apply_music_edit(
    std::vector<float>& audio, int cut, std::shared_ptr<const MusicRender> source,
    const std::function<std::vector<float>(int)>& decode_source) {
  if (cut >= 0) {
    auto take = std::make_shared<MusicRender>();
    take->cut = cut;
    auto& pcm = take->source_pcm;
    const size_t limit = std::min(audio.size(), size_t(cut + fade_frames) * stereo_values);
    if (source->cut >= 0 && limit <= size_t(source->cut) * stereo_values &&
        limit <= source->source_pcm.size()) {
      pcm.assign(source->source_pcm.begin(), source->source_pcm.begin() + limit);
    } else {
      // Reconstruct the entire previous fade before trimming it to the new cut.
      size_t needed = std::max(limit, source->source_pcm.size());
      pcm = decode_source(int((needed + stereo_values - 1) / stereo_values));
      if (source->cut >= 0)
        splice(pcm, *source);
      pcm.resize(std::min(pcm.size(), limit));
    }
    source = std::move(take);
  }
  if (source && source->cut >= 0)
    splice(audio, *source);
  return source;
}

void music::save_composition(const std::string& path, const GenerateRequest& r,
                             MusicComposition c, std::vector<TensorWrite> tensors) {
  const auto renderer = request_model_family(r);
  if (!r.music_composition) {
    c.composer = renderer;
    c.prompt = r.prompt;
    c.lyrics = r.music.lyrics;
    c.planning = r.music.planning;
    c.duration = r.music.duration;
  }
  std::ostringstream duration;
  duration.imbue(std::locale::classic());
  duration << std::setprecision(17) << c.duration;
  std::map<std::string, std::string> meta{
      {"slopfab.music_version", "1"}, {"slopfab.model_family", renderer},
      {"music.composer", c.composer}, {"music.prompt", c.prompt}, {"music.lyrics", c.lyrics},
      {"music.planning", c.planning}, {"music.seed", std::to_string(r.seed)},
      {"music.duration", duration.str()}, {"ace.plan", c.plan}, {"ace.abc", c.score}};
  if (renderer == c.composer && c.render && c.render->cut >= 0) {
    const std::string name = renderer == "yue2" ? "yue" : "ace";
    meta[name + ".retake_frame"] = std::to_string(c.render->cut);
    const auto& pcm = c.render->source_pcm;
    tensors.push_back({name + "_retake_pcm", {int64_t(pcm.size() / 2), 2}, pcm});
  }
  if (c.composer == "minimax_music3") {
    tensors.push_back({"music_hidden", {c.frames(), 32768}, std::move(c.hidden)});
  } else {
    // Preserve the diagnostic dump convention (YuE2 vocabulary IDs, raw ACE codes).
    std::vector<float> ids(c.codes.begin(), c.codes.end());
    if (renderer == "yue2")
      for (auto& id : ids)
        id += codec_offset;
    tensors.push_back({"semantic_tokens", {c.frames()}, std::move(ids)});
    if (!c.abc_ids.empty())
      tensors.push_back({"yue_abc_ids", {int64_t(c.abc_ids.size())}, {}, DType::kI32,
                         std::move(c.abc_ids)});
  }
  const auto parent = std::filesystem::u8path(path).parent_path();
  if (!parent.empty())
    std::filesystem::create_directories(parent);
  write_safetensors_atomic(path, tensors, meta);
}

std::shared_ptr<const MusicComposition> load_music_composition(const std::string& path) {
  SafeTensors file;
  file.open(path);
  const auto& meta = file.metadata();
  auto field = [&](const char* name) -> const std::string& {
    auto it = meta.find(name);
    require(it != meta.end(), "missing metadata (older diagnostic dumps cannot be rendered)");
    return it->second;
  };
  require(field("slopfab.music_version") == "1", "unsupported format version");
  auto c = std::make_shared<MusicComposition>();
  c->composer = field("music.composer");
  const auto& renderer = field("slopfab.model_family");
  require(is_music_family(c->composer) && is_music_family(renderer) &&
              (c->composer == "minimax_music3") == (renderer == "minimax_music3"),
          "incompatible model families");
  c->prompt = field("music.prompt");
  c->lyrics = field("music.lyrics");
  c->planning = field("music.planning");
  require(c->planning == "off" || c->planning == "full" || c->planning == "melody",
          "unknown planning mode");
  c->seed = number<uint64_t>(field("music.seed"));
  c->duration = number<double>(field("music.duration"));
  require(c->duration > 0 && c->duration <= 300, "invalid duration");
  c->plan = field("ace.plan");
  c->score = field("ace.abc");
  if (c->composer == "minimax_music3") {
    const auto& t = file.at("music_hidden");
    require(t.dtype == DType::kF32 && t.shape.size() == 2 && t.shape[0] > 0 &&
                t.shape[0] <= 7500 && t.shape[1] == 32768, "invalid MiniMax hidden states");
    c->hidden.resize(size_t(t.numel()));
    std::memcpy(c->hidden.data(), t.data, t.nbytes);
    for (float v : c->hidden)
      require(std::isfinite(v), "non-finite MiniMax hidden state");
  } else {
    const auto& t = file.at("semantic_tokens");
    require(t.dtype == DType::kF32 && t.shape.size() == 1 && t.shape[0] > 0 &&
                t.shape[0] <= 7500, "expected 1 to 7500 semantic tokens");
    std::vector<float> ids(size_t(t.numel()));
    std::memcpy(ids.data(), t.data, t.nbytes);
    for (float id : ids) {
      const float code = id - (renderer == "yue2" ? music::codec_offset : 0);
      require(code >= 0 && code < music::codec_size && std::floor(code) == code,
              "semantic code outside vocabulary");
      c->codes.push_back(int32_t(code));
    }
    if (c->composer == renderer) {
      const bool yue = renderer == "yue2";
      const std::string name = yue ? "yue" : "ace";
      auto read = [](const TensorView& tensor, int rows, int cols) {
        require(tensor.dtype == DType::kF32 && tensor.shape.size() == 2 &&
                    tensor.shape[0] == rows && tensor.shape[1] == cols,
                "invalid music render tensor");
        std::vector<float> data(size_t(tensor.numel()));
        std::memcpy(data.data(), tensor.data, tensor.nbytes);
        for (float v : data)
          require(std::isfinite(v), "non-finite music render tensor");
        return data;
      };
      auto cut = meta.find(name + ".retake_frame");
      if (auto latent = file.find("audio_latents")) {
        auto render = std::make_shared<MusicRender>();
        render->latents = read(*latent, c->frames(), yue ? 64 : 128);
        if (cut != meta.end()) {
          int frame = number<int>(cut->second);
          require(frame >= 0 && frame < c->frames() && (yue || frame % 2 == 0),
                  "invalid music retake frame");
          const auto& pcm = file.at(name + "_retake_pcm");
          const int tail = yue ? music::yue_tail_samples : 0;
          require(pcm.shape.size() == 2 && pcm.shape[0] > 0 &&
                      pcm.shape[0] >= frame * 1920 - tail &&
                      pcm.shape[0] <= (frame + music::fade_frames) * 1920,
                  "invalid music retake audio length");
          render->cut = frame;
          render->source_pcm = read(pcm, int(pcm.shape[0]), 2);
        }
        c->render = std::move(render);
      } else
        require(cut == meta.end(), "missing music retake latents");
    }
    if (auto t = file.find("yue_abc_ids")) {
      require(c->composer == "yue2" && c->planning != "off" && t->dtype == DType::kI32 &&
                  t->shape.size() == 1 && t->shape[0] > 0 && t->shape[0] < music::context,
              "invalid YuE2 score");
      c->abc_ids.resize(size_t(t->numel()));
      std::memcpy(c->abc_ids.data(), t->data, t->nbytes);
      for (auto id : c->abc_ids)
        require(id >= 0 && id < music::codec_offset + music::codec_size, "invalid score token");
    }
  }
  return c;
}
} // namespace slopfab
