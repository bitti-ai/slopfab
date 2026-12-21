#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace slopfab {
class SafeTensors;

namespace text {
class Tokenizer;
}
struct GenerateRequest;
struct GeneratePlan;

// A rendered take can be the source of another edit. The original PCM
// through the end of the fade is needed to reproduce a previous splice.
struct MusicRender {
  std::vector<float> latents;
  int cut = -1;
  std::vector<float> source_pcm;
};

// Model-independent codes are zero based. Score tokens retain YuE2's exact
// prompt prefix. MiniMax uses its own hidden states instead of codec IDs.
struct MusicComposition {
  std::string composer, prompt, lyrics, planning, plan, score;
  std::vector<int32_t> codes, abc_ids;
  std::vector<float> hidden;
  std::shared_ptr<const MusicRender> render;
  uint64_t seed = 0;
  double duration = 0;
  int frames() const {
    return int(hidden.empty() ? codes.size() : hidden.size() / 32768);
  }
};

std::shared_ptr<const MusicComposition> load_music_composition(const std::string& path);

inline bool is_music_family(std::string_view family) {
  return family == "yue2" || family == "minimax_music3" || family == "ace_music_v1_flash";
}

// Duration is a generation ceiling. EOS may finish a song sooner.
struct MusicSettings {
  std::string lyrics;
  std::string planning = "full"; // YuE2: full, melody, off. ACE: full, off
  std::string abc;
  double duration = 30;
  float temperature = 1.f;
  float top_p = .95f;
  int top_k = 0; // zero selects 100 for YuE2 and ACE, 50 for MiniMax Music3
  float repetition_penalty = 1.2f;
  float semantic_guidance = 0.f; // zero selects the model's recipe
  float flow_guidance = 0.f;     // MiniMax Music3: zero selects 1.7
  int abc_max_tokens = 4096;
  std::string flow_sampler = "default"; // YuE2: default/midpoint or dpmpp_2m
  std::optional<double> retake_at; // seconds into the saved composition
  std::optional<double> extend_to; // YuE2 total duration ceiling, including the opening
  bool editing() const { return retake_at || extend_to; }
};

std::string read_music_abc(const std::string& path);
MusicSettings parse_music_settings(const std::string& json);
void validate_music_settings(const MusicSettings& settings);
GeneratePlan resolve_music_plan(const GenerateRequest& request);

namespace music {
void load_yue_tokenizer(text::Tokenizer&, const SafeTensors&);
std::vector<int32_t> minimax_prompt(const SafeTensors&, const std::string& caption,
                                    const std::string& lyrics);
int minimax_latent_length(int frames);
// FP32 phase evaluation, then sin/cos; narrowing phases aliases long windows.
std::vector<float> minimax_rotary_table(int positions, const std::vector<float>& frequencies);
constexpr int eod = 151643, abc_start = 151847, abc_end = 151848;
constexpr int music_start = 151851, music_end = 151852;
constexpr int codec_offset = 151853, codec_size = 32768, context = 24576;
std::string yue_instruction(const std::string& planning);
}
}
