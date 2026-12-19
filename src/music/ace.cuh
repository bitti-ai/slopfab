#pragma once
#include "runtime.cuh"
#include "slopfab/cuda/gemm.cuh"
#include "progress.h"

namespace slopfab::music::ace {
inline const std::string lm = "text_encoders.lm.", dit = "model.diffusion_model.";
constexpr int music_start = 248077, eos = 248044, im_end = 248046, think_end = 248069;

// The two visits to the shared eight-layer core have independent recurrent state.
struct Cache {
  Tensor keys, values, history;
  moss::TemporaryBuffer<float> state;
};

struct DecodeGraphs;

struct LanguageModel {
  Runtime& rt;
  Progress& progress;
  int capacity, offset = 0;
  Cache visits[32];
  std::shared_ptr<DecodeGraphs> graphs;
  void prepare_decode();
  std::vector<float> logits(const std::vector<int32_t>& ids, bool music);
};

struct Conditioning {
  Tensor prompt, lyrics;
  std::vector<int32_t> codes;
  std::string plan, score;
};

Conditioning condition(Runtime&, const GenerateRequest&, int frames, Progress&);
Tensor tower(Runtime&, Tensor, const std::string& prefix, Progress&, int audio_start = 0);
std::vector<float> decode(Runtime&, const std::vector<float>&, Progress&);
} // namespace slopfab::music::ace
