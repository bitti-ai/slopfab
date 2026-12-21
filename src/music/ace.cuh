#pragma once
#include "runtime.cuh"
#ifndef SLOPFAB_MUSIC_VULKAN
#include "slopfab/cuda/gemm.cuh"
#endif
#include "progress.h"

namespace slopfab::SLOPFAB_MUSIC_NS::ace {
#ifdef SLOPFAB_MUSIC_VULKAN
class Runtime : public music_gpu::Runtime {
public:
  explicit Runtime(const std::string&);
  Tensor norm(const Tensor&, const std::string&, int width, bool offset, const Tensor* gate = nullptr);
  vulkan::DeviceTensor& delta_parameters(const std::string&);
  void release_prefix(const std::string&);

private:
  std::map<std::string, vulkan::DeviceTensor> delta_parameters_;
};
#else
using moss::Runtime;
#endif
inline const std::string lm = "text_encoders.lm.", dit = "model.diffusion_model.";
constexpr int music_start = 248077, eos = 248044, im_end = 248046, think_end = 248069;

// The two visits to the shared eight-layer core have independent recurrent state.
struct Cache {
  Tensor keys, values, history;
#ifdef SLOPFAB_MUSIC_VULKAN
  vulkan::DeviceTensor state;
#else
  moss::TemporaryBuffer<float> state;
#endif
};

struct DecodeGraphs;

struct LanguageModel {
  Runtime& rt;
  Progress& progress;
  int capacity, offset = 0;
  Cache visits[32];
#ifndef SLOPFAB_MUSIC_VULKAN
  std::shared_ptr<DecodeGraphs> graphs;
  void prepare_decode();
#endif
  std::vector<float> logits(const std::vector<int32_t>& ids, bool music);
};

struct Conditioning {
  Tensor prompt, lyrics;
  std::vector<int32_t> codes;
  std::string plan, score;
};

Conditioning condition(Runtime&, const GenerateRequest&, const GeneratePlan&, Progress&);
Tensor tower(Runtime&, Tensor, const std::string& prefix, Progress&, int audio_start = 0);
std::vector<float> decode(Runtime&, const std::vector<float>&, Progress&, int max_frames = 0);
} // namespace slopfab::SLOPFAB_MUSIC_NS::ace
