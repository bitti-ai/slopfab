#include "drama3.h"
#include "slopfab/safetensors.h"
#include "../whisper/internal.h"
#if SLOPFAB_WITH_CUDA && SLOPFAB_WITH_VULKAN
#include "slopfab/cuda/device.h"
#endif
#include <algorithm>
#include <cmath>

namespace slopfab::drama3 {
Reference voice_reference(const std::string& transcript, int index, const std::vector<float>& audio,
                          int sample_rate, int channels) {
  tagged(transcript, index);
  if (audio.size() > size_t(30) * sample_rate * channels)
    throw std::invalid_argument("each reference must be at most 30 seconds");
  auto pcm = whisper::resample_mono(audio, sample_rate, channels, rate);
  if (std::none_of(pcm.begin(), pcm.end(), [](float v) { return std::abs(v) > 1e-6f; }))
    throw std::invalid_argument("silent voice reference");
  return {transcript, std::move(pcm)};
}

std::string prepare(Options& o, std::string backend, [[maybe_unused]] bool dry) {
  if (backend != "auto" && backend != "cuda" && backend != "vulkan")
    throw std::invalid_argument("Drama 3 requires auto, cuda or vulkan");
  {
    SafeTensors model, codec;
    model.open(o.model);
    codec.open(o.codec);
    auto valid = [](const SafeTensors& f, const char* name, DType dtype,
                    std::vector<int64_t> shape) {
      auto t = f.find(name);
      return t && t->dtype == dtype && t->shape == shape;
    };
    if (!valid(model, "audio_head.weight", DType::kBF16, {4097, 2048}) ||
        !valid(model, "model.embed_tokens.weight", DType::kBF16, {252288, 2048}) ||
        !valid(model, "model.layers.39.mlp.experts.down_weight", DType::kF8E4M3,
               {256, 2048, 512}) ||
        !valid(model, "tower.heads.8.weight", DType::kBF16, {4096, 2048}) ||
        !valid(codec, "decoder.model.0.conv.weight", DType::kF32, {1536, 1024, 7}))
      throw std::invalid_argument(
                     "expected Drama 3 FP8 experts, BF16 dense weights and codec");
  }
  if (backend == "auto") {
#if SLOPFAB_WITH_CUDA && SLOPFAB_WITH_VULKAN
    backend = o.vram_mib || (!dry && cuda::device_count() == 0) ? "vulkan" : "cuda";
#elif SLOPFAB_WITH_CUDA
    backend = "cuda";
#else
    backend = "vulkan";
#endif
  }
  o.vulkan = backend == "vulkan";
  if (o.vram_mib && !o.vulkan)
    throw std::invalid_argument("--vram-mib requires the Vulkan TTS backend");
#if !SLOPFAB_WITH_VULKAN
  if (o.vulkan)
    throw std::invalid_argument(
                   "Drama 3 requires a Vulkan-enabled build for --backend vulkan");
#endif
#if !SLOPFAB_WITH_CUDA
  if (!o.vulkan)
    throw std::invalid_argument("Drama 3 requires a CUDA-enabled build for --backend cuda");
#endif
  return backend;
}

Speech synthesize(const Options& o, const std::string& text, const std::vector<Reference>& refs,
                  std::vector<float>& pcm) {
  auto rows = prompt(o, text, refs, false);
  Speech speech;
#if SLOPFAB_WITH_VULKAN
  if (o.vulkan) {
    speech = generate_vulkan(o, rows);
    pcm = decode_vulkan(o, speech.frames);
  }
#endif
#if SLOPFAB_WITH_CUDA
  if (!o.vulkan) {
    speech = generate(o, rows);
    pcm = decode(o, speech.frames);
  }
#endif
  return speech;
}
} // namespace slopfab::drama3
