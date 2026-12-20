#pragma once
#include "media.h"
#include "slopfab/reference_media.h"
#include "slopfab/json.h"

struct slopfab_audio : slopfab::ReferenceAudio {
  slopfab_audio() = default;
  explicit slopfab_audio(slopfab::ReferenceAudio data) : ReferenceAudio(std::move(data)) {}
  slopfab_audio(std::vector<float> pcm, int rate, int count) {
    interleaved = std::move(pcm);
    sample_rate = rate;
    channels = count;
  }
};

namespace slopfab::capi {
inline void return_string(char** out, const std::string& value) {
  if (!out) return;
  auto* copy = dup_string(value);
  if (!copy) throw std::bad_alloc();
  *out = copy;
}

inline std::string audio_backend(const char* name) {
  std::string backend = name && *name ? name : "auto";
  require_media(backend == "auto" || backend == "cpu" || backend == "cuda" || backend == "vulkan",
                "unknown audio backend");
  return backend;
}
} // namespace slopfab::capi
