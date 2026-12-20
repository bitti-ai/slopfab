#pragma once

#include "slopfab/model_profile.h"
#include "slopfab/pipeline.h"

#include <filesystem>

namespace slopfab::generation {
// H3 still denoises both streams. A WAV destination only changes delivery
// and which decoders need to be loaded after sampling.
inline bool h3_audio_only(const GenerateRequest& request) {
  return !request.still_image &&
         (request.h3_audio_only || std::filesystem::u8path(request.out_path).extension() == ".wav") &&
         request_model_family(request) == "h3";
}
} // namespace slopfab::generation
