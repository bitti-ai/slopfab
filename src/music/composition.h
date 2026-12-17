#pragma once
#include "slopfab/pipeline.h"
#include "slopfab/safetensors_write.h"

namespace slopfab::music {
// On replay keep the composer's original inputs, even when changing renderer.
void save_composition(const std::string& path, const GenerateRequest& request,
                      MusicComposition composition, std::vector<TensorWrite> latents = {});
}
