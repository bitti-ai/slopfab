#pragma once
#include "slopfab/pipeline.h"
#include "slopfab/safetensors_write.h"
#include <functional>

namespace slopfab::music {
constexpr int stereo_values = 1920 * 2;
constexpr int fade_frames = 256;
constexpr int yue_tail_samples = 64;

// Decode only the original windows needed for a new splice. Replay applies
// the saved splice without opening the parent archive.
std::shared_ptr<const MusicRender> apply_music_edit(
    std::vector<float>& audio, int cut, std::shared_ptr<const MusicRender> source,
    const std::function<std::vector<float>(int)>& decode_source);
// On replay keep the composer's original inputs, even when changing renderer.
void save_composition(const std::string& path, const GenerateRequest& request,
                      MusicComposition composition, std::vector<TensorWrite> latents = {});
}
