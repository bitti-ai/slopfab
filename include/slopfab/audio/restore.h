#pragma once

#include <vector>

namespace slopfab::audio {
// Linked-channel spectral attenuation, trained at the H3 decoder rate.
// Mix 0 bypasses processing, 1 applies the full predicted attenuation.
void restore_audio(std::vector<float>& interleaved, int channels, int sample_rate, float mix);
} // namespace slopfab::audio
