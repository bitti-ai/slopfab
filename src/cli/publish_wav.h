#pragma once
#include "slopfab/audio/wav.h"
#include <filesystem>

namespace slopfab::cli {
void publish_wav(const std::filesystem::path&, const std::vector<float>&, int channels, int rate,
                 audio::SampleFormat format);
}
