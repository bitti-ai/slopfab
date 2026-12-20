#pragma once
#include "slopfab/audio/wav.h"
#include <filesystem>

namespace slopfab::audio {
// The callback may throw to cancel after writing but before replacing the file.
void write_wav_atomic(const std::filesystem::path&, const std::vector<float>&, int channels,
                      int rate, SampleFormat format = SampleFormat::kPcm16,
                      void (*before_publish)() = nullptr);
} // namespace slopfab::audio
