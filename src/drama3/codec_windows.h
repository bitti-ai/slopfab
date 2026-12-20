#pragma once
#include "drama3.h"
#include <algorithm>

namespace slopfab::drama3 {
template <class Codec>
std::vector<float> decode_windows(const Options& o, const std::vector<Codes>& frames) {
  Codec codec(o, false);
  std::vector<float> result;
  result.reserve(frames.size() * hop);
  // Retain causal history across windows without buffering a whole-recording activation.
  for (int i = 0; i < int(frames.size()); i += 256) {
    o.progress("codec", i, int(frames.size()));
    int first = std::max(0, i - 320), end = std::min(int(frames.size()), i + 256);
    std::vector<Codes> window(frames.begin() + first, frames.begin() + end);
    auto audio = codec.waveform(window.data(), int(window.size()));
    result.insert(result.end(), audio.begin() + (i - first) * hop, audio.end());
  }
  return result;
}
} // namespace slopfab::drama3
