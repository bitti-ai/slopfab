#pragma once
#include <functional>
#include <string>
#include <vector>

namespace slopfab::sheetsage {
struct Options {
  std::string model, heads, backend = "auto";
  std::function<void(const std::string& stage, double fraction)> progress;
};

struct Result {
  std::string abc, backend;
  int bpm = 0, notes = 0, bars = 0;
};

// SheetSage2-Refined frame heads. Input is interleaved floating-point PCM.
Result transcribe(const std::vector<float>& pcm, int rate, int channels, const Options&);
} // namespace slopfab::sheetsage
