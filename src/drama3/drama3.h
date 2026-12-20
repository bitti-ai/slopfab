#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace slopfab::drama3 {
constexpr int rate = 44100, hop = 2048, first_code = 248099;
using Codes = std::array<int, 10>;

struct Row {
  int token;
  Codes codes{};

  bool audio() const {
    return token >= first_code && token < first_code + 4096;
  }
};

struct Options {
  std::string model, codec, tokenizer;
  int max_frames = 2048, top_k = 30;
  float temperature = 1.f, top_p = .9f;
  uint64_t seed = 0;
  bool vulkan = false;
  int vram_mib = 0;
  std::function<void(const char*, int, int)> progress;
};

struct Reference {
  std::string transcript;
  std::vector<float> pcm;
};

struct Speech {
  std::vector<Codes> frames;
  bool truncated = false;
  size_t dense_device_bytes = 0, expert_device_bytes = 0;
  size_t expert_hits = 0, expert_reads = 0;
};

Reference voice_reference(const std::string& transcript, int index, const std::vector<float>& audio,
                          int sample_rate, int channels);
std::string prepare(Options&, std::string backend, bool dry);
Speech synthesize(const Options&, const std::string& text, const std::vector<Reference>&,
                  std::vector<float>& pcm);
std::string tagged(const std::string& text, int speaker = 0);
std::vector<Row> prompt(const Options&, const std::string&, const std::vector<Reference>&,
                        bool dry);
Speech generate(const Options&, const std::vector<Row>&);
std::vector<Codes> encode(const Options&, const std::vector<float>&);
std::vector<float> decode(const Options&, const std::vector<Codes>&);
Speech generate_vulkan(const Options&, const std::vector<Row>&);
std::vector<Codes> encode_vulkan(const Options&, const std::vector<float>&);
std::vector<float> decode_vulkan(const Options&, const std::vector<Codes>&);
} // namespace slopfab::drama3
