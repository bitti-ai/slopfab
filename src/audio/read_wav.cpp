#include "slopfab/audio/wav.h"
#include "slopfab/reference_media.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace slopfab::audio {
namespace {
uint32_t le(const uint8_t* p, int n) {
  uint32_t v = 0;
  for (int i = 0; i < n; ++i)
    v |= uint32_t(p[i]) << (8 * i);
  return v;
}

void read(std::istream& in, void* p, size_t n) {
  if (!in.read(static_cast<char*>(p), std::streamsize(n)))
    throw std::invalid_argument("truncated native media file");
}
}

ReferenceAudio read_wav(const std::string& path, bool clamp_samples) {
  std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
  uint8_t head[12];
  read(in, head, 12);
  if (std::memcmp(head, "RIFF", 4) || std::memcmp(head + 8, "WAVE", 4))
    throw std::invalid_argument(
        "audio input must be PCM16/24/32 or float32 WAV; convert externally");
  ReferenceAudio result;
  int format = 0, bits = 0, align = 0;
  std::vector<uint8_t> pcm;
  while (in.peek() != EOF) {
    uint8_t h[8];
    read(in, h, 8);
    const uint32_t n = le(h + 4, 4);
    if (n > 256u * 1024 * 1024)
      throw std::invalid_argument("WAV chunk exceeds 256 MiB");
    if (!std::memcmp(h, "fmt ", 4)) {
      if (n < 16 || n > 4096)
        throw std::invalid_argument("invalid WAV format chunk");
      std::vector<uint8_t> data(n);
      read(in, data.data(), n);
      format = le(data.data(), 2);
      result.channels = le(data.data() + 2, 2);
      result.sample_rate = int(le(data.data() + 4, 4));
      align = le(data.data() + 12, 2);
      bits = le(data.data() + 14, 2);
      // WAVE_FORMAT_EXTENSIBLE is common for 24-bit mixes exported by DAWs.
      if (format == 0xfffe) {
        constexpr uint8_t suffix[] = {0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71};
        if (n < 40 || le(data.data() + 16, 2) < 22 ||
            std::memcmp(data.data() + 28, suffix, sizeof(suffix)) != 0)
          throw std::invalid_argument("unsupported extensible WAV format");
        format = int(le(data.data() + 24, 4));
      }
    } else if (!std::memcmp(h, "data", 4)) {
      if (!pcm.empty())
        throw std::invalid_argument("multiple WAV data chunks are unsupported");
      pcm.resize(n);
      read(in, pcm.data(), n);
    } else {
      in.seekg(n, std::ios::cur);
      if (!in)
        throw std::invalid_argument("truncated WAV chunk");
    }
    if (n & 1)
      in.get();
  }
  if ((result.channels != 1 && result.channels != 2) || result.sample_rate <= 0 ||
      result.sample_rate > 384000 ||
      !((format == 1 && (bits == 16 || bits == 24 || bits == 32)) || (format == 3 && bits == 32)) ||
      align != result.channels * (bits / 8) || pcm.empty() || pcm.size() % align)
    throw std::invalid_argument("unsupported WAV; use mono/stereo PCM16/24/32 or float32");
  result.interleaved.resize(pcm.size() / (bits / 8));
  for (size_t i = 0; i < result.interleaved.size(); ++i) {
    const auto p = pcm.data() + i * (bits / 8);
    float v;
    if (format == 3) {
      uint32_t raw = le(p, 4);
      std::memcpy(&v, &raw, 4);
    } else {
      uint32_t raw = le(p, bits / 8);
      int64_t value = raw;
      if (raw & (1u << (bits - 1)))
        value -= int64_t(1) << bits;
      v = float(double(value) / double(int64_t(1) << (bits - 1)));
    }
    if (!std::isfinite(v))
      throw std::invalid_argument("non-finite WAV sample");
    result.interleaved[i] = clamp_samples ? std::clamp(v, -1.0f, 1.0f) : v;
  }
  return result;
}
}
