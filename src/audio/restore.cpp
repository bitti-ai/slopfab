#include "slopfab/audio/restore.h"
#include "fft.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace slopfab::audio {
namespace {
#include "restore_weights.inc"

constexpr int n = 512, hop = n / 4, bins = n / 2 + 1;
using Spectrum = std::array<std::complex<float>, n>;
using Band = std::array<float, bins>;

struct Frame {
  Spectrum values[2]{};
  Band power{}, log_power{}, band{}, band_log{}, mask{};
  float mean = 0;
};

// Per-bin contamination estimate. Both channels receive one real gain,
// so neither channel's phase or level relative to the other is replaced.
float estimate(std::array<float, 8> x) {
  for (auto& f : x)
    f = std::clamp(f, -4.f, 4.f);
  float z = bias;
  for (const auto& unit : hidden) {
    float h = unit[8];
    for (size_t j = 0; j < x.size(); ++j)
      h += unit[j] * x[j];
    z += unit[9] * std::tanh(h);
  }
  return 1.f / (1.f + std::exp(-z));
}

void predict(Frame* frames, int t, int count, float mean) {
  auto& f = frames[t];
  auto logp = [mean](float value) {
    return std::log(std::max(value, mean * 1e-10f));
  };
  const float level = logp(f.mean);
  for (int k = 0; k < bins; ++k) {
    float power = 0, context = 0, log_context = 0;
    for (int j = -4; j <= 4; ++j) {
      auto& near = frames[std::clamp(t + j, 0, count - 1)];
      power += near.power[k];
      context += near.band[k];
      log_context += near.band_log[k];
    }
    const float p = f.log_power[k], b = logp(f.band[k]), c = logp(context / 9);
    f.mask[k] = estimate({float(k) / (bins - 1), (p - level) / 5, (p - b) / 3,
                          (p - logp(power / 9)) / 3, (b - c) / 3, (c - level) / 5,
                          (level - logp(mean)) / 4, (c - log_context / 9) / 2});
  }
}
} // namespace

void restore_audio(std::vector<float>& pcm, int channels, int sample_rate, float mix) {
  if (mix == 0)
    return;
  if (!(mix > 0 && mix <= 1) || sample_rate != 32000 || (channels != 1 && channels != 2) ||
      pcm.size() % channels)
    throw std::invalid_argument("audio restoration needs 32 kHz mono/stereo and a mix in [0,1]");
  double energy = 0;
  for (float v : pcm)
    energy += double(v) * v;
  if (!std::isfinite(energy))
    throw std::invalid_argument("non-finite samples in audio restoration");
  if (energy < 1e-20)
    return;
  const int64_t length = int64_t(pcm.size() / channels);
  // Mean spectral power of a unitary FFT with periodic Hann analysis.
  const float mean = float(energy / pcm.size() * .375);
  std::array<float, n> window{};
  for (int i = 0; i < n; ++i)
    window[i] = float(.5 - .5 * std::cos(6.283185307179586 * i / n));

  // Include all windows intersecting either endpoint. Four overlapping
  // squared Hann windows sum to 1.5, including at the first and last sample.
  std::vector<float> output(pcm.size());
  const int64_t total = (length + hop - 1) / hop + 3;
  constexpr int chunk = 256, halo = 5;
  for (int64_t start = 0; start < total; start += chunk) {
    const auto first = std::max<int64_t>(0, start - halo);
    const auto end = std::min(total, start + chunk);
    const int count = int(std::min(total, end + halo) - first);
    std::vector<Frame> frames(count);
    for (int t = 0; t < count; ++t) {
      auto& f = frames[t];
      const auto offset = (first + t - 3) * hop;
      for (int ch = 0; ch < channels; ++ch) {
        auto& spec = f.values[ch];
        for (int i = 0; i < n; ++i)
          if (offset + i >= 0 && offset + i < length)
            spec[i] = window[i] * pcm[(offset + i) * channels + ch];
        fft(spec, false);
        for (int k = 0; k < bins; ++k)
          f.power[k] += std::norm(spec[k]) / channels;
      }
      for (int k = 0; k < bins; ++k) {
        f.mean += f.power[k] / bins;
        f.log_power[k] = std::log(std::max(f.power[k], mean * 1e-10f));
      }
      for (int k = 0; k < bins; ++k)
        for (int j = -4; j <= 4; ++j) {
          int i = std::clamp(k + j, 0, bins - 1);
          f.band[k] += f.power[i] / 9;
          f.band_log[k] += f.log_power[i] / 9;
        }
    }
    const int begin = int(start - first), stop = int(end - first);
    for (int t = std::max(0, begin - 1); t < std::min(stop + 1, count); ++t)
      predict(frames.data(), t, count, mean);
    for (int t = begin; t < stop; ++t) {
      // Smooth across time and frequency to avoid isolated musical-noise
      // artifacts. Limit attenuation to 9 dB even at maximum mix.
      for (int k = 0; k < bins; ++k) {
        float mask = 0;
        for (int dt = -1; dt <= 1; ++dt) {
          const auto& m = frames[std::clamp(t + dt, 0, count - 1)].mask;
          mask +=
              (m[std::max(k - 1, 0)] + 2 * m[k] + m[std::min(k + 1, bins - 1)]) * (dt == 0 ? 2 : 1);
        }
        const float gain = 1 - mix * std::min(.645f, mask / 16);
        for (int ch = 0; ch < channels; ++ch) {
          auto& spec = frames[t].values[ch];
          spec[k] *= gain;
          if (k && k < n / 2)
            spec[n - k] *= gain;
        }
      }
      const auto offset = (first + t - 3) * hop;
      for (int ch = 0; ch < channels; ++ch) {
        auto& spec = frames[t].values[ch];
        fft(spec, true);
        for (int i = 0; i < n; ++i)
          if (offset + i >= 0 && offset + i < length)
            output[(offset + i) * channels + ch] += window[i] * spec[i].real() / 1.5f;
      }
    }
  }
  pcm.swap(output);
}
} // namespace slopfab::audio
