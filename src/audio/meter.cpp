#include "meter.h"
#include <array>

namespace slopfab::audio::meter {
void validate(const std::vector<float>& pcm, int channels, int rate) {
  if ((channels != 1 && channels != 2) || pcm.empty() || pcm.size() % channels || rate < 8000 ||
      rate > 384000)
    throw std::invalid_argument("song input requires mono or stereo PCM at 8 to 384 kHz");
  for (float v : pcm)
    if (!std::isfinite(v))
      throw std::invalid_argument("non-finite song sample");
}

// BS.1770 K weighting, using the bilinear transform at the file's sample rate.
// The RLB stage deliberately has an unscaled [1,-2,1] numerator.
std::optional<double> integrated(const std::vector<float>& pcm, int channels, int rate) {
  const double k = std::tan(pi * 1681.974450955533 / rate), q = .7071752369554196;
  const double h = amplitude(3.999843853973347), m = std::pow(h, .4996667741545416);
  const double a = 1 + k / q + k * k;
  Biquad shelf{(h + m * k / q + k * k) / a, 2 * (k * k - h) / a, (h - m * k / q + k * k) / a,
               2 * (k * k - 1) / a, (1 - k / q + k * k) / a};
  const double f = std::tan(pi * 38.13547087602444 / rate), d = f / .5003270373238773;
  Biquad cut{1, -2, 1, 2 * (f * f - 1) / (1 + d + f * f), (1 - d + f * f) / (1 + d + f * f)};
  const size_t frames = pcm.size() / channels;
  std::array<double, 4> energy{};
  std::vector<double> blocks;
  double total = 0;
  constexpr double offset = -.691;
  const double gate = std::pow(10., (-70. - offset) / 10.);
  // Overlapping 400 ms windows with a 100 ms hop. Round boundaries independently
  // to avoid drift at rates that are not divisible by ten.
  auto boundary = [&](size_t i) {
    return (i * uint64_t(rate) + 5) / 10;
  };
  for (size_t n = 1; boundary(n) <= frames; ++n) {
    double sum = 0;
    for (size_t i = boundary(n - 1) * channels; i < boundary(n) * channels; i += channels)
      for (int c = 0; c < channels; ++c) {
        double y = cut.step(shelf.step(pcm[i + c], c), c);
        sum += y * y;
      }
    energy[n % 4] = sum;
    if (n >= 4) {
      double mean =
          (energy[0] + energy[1] + energy[2] + energy[3]) / (boundary(n) - boundary(n - 4));
      if (mean >= gate) {
        blocks.push_back(mean);
        total += mean;
      }
    }
  }
  if (blocks.empty())
    return std::nullopt;
  const double relative = total / blocks.size() * .1;
  total = 0;
  size_t count = 0;
  for (double e : blocks)
    if (e >= relative) {
      total += e;
      ++count;
    }
  return offset + 10 * std::log10(total / count);
}

// ITU-R BS.1770-5 Annex 2, four phases of the 48-tap interpolator.
// Check original samples too, including both ends of a zero-padded recording.
double true_peak(const std::vector<float>& pcm, int channels, std::vector<float>* envelope) {
  static constexpr float taps[12][4] = {
      {.001708984375f, -.0291748046875f, -.0189208984375f, -.00830078125f},
      {.010986328125f, .029296875f, .0330810546875f, .014892578125f},
      {-.0196533203125f, -.0517578125f, -.0582275390625f, -.026611328125f},
      {.033203125f, .089111328125f, .1015625f, .047607421875f},
      {-.0594482421875f, -.16650390625f, -.2003173828125f, -.102294921875f},
      {.1373291015625f, .465087890625f, .77978515625f, .97216796875f},
      {.97216796875f, .77978515625f, .465087890625f, .1373291015625f},
      {-.102294921875f, -.2003173828125f, -.16650390625f, -.0594482421875f},
      {.047607421875f, .1015625f, .089111328125f, .033203125f},
      {-.026611328125f, -.0582275390625f, -.0517578125f, -.0196533203125f},
      {.014892578125f, .0330810546875f, .029296875f, .010986328125f},
      {-.00830078125f, -.0189208984375f, -.0291748046875f, .001708984375f}};
  size_t frames = pcm.size() / channels;
  if (envelope)
    envelope->assign(frames, 0.f);
  float peak = 0;
  for (size_t i = 0; i < frames + 11; i++) {
    size_t index = std::min(frames - 1, i > 5 ? i - 5 : 0);
    float v = 0;
    for (int c = 0; c < channels; c++) {
      float y[4]{};
      const int first = i < frames ? 0 : int(i - frames + 1),
                last = int(std::min<size_t>(12, i + 1));
      for (int j = first; j < last; j++) {
        float x = pcm[(i - j) * channels + c];
        for (int p = 0; p < 4; p++)
          y[p] += x * taps[j][p];
      }
      for (float x : y)
        v = std::max(v, std::abs(x));
      v = std::max(v, std::abs(pcm[index * channels + c]));
    }
    peak = std::max(peak, v);
    if (envelope)
      (*envelope)[index] = std::max((*envelope)[index], v);
  }
  return peak;
}
} // namespace slopfab::audio::meter

namespace slopfab::audio {
SongLevels analyze_song(const std::vector<float>& pcm, int channels, int rate) {
  using namespace meter;
  validate(pcm, channels, rate);
  SongLevels levels;
  levels.lufs = integrated(pcm, channels, rate);
  levels.true_peak_dbtp = db(true_peak(pcm, channels));
  // Broad low/high bands guide small corrections, never a full spectral match.
  auto band = [&](double hz, bool low) {
    double k = std::tan(pi * hz / rate), d = std::sqrt(2.) * k, a = 1 + d + k * k;
    double b = (low ? k * k : 1.) / a;
    return Biquad{b, (low ? 2 : -2) * b, b, 2 * (k * k - 1) / a, (1 - d + k * k) / a};
  };
  auto bass = band(160, true), high = band(std::min(5500., rate * .35), false);
  double energy = 0, lo = 0, hi = 0, side = 0, peak = 0;
  for (size_t i = 0; i < pcm.size(); i += channels) {
    for (int c = 0; c < channels; c++) {
      double v = pcm[i + c], b = bass.step(v, c), h = high.step(v, c);
      peak = std::max(peak, std::abs(v));
      energy += v * v;
      lo += b * b;
      hi += h * h;
    }
    if (channels == 2) {
      double diff = double(pcm[i]) - pcm[i + 1];
      side += diff * diff * .5;
    }
  }
  levels.peak_dbfs = db(peak);
  levels.rms_dbfs = db(std::sqrt(energy / pcm.size()));
  if (energy > 0) {
    levels.bass_fraction = lo / energy;
    levels.treble_fraction = hi / energy;
    levels.side_fraction = side / energy;
  }
  return levels;
}
} // namespace slopfab::audio
