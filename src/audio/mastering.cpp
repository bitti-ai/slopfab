#include "meter.h"
#include <array>
#include <deque>

namespace slopfab::audio {
namespace {
using namespace meter;
using Pcm = std::vector<float>;

struct Style {
  MasteringTemplate info;
  double target, hpf, low, presence, high, ratio, attack, release, saturation, width, room;
};

// Low shelf, presence bell and high shelf are in dB. The input analysis below
// adjusts these starting points within narrow bounds to retain each voicing.
// clang-format off
const Style styles[] = {
    {{"universal", "Gentle tonal balance and dynamic control"}, -14, 24, .3, 0, .4, 1.45, 28, 170, 0, 103, 0},
    {{"fire", "Forward low end and clear mids"}, -10, 29, 1.8, 1.4, .15, 2.25, 34, 105, 4, 104, 0},
    {{"clarity", "Bright highs and light expansion"}, -14, 26, -.3, .55, 2, .91, 12, 120, 0, 108, 0},
    {{"tape", "Warm saturation and softened highs"}, -13, 24, 1, .25, -1.3, 1.8, 16, 210, 7, 97, 0},
    {{"natural", "Light compression with minimal tonal change"}, -16, 18, 0, 0, 0, 1.2, 45, 230, 0, 100, 0},
    {{"spatial", "Diffuse ambience and a wider stereo field"}, -15, 28, 0, -.3, 1, 1.3, 30, 200, 0, 126, 8},
    {{"cinematic", "Rich harmonics and broad dynamics"}, -16, 20, 1.4, -.45, .35, 1.35, 48, 270, 9, 115, 0},
    {{"punch", "Transient emphasis with lifted bass and highs"}, -10, 27, 2, -.25, 1.8, 2.5, 42, 85, 3, 109, 0}};
// clang-format on

void range(double value, double low, double high, const char* label) {
  if (!(value >= low && value <= high))
    throw std::invalid_argument(std::string("invalid ") + label + " for song processing");
}

void validate_chain(const MasteringSettings& s, int rate) {
  range(s.gain_db, -60, 36, "gain");
  if (s.hpf_hz)
    range(s.hpf_hz, 5, std::min(2000., rate * .49), "high-pass frequency");
  if (s.eq.size() > 32)
    throw std::invalid_argument("at most 32 EQ bands");
  for (auto& b : s.eq) {
    range(b.hz, 5, rate * .49, "EQ frequency");
    range(b.db, -24, 24, "EQ gain");
    range(b.q, .1, 24, "EQ Q");
  }
  if (s.comp) {
    auto c = *s.comp;
    range(c.threshold_db, -90, 0, "compressor threshold");
    range(c.ratio, .75, 30, "compressor ratio");
    range(c.attack_ms, .1, 500, "compressor attack");
    range(c.release_ms, 1, 3000, "compressor release");
  }
  range(s.saturation_db, 0, 24, "saturation drive");
  range(s.width_percent, 0, 200, "stereo width");
  range(s.reverb_percent, 0, 50, "reverb mix");
  if (s.limiter_dbtp)
    range(*s.limiter_dbtp, -24, 0, "limiter ceiling");
  if (s.target_lufs)
    range(*s.target_lufs, -36, -5, "LUFS target");
}

Biquad equalizer(const EqBand& band, int rate) {
  // Audio EQ Cookbook peaking filter and shelves with unity shelf slope.
  const double a = std::pow(10., band.db / 40), w = 2 * pi * band.hz / rate;
  const double c = std::cos(w), s = std::sin(w);
  if (band.shape == EqShape::Bell) {
    double alpha = s / (2 * band.q), d = 1 + alpha / a;
    return {(1 + alpha * a) / d, -2 * c / d, (1 - alpha * a) / d, -2 * c / d, (1 - alpha / a) / d};
  }
  double sign = band.shape == EqShape::LowShelf ? 1. : -1.;
  double m = a - 1, p = a + 1, b = std::sqrt(2 * a) * s, d = p + sign * m * c + b;
  return {a * (p - sign * m * c + b) / d, 2 * a * (sign * m - p * c) / d,
          a * (p - sign * m * c - b) / d, -2 * (sign * m + p * c) / d, (p + sign * m * c - b) / d};
}

void shape(Pcm& pcm, int channels, int rate, const MasteringSettings& settings) {
  std::vector<Biquad> filters;
  if (settings.hpf_hz) {
    double k = std::tan(pi * settings.hpf_hz / rate), d = std::sqrt(2.) * k, a = 1 + d + k * k;
    filters.push_back({1 / a, -2 / a, 1 / a, 2 * (k * k - 1) / a, (1 - d + k * k) / a});
  }
  for (auto& b : settings.eq)
    if (b.db)
      filters.push_back(equalizer(b, rate));
  if (filters.empty() && !settings.gain_db)
    return;
  double gain = amplitude(settings.gain_db);
  for (size_t i = 0; i < pcm.size(); i += channels)
    for (int c = 0; c < channels; c++) {
      double v = pcm[i + c] * gain;
      for (auto& filter : filters)
        v = filter.step(v, c);
      pcm[i + c] = float(v);
    }
}

void compress(Pcm& pcm, int channels, int rate, const Compressor& comp) {
  // One sidechain for both channels preserves the stereo image. Smooth the
  // gain in dB, with a 6 dB soft knee and a short RMS detector.
  double detector = std::exp(-1. / (.005 * rate)), energy = 0, gain = 0;
  double attack = std::exp(-1000. / (rate * comp.attack_ms)),
         release = std::exp(-1000. / (rate * comp.release_ms));
  double slope = 1 / comp.ratio - 1;
  for (size_t i = 0; i < pcm.size(); i += channels) {
    double x = std::max(std::abs(pcm[i]), std::abs(pcm[i + channels - 1]));
    energy = detector * energy + (1 - detector) * x * x;
    double over = 10 * std::log10(std::max(energy, 1e-20)) - comp.threshold_db;
    double knee = over <= -3 ? 0 : over >= 3 ? over : (over + 3) * (over + 3) / 12;
    double target = slope * knee;
    double coeff = std::abs(target) > std::abs(gain) ? attack : release;
    gain = coeff * gain + (1 - coeff) * target;
    float g = float(amplitude(gain));
    for (int c = 0; c < channels; c++)
      pcm[i + c] *= g;
  }
}

// Interpolate half samples, shape at twice the source rate, then low-pass the
// nonlinear residual only. Centered FIR passes preserve length and alignment.
void saturate(Pcm& pcm, int channels, double drive) {
  constexpr int radius = 8;
  std::array<double, 2 * radius> taps{};
  double norm = 0;
  for (int j = 0; j < 2 * radius; j++) {
    double x = j - radius + .5, angle = pi * x / radius;
    norm += taps[j] =
        std::sin(pi * x) / (pi * x) * (.42 + .5 * std::cos(angle) + .08 * std::cos(2 * angle));
  }
  for (auto& t : taps)
    t /= norm;
  const double k = amplitude(drive) - 1;
  if (k < 1e-6)
    return;
  auto residual = [&](double v) {
    return std::tanh(k * v) / k - v;
  };
  int frames = int(pcm.size() / channels);
  Pcm half(frames + 2 * radius);
  for (int c = 0; c < channels; c++) {
    for (int i = -radius; i < frames + radius; i++) {
      double v = 0;
      for (int j = 0; j < 2 * radius; j++) {
        int f = i + j - radius + 1;
        if (f >= 0 && f < frames)
          v += pcm[f * channels + c] * taps[j];
      }
      half[i + radius] = float(residual(v));
    }
    for (int i = 0; i < frames; i++) {
      auto& v = pcm[i * channels + c];
      double r = residual(v);
      for (int j = 0; j < 2 * radius; j++)
        r += half[i + j] * taps[j];
      v = float(v + .5 * r);
    }
  }
}

void ambience(Pcm& pcm, int channels, int rate, double wet) {
  // Four decorrelated feedback delays, damped on every trip through a
  // lossless Householder mixing matrix. Keep the original song boundaries.
  std::array<std::vector<double>, 4> delay;
  constexpr double times[] = {.0297, .0371, .0411, .0437};
  double damp[4]{}, feedback[4]{};
  const double smoothing = std::exp(-2 * pi * 4800 / rate);
  for (int j = 0; j < 4; j++) {
    delay[j].resize(size_t(std::round(rate * times[j])));
    feedback[j] = std::pow(.001, times[j] / 1.25);
  }
  for (size_t i = 0, f = 0; i < pcm.size(); i += channels, ++f) {
    double l = pcm[i], r = pcm[i + channels - 1], sum = 0;
    for (int j = 0; j < 4; j++) {
      double y = delay[j][f % delay[j].size()];
      sum += damp[j] = smoothing * damp[j] + (1 - smoothing) * y;
    }
    for (int j = 0; j < 4; j++)
      delay[j][f % delay[j].size()] = .5 * (j % 2 ? r : l) + feedback[j] * (damp[j] - .5 * sum);
    pcm[i] = float((1 - wet) * l + wet * (damp[0] + damp[1]));
    if (channels == 2)
      pcm[i + 1] = float((1 - wet) * r + wet * (damp[2] + damp[3]));
  }
}

void stereo(Pcm& pcm, double width) {
  for (size_t i = 0; i < pcm.size(); i += 2) {
    double mid = (double(pcm[i]) + pcm[i + 1]) * .5,
           side = (double(pcm[i]) - pcm[i + 1]) * .5 * width;
    pcm[i] = float(mid + side);
    pcm[i + 1] = float(mid - side);
  }
}

// Compute the trailing peak once for all normalization passes. A moving
// average of future gains then gives a smooth 5 ms attack. Every gain in
// that average already accounts for the current peak, including at EOF.
void hold_peaks(Pcm& peaks, size_t look) {
  std::deque<std::pair<size_t, float>> queue;
  for (size_t i = 0; i < peaks.size(); i++) {
    while (!queue.empty() && queue.front().first + look < i)
      queue.pop_front();
    while (!queue.empty() && queue.back().second <= peaks[i])
      queue.pop_back();
    queue.emplace_back(i, peaks[i]);
    peaks[i] = queue.front().second;
  }
}

double render(const Pcm& source, Pcm& output, int channels, int rate, const Pcm& peaks, size_t look,
              double gain, double ceiling) {
  double scale = amplitude(gain);
  if (peaks.empty()) {
    for (size_t i = 0; i < source.size(); i++)
      output[i] = float(source[i] * scale);
    return 0;
  }
  double release = std::exp(-1. / (.090 * rate)), envelope = 1, sum = 0, lowest = 1;
  std::vector<double> window(look + 1);
  for (size_t i = 0; i < peaks.size() + look; i++) {
    double peak = peaks[std::min(i, peaks.size() - 1)] * scale;
    double required = peak > ceiling ? ceiling / peak : 1;
    envelope = std::min(required, 1 - release * (1 - envelope));
    auto& old = window[i % window.size()];
    sum += envelope - old;
    old = envelope;
    if (i < look)
      continue;
    double g = sum / window.size();
    lowest = std::min(lowest, g);
    for (int c = 0; c < channels; c++) {
      auto index = (i - look) * channels + c;
      output[index] = float(source[index] * scale * g);
    }
  }
  return -db(lowest);
}
} // namespace

const std::vector<MasteringTemplate>& mastering_templates() {
  static const auto list = []() {
    std::vector<MasteringTemplate> result;
    for (const auto& style : styles)
      result.push_back(style.info);
    return result;
  }();
  return list;
}

MasteringSettings mastering_settings(const std::string& name, const SongLevels& input, int rate) {
  MasteringSettings s;
  if (name == "none")
    return s;
  auto it = std::find_if(std::begin(styles), std::end(styles), [&](const Style& style) {
    return name == style.info.name;
  });
  if (it == std::end(styles))
    throw std::invalid_argument("unknown mastering template: " + name);
  auto& v = *it;
  double level = input.lufs.value_or(-18);
  double crest = std::isfinite(input.peak_dbfs) ? input.peak_dbfs - level : 12;
  double dynamic = std::clamp((crest - 5) / 9, .2, 1.);
  // Avoid pushing already-prominent bands or widening a side-heavy mix.
  double bass = std::clamp((.28 - input.bass_fraction) * 4., -1.25, 1.);
  double air = std::clamp((.055 - input.treble_fraction) * 12., -1.25, .65);
  if (name == "natural") {
    bass *= .2;
    air *= .2;
  }
  s.hpf_hz = v.hpf;
  s.eq = {{105, v.low + bass, 1, EqShape::LowShelf},
          {std::min(2400., rate * .25), v.presence, .8, EqShape::Bell},
          {std::min(7800., rate * .36), v.high + air, 1, EqShape::HighShelf}};
  s.comp = Compressor{std::clamp(level - 4., -75., -4.), 1 + (v.ratio - 1) * dynamic, v.attack,
                      v.release};
  s.saturation_db = v.saturation * std::clamp(.65 + .35 * dynamic, .65, 1.);
  s.width_percent = 100 + (v.width - 100) * std::clamp((.5 - input.side_fraction) * 3, 0., 1.);
  s.reverb_percent = v.room;
  s.limiter_dbtp = -1.;
  s.target_lufs = v.target;
  return s;
}

MasteringResult process_song(Pcm& pcm, int channels, int rate, const MasteringSettings& s,
                             const SongProgress& progress) {
  validate(pcm, channels, rate);
  validate_chain(s, rate);
  auto stage = [&](const char* name) {
    if (progress)
      progress(name);
  };
  stage("eq");
  shape(pcm, channels, rate, s);
  if (s.comp) {
    stage("dynamics");
    compress(pcm, channels, rate, *s.comp);
  }
  if (s.saturation_db) {
    stage("saturation");
    saturate(pcm, channels, s.saturation_db);
  }
  if (s.reverb_percent)
    ambience(pcm, channels, rate, s.reverb_percent / 100);
  if (channels == 2 && s.width_percent != 100)
    stereo(pcm, s.width_percent / 100);
  MasteringResult result;
  if (s.limiter_dbtp || s.target_lufs) {
    stage("loudness");
    auto level = s.target_lufs ? integrated(pcm, channels, rate) : std::nullopt;
    const size_t look = size_t(rate * .005);
    Pcm peaks;
    // Leave a small margin for differences between true-peak interpolators
    // and for quantization when the processed mix is exported as integer PCM.
    constexpr double guard_db = .3;
    double ceiling = amplitude(s.limiter_dbtp.value_or(0) - guard_db);
    if (s.limiter_dbtp) {
      true_peak(pcm, channels, &peaks);
      hold_peaks(peaks, look);
    }
    double gain = level ? *s.target_lufs - *level : 0;
    double best_error = std::numeric_limits<double>::infinity(), best_gain = gain;
    Pcm source = pcm;
    for (int pass = 0; pass < 6; pass++) {
      stage("limiter");
      result.limiter_reduction_db = render(source, pcm, channels, rate, peaks, look, gain, ceiling);
      result.loudness_gain_db = gain;
      if (!level)
        break;
      auto measured = integrated(pcm, channels, rate);
      if (!measured)
        break;
      double error = *s.target_lufs - *measured;
      if (std::abs(error) >= best_error - .005)
        break;
      best_error = std::abs(error);
      best_gain = gain;
      if (best_error < .06 || result.limiter_reduction_db > 12)
        break;
      gain += std::clamp(error, -3., 3.);
    }
    if (result.loudness_gain_db != best_gain) {
      result.loudness_gain_db = best_gain;
      result.limiter_reduction_db =
          render(source, pcm, channels, rate, peaks, look, best_gain, ceiling);
    }
  }
  stage("measure");
  result.output = analyze_song(pcm, channels, rate);
  // Recheck the interpolated waveform after time-varying gain. If it moved
  // above the ceiling, trim the whole song instead of hard clipping samples.
  if (s.limiter_dbtp && result.output.true_peak_dbtp > *s.limiter_dbtp) {
    double trim = result.output.true_peak_dbtp - *s.limiter_dbtp + .001;
    double scale = amplitude(-trim);
    for (auto& x : pcm)
      x = float(x * scale);
    result.limiter_reduction_db += trim;
    result.output = analyze_song(pcm, channels, rate);
  }
  result.target_met =
      s.target_lufs && result.output.lufs && std::abs(*result.output.lufs - *s.target_lufs) <= .2;
  return result;
}
} // namespace slopfab::audio
