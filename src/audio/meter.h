#pragma once
#include "slopfab/audio/mastering.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slopfab::audio::meter {
constexpr double pi = 3.14159265358979323846;

inline double db(double x) {
  return x > 0 ? 20 * std::log10(x) : -std::numeric_limits<double>::infinity();
}

inline double amplitude(double db) {
  return std::pow(10., db / 20);
}

// Transposed direct form II. Each channel has independent delay state.
struct Biquad {
  double b0, b1, b2, a1, a2;
  double s1[2]{}, s2[2]{};

  double step(double x, int c) {
    double y = b0 * x + s1[c];
    s1[c] = b1 * x - a1 * y + s2[c];
    s2[c] = b2 * x - a2 * y;
    return y;
  }
};

void validate(const std::vector<float>& pcm, int channels, int rate);
std::optional<double> integrated(const std::vector<float>& pcm, int channels, int rate);
double true_peak(const std::vector<float>& pcm, int channels,
                 std::vector<float>* envelope = nullptr);
} // namespace slopfab::audio::meter
