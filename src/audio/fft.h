#pragma once
#include <array>
#include <cmath>
#include <complex>

namespace slopfab::audio {
// Unitary radix-2 transform. The twiddles are shared across calls of the same size.
template <size_t nfft> void fft(std::array<std::complex<float>, nfft>& a, bool inverse) {
  static_assert(nfft > 1 && (nfft & (nfft - 1)) == 0);
  using Complex = std::complex<float>;
  using Twiddles = std::array<Complex, nfft / 2>;

  const auto twiddles = [](bool reverse) {
    Twiddles table{};
    for (size_t j = 0; j < nfft / 2; ++j) {
      double angle = (reverse ? 2 : -2) * 3.14159265358979323846 * j / nfft;
      table[j] = Complex(float(std::cos(angle)), float(std::sin(angle)));
    }
    return table;
  };
  static const Twiddles forward = twiddles(false), backward = twiddles(true);
  const auto& roots = inverse ? backward : forward;
  const int length = int(a.size());
  for (int i = 1, j = 0; i < length; ++i) {
    int bit = length >> 1;
    for (; j & bit; bit >>= 1)
      j ^= bit;
    j ^= bit;
    if (i < j)
      std::swap(a[i], a[j]);
  }
  for (int len = 2; len <= length; len *= 2) {
    for (int i = 0; i < length; i += len)
      for (int j = 0; j < len / 2; ++j) {
        auto u = a[i + j], v = a[i + j + len / 2] * roots[j * (nfft / len)];
        a[i + j] = u + v;
        a[i + j + len / 2] = u - v;
      }
  }
  for (auto& value : a)
    value /= std::sqrt(float(length));
}

} // namespace slopfab::audio
