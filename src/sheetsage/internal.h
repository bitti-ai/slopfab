#pragma once
#include "slopfab/sheetsage.h"
#include "../whisper/internal.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slopfab::sheetsage {
using Samples = std::vector<float>;
struct Matrix {
  int rows = 0, cols = 0;
  Samples data;
  Matrix() = default;
  Matrix(int r, int c) : rows(r), cols(c), data(size_t(r) * c) {}
  Matrix(int r, int c, Samples v) : rows(r), cols(c), data(std::move(v)) {
    if (data.size() != size_t(r) * c)
      throw std::invalid_argument("SheetSage2 tensor size mismatch");
  }
  float* operator[](int r) { return data.data() + size_t(r) * cols; }
  const float* operator[](int r) const { return data.data() + size_t(r) * cols; }
};

inline void softmax(float* p, int n) {
  float peak = *std::max_element(p, p + n), sum = 0;
  for (int i = 0; i < n; ++i)
    sum += p[i] = std::exp(p[i] - peak);
  for (int i = 0; i < n; ++i)
    p[i] /= sum;
}

struct Predictions {
  Matrix binary, bar, unit, offset, line, key, chord;
};

struct Network {
  whisper::Backend& backend;
  const SafeTensors& file;
  Samples values(const std::string& name, int count) const;
  Matrix dense(const Matrix& x, const std::string& name, int width, bool bias = true,
               bool gelu = false) const;
  Matrix norm(Matrix x, const std::string& name, float eps = 1e-5f) const;
  Matrix linear(const Matrix&, const Matrix&, const Samples* bias, bool gelu = false) const;
};

std::vector<Matrix> encode(const Network&, const float*, int count, const Options&, double, double);
struct Beat {
  double time;
  int meter, position, unit;
};
struct Note {
  double start, end;
  int midi;
};
std::vector<Beat> beats(const Predictions&);
std::vector<Note> melody(const Matrix&);
Result score(const Predictions&);
} // namespace slopfab::sheetsage
