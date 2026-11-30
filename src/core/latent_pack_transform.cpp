#include "latent_pack_transform.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "latent_pack_parallel.h"

namespace slopfab::latent_pack {
namespace {

constexpr int kMaxBlock = 12;
constexpr int kGroups = 4;      // band groups, each with its own channel rotation
constexpr int kGainRange = 24;  // block gain limits, in quarter octaves
constexpr int kGainClasses = 2; // scale classes per gain step
constexpr int kRotationScale = 127;
constexpr int kEnergySlots = 16; // partial sums, independent of the thread count
constexpr double kPi = 3.14159265358979323846;

[[noreturn]] void corrupt(const char* what) {
  throw std::runtime_error(std::string("latent pack: ") + what);
}

int block_size(int n) {
  for (int d = std::min(n, kMaxBlock); d > 1; --d)
    if (n % d == 0)
      return d;
  return 1;
}

// Orthonormal DCT-II, row k holding basis function k.
std::vector<double> dct_matrix(int n) {
  std::vector<double> d(size_t(n) * n);
  for (int k = 0; k < n; ++k)
    for (int i = 0; i < n; ++i)
      d[size_t(k) * n + i] = std::sqrt((k ? 2.0 : 1.0) / n) * std::cos(kPi * (i + 0.5) * k / n);
  return d;
}

// Bands sorted by radial frequency and cut into equal groups. Integer keys keep
// the assignment identical on every platform.
std::vector<int> band_groups(int bh, int bw, int groups) {
  const int bands = bh * bw;
  std::vector<int> order(bands), group(bands, 0);
  std::iota(order.begin(), order.end(), 0);
  auto key = [&](int band) {
    const int64_t i = int64_t(band / bw) * bw, j = int64_t(band % bw) * bh;
    return i * i + j * j;
  };
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return key(a) < key(b);
  });
  for (int r = 0; r < bands; ++r)
    group[order[r]] = std::min(groups - 1, r * groups / bands);
  return group;
}

// In-place Gauss-Jordan inverse with partial pivoting.
bool invert(std::vector<double>& a, int n) {
  std::vector<double> inv(size_t(n) * n, 0.0);
  for (int i = 0; i < n; ++i)
    inv[size_t(i) * n + i] = 1;
  for (int col = 0; col < n; ++col) {
    int pivot = col;
    for (int r = col + 1; r < n; ++r)
      if (std::fabs(a[size_t(r) * n + col]) > std::fabs(a[size_t(pivot) * n + col]))
        pivot = r;
    const double p = a[size_t(pivot) * n + col];
    if (!(std::fabs(p) > 1e-9))
      return false;
    for (int c = 0; c < n; ++c) {
      std::swap(a[size_t(pivot) * n + c], a[size_t(col) * n + c]);
      std::swap(inv[size_t(pivot) * n + c], inv[size_t(col) * n + c]);
    }
    for (int c = 0; c < n; ++c) {
      a[size_t(col) * n + c] /= p;
      inv[size_t(col) * n + c] /= p;
    }
    for (int r = 0; r < n; ++r) {
      const double f = a[size_t(r) * n + col];
      if (r == col || f == 0)
        continue;
      for (int c = 0; c < n; ++c) {
        a[size_t(r) * n + c] -= f * a[size_t(col) * n + c];
        inv[size_t(r) * n + c] -= f * inv[size_t(col) * n + c];
      }
    }
  }
  a = std::move(inv);
  return true;
}

// Cyclic Jacobi. Returns eigenvectors as rows, largest eigenvalue first.
std::vector<double> eigenvectors(std::vector<double> a, int n) {
  std::vector<double> v(size_t(n) * n, 0.0);
  for (int i = 0; i < n; ++i)
    v[size_t(i) * n + i] = 1;
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0, diagonal = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        (i == j ? diagonal : off) += a[size_t(i) * n + j] * a[size_t(i) * n + j];
    if (off <= 1e-22 * diagonal)
      break;
    for (int p = 0; p < n - 1; ++p)
      for (int q = p + 1; q < n; ++q) {
        const double apq = a[size_t(p) * n + q];
        if (apq == 0)
          continue;
        const double theta = (a[size_t(q) * n + q] - a[size_t(p) * n + p]) / (2 * apq);
        const double t =
            (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
        const double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < n; ++k) {
          const double akp = a[size_t(k) * n + p], akq = a[size_t(k) * n + q];
          a[size_t(k) * n + p] = c * akp - s * akq;
          a[size_t(k) * n + q] = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          const double apk = a[size_t(p) * n + k], aqk = a[size_t(q) * n + k];
          a[size_t(p) * n + k] = c * apk - s * aqk;
          a[size_t(q) * n + k] = s * apk + c * aqk;
        }
        for (int k = 0; k < n; ++k) {
          const double vpk = v[size_t(p) * n + k], vqk = v[size_t(q) * n + k];
          v[size_t(p) * n + k] = c * vpk - s * vqk;
          v[size_t(q) * n + k] = s * vpk + c * vqk;
        }
      }
  }
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
    return a[size_t(x) * n + x] > a[size_t(y) * n + y];
  });
  std::vector<double> rows(size_t(n) * n);
  for (int r = 0; r < n; ++r)
    std::copy_n(&v[size_t(order[r]) * n], n, &rows[size_t(r) * n]);
  return rows;
}

// Everything both directions derive from the shape and weights.
struct Plan {
  SegmentShape s;
  int bh = 1, bw = 1, blocks = 0, bands = 0;
  size_t frame_values = 0; // coefficients per frame: blocks * bands * channels
  std::vector<double> dh, dw, dt, weight, unweight, position;

  Plan(const SegmentShape& shape, const Weights& weights, int block_h, int block_w)
      : s(shape), bh(block_h), bw(block_w) {
    if (s.units < 0 || s.frames <= 0 || s.channels <= 0 || s.height <= 0 || s.width <= 0)
      corrupt("invalid segment shape");
    if (bh <= 0 || bw <= 0 || bh > 64 || bw > 64 || s.height % bh || s.width % bw)
      corrupt("invalid block size");
    blocks = (s.height / bh) * (s.width / bw);
    bands = bh * bw;
    frame_values = size_t(blocks) * bands * s.channels;
    dh = dct_matrix(bh);
    dw = dct_matrix(bw);
    dt = dct_matrix(s.frames);
    const size_t square = size_t(s.channels) * s.channels;
    if (weights.channel.empty()) {
      weight.assign(square, 0.0);
      for (int c = 0; c < s.channels; ++c)
        weight[size_t(c) * s.channels + c] = 1;
    } else {
      if (weights.channel.size() != square)
        corrupt("channel weights do not match the latent channels");
      weight = weights.channel;
    }
    unweight = weight;
    if (!invert(unweight, s.channels))
      corrupt("singular channel weights");
    position.assign(s.frames, 1.0);
    if (!weights.position.empty()) {
      if (int(weights.position.size()) < s.frames)
        corrupt("position weights do not cover the unit");
      for (int l = 0; l < s.frames; ++l) {
        position[l] = weights.position[l];
        if (!(position[l] > 0) || !std::isfinite(position[l]))
          corrupt("invalid position weight");
      }
    }
  }

  // One unit: [frames][channels][height][width] -> [frames][blocks][bands][channels].
  void forward(const float* x, const float* mean, float* out) const {
    const int C = s.channels, H = s.height, W = s.width, L = s.frames;
    const size_t area = size_t(H) * W;
    std::vector<double> weighted(size_t(C) * area), spatial(size_t(L) * frame_values);
    std::vector<double> block(bands), rows(bands);
    for (int l = 0; l < L; ++l) {
      std::fill(weighted.begin(), weighted.end(), 0.0);
      for (int d = 0; d < C; ++d) {
        const float* source = x + (size_t(l) * C + d) * area;
        for (int c = 0; c < C; ++c) {
          const double w = weight[size_t(c) * C + d] * position[l];
          double* target = &weighted[size_t(c) * area];
          for (size_t i = 0; i < area; ++i)
            target[i] += w * (double(source[i]) - mean[d]);
        }
      }
      for (int c = 0; c < C; ++c)
        for (int by = 0; by < H / bh; ++by)
          for (int bx = 0; bx < W / bw; ++bx) {
            const double* plane = &weighted[size_t(c) * area];
            for (int u = 0; u < bh; ++u)
              for (int v = 0; v < bw; ++v) {
                double sum = 0;
                for (int j = 0; j < bw; ++j)
                  sum += dw[size_t(v) * bw + j] * plane[size_t(by * bh + u) * W + bx * bw + j];
                rows[size_t(u) * bw + v] = sum;
              }
            for (int u = 0; u < bh; ++u)
              for (int v = 0; v < bw; ++v) {
                double sum = 0;
                for (int i = 0; i < bh; ++i)
                  sum += dh[size_t(u) * bh + i] * rows[size_t(i) * bw + v];
                block[size_t(u) * bw + v] = sum;
              }
            const size_t b = size_t(by) * (W / bw) + bx;
            double* target = &spatial[size_t(l) * frame_values + b * bands * C + c];
            for (int k = 0; k < bands; ++k)
              target[size_t(k) * C] = block[k];
          }
    }
    for (int t = 0; t < L; ++t)
      for (size_t i = 0; i < frame_values; ++i) {
        double sum = 0;
        for (int l = 0; l < L; ++l)
          sum += dt[size_t(t) * L + l] * spatial[size_t(l) * frame_values + i];
        out[size_t(t) * frame_values + i] = float(sum);
      }
  }

  void inverse(const float* in, const float* mean, float* x) const {
    const int C = s.channels, H = s.height, W = s.width, L = s.frames;
    const size_t area = size_t(H) * W;
    std::vector<double> spatial(size_t(L) * frame_values), weighted(size_t(C) * area);
    std::vector<double> block(bands), rows(bands), pixel(area);
    for (int l = 0; l < L; ++l)
      for (size_t i = 0; i < frame_values; ++i) {
        double sum = 0;
        for (int t = 0; t < L; ++t)
          sum += dt[size_t(t) * L + l] * double(in[size_t(t) * frame_values + i]);
        spatial[size_t(l) * frame_values + i] = sum;
      }
    for (int l = 0; l < L; ++l) {
      for (int c = 0; c < C; ++c)
        for (int by = 0; by < H / bh; ++by)
          for (int bx = 0; bx < W / bw; ++bx) {
            const size_t b = size_t(by) * (W / bw) + bx;
            const double* source = &spatial[size_t(l) * frame_values + b * bands * C + c];
            for (int k = 0; k < bands; ++k)
              block[k] = source[size_t(k) * C];
            for (int i = 0; i < bh; ++i)
              for (int v = 0; v < bw; ++v) {
                double sum = 0;
                for (int u = 0; u < bh; ++u)
                  sum += dh[size_t(u) * bh + i] * block[size_t(u) * bw + v];
                rows[size_t(i) * bw + v] = sum;
              }
            double* plane = &weighted[size_t(c) * area];
            for (int i = 0; i < bh; ++i)
              for (int j = 0; j < bw; ++j) {
                double sum = 0;
                for (int v = 0; v < bw; ++v)
                  sum += dw[size_t(v) * bw + j] * rows[size_t(i) * bw + v];
                plane[size_t(by * bh + i) * W + bx * bw + j] = sum;
              }
          }
      for (int c = 0; c < C; ++c) {
        std::fill(pixel.begin(), pixel.end(), 0.0);
        for (int d = 0; d < C; ++d) {
          const double w = unweight[size_t(c) * C + d] / position[l];
          const double* source = &weighted[size_t(d) * area];
          for (size_t i = 0; i < area; ++i)
            pixel[i] += w * source[i];
        }
        float* target = x + (size_t(l) * C + c) * area;
        for (size_t i = 0; i < area; ++i)
          target[i] = float(pixel[i] + mean[c]);
      }
    }
  }
};

// Applies one C x C matrix per (frame, band group) to every coefficient vector.
void rotate(const Plan& p, const std::vector<int>& group, const std::vector<double>& matrices,
            int groups, float* coefficients) {
  const int C = p.s.channels;
  parallel_for(p.s.units, [&](int m) {
    std::vector<double> v(C);
    for (int l = 0; l < p.s.frames; ++l)
      for (int b = 0; b < p.blocks; ++b)
        for (int k = 0; k < p.bands; ++k) {
          float* x = coefficients + ((size_t(m) * p.s.frames + l) * p.blocks + b) * p.bands * C +
                     size_t(k) * C;
          const double* u = &matrices[(size_t(l) * groups + group[k]) * C * C];
          for (int c = 0; c < C; ++c) {
            double sum = 0;
            for (int d = 0; d < C; ++d)
              sum += u[size_t(c) * C + d] * double(x[d]);
            v[c] = sum;
          }
          for (int c = 0; c < C; ++c)
            x[c] = float(v[c]);
        }
  });
}

// Per (frame, band group) rotation onto the principal axes of the channels,
// rounded to int8. Empty when a rotation is not worthwhile or not invertible.
std::vector<int8_t> fit_rotations(const Plan& p, const std::vector<int>& group,
                                  const float* coefficients) {
  const int C = p.s.channels, L = p.s.frames;
  if (C < 2 || int64_t(p.s.units) * p.blocks < 4 * int64_t(C))
    return {};
  const size_t per_unit = size_t(L) * kGroups * C * C;
  std::vector<double> partial(size_t(p.s.units) * per_unit, 0.0);
  parallel_for(p.s.units, [&](int m) {
    double* cov = &partial[size_t(m) * per_unit];
    for (int l = 0; l < L; ++l)
      for (int b = 0; b < p.blocks; ++b)
        for (int k = 0; k < p.bands; ++k) {
          const float* x =
              coefficients + ((size_t(m) * L + l) * p.blocks + b) * p.bands * C + size_t(k) * C;
          double* target = &cov[(size_t(l) * kGroups + group[k]) * C * C];
          for (int c = 0; c < C; ++c) {
            const double xc = x[c];
            for (int d = c; d < C; ++d)
              target[size_t(c) * C + d] += xc * double(x[d]);
          }
        }
  });
  // Summed in unit order, so the result does not depend on the thread count.
  std::vector<double> cov(per_unit, 0.0);
  for (int m = 0; m < p.s.units; ++m)
    for (size_t i = 0; i < per_unit; ++i)
      cov[i] += partial[size_t(m) * per_unit + i];
  std::vector<int8_t> rotations(per_unit);
  for (int i = 0; i < L * kGroups; ++i) {
    std::vector<double> a(&cov[size_t(i) * C * C], &cov[size_t(i + 1) * C * C]);
    double trace = 0;
    for (int c = 0; c < C; ++c) {
      trace += a[size_t(c) * C + c];
      for (int d = c + 1; d < C; ++d)
        a[size_t(d) * C + c] = a[size_t(c) * C + d];
    }
    for (int c = 0; c < C; ++c)
      a[size_t(c) * C + c] += 1e-9 * trace + 1e-30;
    const auto rows = eigenvectors(std::move(a), C);
    std::vector<double> rounded(size_t(C) * C);
    for (size_t j = 0; j < rounded.size(); ++j) {
      rotations[size_t(i) * C * C + j] = int8_t(std::lround(rows[j] * kRotationScale));
      rounded[j] = double(rotations[size_t(i) * C * C + j]) / kRotationScale;
    }
    if (!invert(rounded, C))
      return {};
  }
  return rotations;
}

std::vector<double> rotation_matrices(const std::vector<int8_t>& rotations, int n, bool inverse) {
  std::vector<double> matrices(rotations.size());
  for (size_t i = 0; i < rotations.size(); ++i)
    matrices[i] = double(rotations[i]) / kRotationScale;
  if (inverse)
    for (size_t at = 0; at < matrices.size(); at += size_t(n) * n) {
      std::vector<double> one(&matrices[at], &matrices[at] + size_t(n) * n);
      if (!invert(one, n))
        corrupt("singular channel rotation");
      std::copy(one.begin(), one.end(), &matrices[at]);
    }
  return matrices;
}

int clamp_class(int cls) {
  return std::min(kClasses - 1, std::max(0, cls));
}

// Scale classes are predicted from the band to the left, else the band above,
// else the first band of the previous channel.
int predicted_class(const std::vector<uint8_t>& base, int bw, int bands, size_t index) {
  const int k = int(index % bands);
  if (k % bw)
    return base[index - 1];
  if (k)
    return base[index - bw];
  return index >= size_t(bands) ? base[index - bands] : 64;
}

} // namespace

double quality_step(double db) {
  return 0.085 * std::pow(2.0, (45.0 - db) / 6.0206);
}

bool encode_transform_segment(const float* values, const SegmentShape& shape, double step,
                              const Weights& weights, std::vector<uint8_t>& out) {
  if (!(step > 0) || !std::isfinite(step))
    throw std::invalid_argument("latent pack: step must be positive");
  const Plan p(shape, weights, block_size(shape.height), block_size(shape.width));
  const int C = shape.channels, L = shape.frames, M = shape.units;
  const size_t count = shape.values(), area = size_t(shape.height) * shape.width;
  if (!count)
    throw std::invalid_argument("latent pack: empty segment");

  std::vector<double> sums(C, 0.0);
  for (int m = 0; m < M; ++m)
    for (int l = 0; l < L; ++l)
      for (int c = 0; c < C; ++c) {
        const float* plane = values + ((size_t(m) * L + l) * C + c) * area;
        double sum = 0;
        for (size_t i = 0; i < area; ++i)
          sum += plane[i];
        sums[c] += sum;
      }
  std::vector<float> mean(C);
  for (int c = 0; c < C; ++c) {
    mean[c] = float(sums[c] / (double(M) * L * double(area)));
    if (!std::isfinite(mean[c]))
      return false;
  }

  const size_t unit = size_t(L) * p.frame_values;
  std::vector<float> coefficients(count);
  parallel_for(M, [&](int m) {
    p.forward(values + size_t(m) * shape.unit_values(), mean.data(),
              &coefficients[size_t(m) * unit]);
  });
  const std::vector<int> group = band_groups(p.bh, p.bw, kGroups);
  const std::vector<int8_t> rotations = fit_rotations(p, group, coefficients.data());
  if (!rotations.empty())
    rotate(p, group, rotation_matrices(rotations, C, false), kGroups, coefficients.data());

  // Quantise, and sum the energy of every (frame, band, channel) for its static
  // scale class. Units are dealt to a fixed number of slots whose sums are added
  // in order, so the classes do not depend on the thread count.
  std::vector<int32_t> q(count);
  const double limit = double(1 << 30);
  const size_t contexts = size_t(L) * p.bands * C;
  const int slots = std::min(M, kEnergySlots);
  std::vector<double> partial(size_t(slots) * contexts, 0.0);
  std::atomic<bool> unquantisable{false};
  parallel_for(slots, [&](int slot) {
    double* sum = &partial[size_t(slot) * contexts];
    for (int m = slot; m < M; m += slots) {
      const float* x = &coefficients[size_t(m) * unit];
      int32_t* target = &q[size_t(m) * unit];
      for (size_t i = 0; i < unit; ++i) {
        const double scaled = double(x[i]) / step;
        if (!(std::fabs(scaled) < limit)) {
          unquantisable = true;
          return;
        }
        target[i] = int32_t(std::lround(scaled));
      }
      for (int l = 0; l < L; ++l)
        for (int b = 0; b < p.blocks; ++b) {
          const int32_t* v = target + (size_t(l) * p.blocks + b) * p.bands * C;
          double* e = sum + size_t(l) * p.bands * C;
          for (size_t i = 0; i < size_t(p.bands) * C; ++i)
            e[i] += double(v[i]) * v[i];
        }
    }
  });
  if (unquantisable)
    return false;
  coefficients = {};
  std::vector<double> energy(contexts, 0.0);
  for (int slot = 0; slot < slots; ++slot)
    for (size_t i = 0; i < contexts; ++i)
      energy[i] += partial[size_t(slot) * contexts + i];
  std::vector<uint8_t> base(contexts);
  for (size_t i = 0; i < contexts; ++i)
    base[i] = uint8_t(rms_class(std::sqrt(energy[i] / (double(M) * p.blocks))));
  // ... adjusted by a gain per (unit, frame, block), chosen by coded size.
  const size_t block_values = size_t(p.bands) * C;
  std::vector<int32_t> gains(size_t(M) * L * p.blocks);
  std::vector<uint8_t> classes(count);
  parallel_for(M, [&](int m) {
    for (int l = 0; l < L; ++l) {
      const uint8_t* k0 = &base[size_t(l) * block_values];
      for (int b = 0; b < p.blocks; ++b) {
        const size_t at = ((size_t(m) * L + l) * p.blocks + b) * block_values;
        const int32_t* x = &q[at];
        double ratio = 0;
        for (size_t i = 0; i < block_values; ++i) {
          const double reference = std::max(class_rms(k0[i]), 0.25);
          ratio += double(x[i]) * x[i] / (reference * reference);
        }
        auto cost = [&](int gain) {
          double bits = 0;
          for (size_t i = 0; i < block_values; ++i)
            bits += integer_cost(x[i], clamp_class(k0[i] + kGainClasses * gain));
          return bits;
        };
        int best = int(std::lround(std::log2(std::sqrt(ratio / double(block_values)) + 1e-6) * 4));
        best = std::min(kGainRange, std::max(-kGainRange, best));
        double best_cost = cost(best);
        for (int direction : {-1, 1})
          for (int g = best + direction; g >= -kGainRange && g <= kGainRange; g += direction) {
            const double bits = cost(g);
            if (bits >= best_cost)
              break;
            best = g;
            best_cost = bits;
          }
        if (best != 0 && cost(0) <= best_cost)
          best = 0;
        gains[(size_t(m) * L + l) * p.blocks + b] = best;
        for (size_t i = 0; i < block_values; ++i)
          classes[at + i] = uint8_t(clamp_class(k0[i] + kGainClasses * best));
      }
    }
  });

  ByteWriter w(out);
  w.u8(uint8_t(p.bh));
  w.u8(uint8_t(p.bw));
  w.u8(uint8_t(rotations.empty() ? 0 : kGroups));
  w.f64(step);
  for (int c = 0; c < C; ++c)
    w.f32(mean[c]);
  w.bytes(rotations.data(), rotations.size());
  // base is indexed [frame][band][channel]; predict along bands within a channel.
  std::vector<int32_t> deltas(contexts);
  std::vector<uint8_t> by_channel(contexts);
  for (int l = 0; l < L; ++l)
    for (int c = 0; c < C; ++c)
      for (int k = 0; k < p.bands; ++k)
        by_channel[(size_t(l) * C + c) * p.bands + k] = base[(size_t(l) * p.bands + k) * C + c];
  for (size_t i = 0; i < contexts; ++i)
    deltas[i] = int32_t(by_channel[i]) - predicted_class(by_channel, p.bw, p.bands, i);
  encode_integers(deltas, rms_class(2.5), out);
  encode_integers(gains, rms_class(3.0), out);
  encode_integers(q.data(), classes.data(), count, out);
  return true;
}

void decode_transform_segment(ByteReader& in, const SegmentShape& shape, const Weights& weights,
                              float* values) {
  const int bh = in.u8(), bw = in.u8(), groups = in.u8();
  const double step = in.f64();
  if (!(step > 0) || !std::isfinite(step))
    corrupt("invalid quantiser step");
  if (groups > 16)
    corrupt("invalid rotation count");
  const Plan p(shape, weights, bh, bw);
  const int C = shape.channels, L = shape.frames, M = shape.units;
  const size_t count = shape.values();
  std::vector<float> mean(C);
  for (int c = 0; c < C; ++c) {
    mean[c] = in.f32();
    if (!std::isfinite(mean[c]))
      corrupt("invalid channel mean");
  }
  const size_t rotation_bytes = size_t(L) * groups * C * C;
  const uint8_t* rotation_data = in.bytes(rotation_bytes);
  const std::vector<int8_t> rotations(reinterpret_cast<const int8_t*>(rotation_data),
                                      reinterpret_cast<const int8_t*>(rotation_data) +
                                          rotation_bytes);

  const size_t contexts = size_t(L) * p.bands * C;
  const std::vector<int32_t> deltas = decode_integers(in, rms_class(2.5), contexts);
  std::vector<uint8_t> by_channel(contexts);
  for (size_t i = 0; i < contexts; ++i) {
    const int64_t cls = int64_t(predicted_class(by_channel, p.bw, p.bands, i)) + deltas[i];
    if (cls < 0 || cls >= kClasses)
      corrupt("invalid scale class");
    by_channel[i] = uint8_t(cls);
  }
  const size_t block_values = size_t(p.bands) * C;
  std::vector<uint8_t> base(contexts);
  for (int l = 0; l < L; ++l)
    for (int c = 0; c < C; ++c)
      for (int k = 0; k < p.bands; ++k)
        base[(size_t(l) * p.bands + k) * C + c] = by_channel[(size_t(l) * C + c) * p.bands + k];
  const std::vector<int32_t> gains = decode_integers(in, rms_class(3.0), size_t(M) * L * p.blocks);
  std::vector<uint8_t> classes(count);
  for (int m = 0; m < M; ++m)
    for (int l = 0; l < L; ++l)
      for (int b = 0; b < p.blocks; ++b) {
        const int gain = gains[(size_t(m) * L + l) * p.blocks + b];
        if (gain < -kGainRange || gain > kGainRange)
          corrupt("invalid block gain");
        const uint8_t* k0 = &base[size_t(l) * block_values];
        uint8_t* target = &classes[((size_t(m) * L + l) * p.blocks + b) * block_values];
        for (size_t i = 0; i < block_values; ++i)
          target[i] = uint8_t(clamp_class(k0[i] + kGainClasses * gain));
      }
  std::vector<int32_t> q(count);
  decode_integers(in, classes.data(), count, q.data());
  classes = {};

  const size_t unit = size_t(L) * p.frame_values;
  std::vector<float> coefficients(count);
  parallel_for(M, [&](int m) {
    for (size_t i = size_t(m) * unit; i < size_t(m + 1) * unit; ++i)
      coefficients[i] = float(double(q[i]) * step);
  });
  q = {};
  if (groups)
    rotate(p, band_groups(p.bh, p.bw, groups), rotation_matrices(rotations, C, true), groups,
           coefficients.data());
  parallel_for(M, [&](int m) {
    p.inverse(&coefficients[size_t(m) * unit], mean.data(),
              values + size_t(m) * shape.unit_values());
  });
}

} // namespace slopfab::latent_pack
