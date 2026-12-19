#include "gpu.h"
#include "ops.h"
#include <algorithm>
#include <cmath>

namespace slopfab::demucs {
Tensor::Tensor(int channels, int frequencies, int time, Gpu& device)
    : c(channels), f(frequencies), t(time), gpu(&device) {
  if (c <= 0 || f <= 0 || t <= 0 || uint64_t(c) * f * t > (1ull << 29))
    throw std::invalid_argument("Demucs: invalid or excessive GPU activation");
  data = gpu->allocate(c * f * t);
}

// Each backend uses a single ordered queue. Once the graph releases a
// tensor, its allocation can be used again by a later command on that queue.
Buffer Gpu::allocate(int count) {
  Buffer* best = nullptr;
  for (auto& b : pool)
    if (b.use_count() == 1 && b->capacity >= count && (!best || b->capacity < (*best)->capacity))
      best = &b;
  if (best)
    return *best;
  pool.push_back(create(count));
  return pool.back();
}

Buffer Gpu::weight(const std::vector<float>& values) {
  auto& b = constants[values.data()];
  if (!b) {
    b = create(int(values.size()));
    write(b, values);
  }
  return b;
}

Tensor Gpu::upload(const Tensor& x) {
  Tensor y(x.c, x.f, x.t, *this);
  write(y.data, x.v);
  return y;
}

Tensor Gpu::download(const Tensor& x) {
  Tensor y(x.c, x.f, x.t);
  read(x.data, y.v);
  return y;
}

Tensor Gpu::point(int op, const Tensor& x, const Buffer& y, const Buffer& z, int arg) {
  int f = op == DM_FREQ ? arg : op == DM_TOKENS ? 1 : x.f;
  Tensor out(op == DM_GLU ? x.c / 2 : x.c, f, x.f * x.t / f, *this);
  int count = out.c * out.f * out.t;
  int groups = op == DM_NORM ? (arg == 1 ? x.t : arg == 2 ? x.f : 1) : (count + 255) / 256;
  run({op, count, x.c, x.f, x.t, arg}, groups, out.data, x.data, y, z);
  return out;
}

Tensor Gpu::position(const Tensor& x, int frequencies) {
  auto& b = positions[{x.t, frequencies}];
  if (!b) {
    std::vector<float> p(x.c * x.t);
    const int half = x.c / 2;
    for (int c = 0; c < x.c; ++c) {
      double factor = frequencies ? std::pow(10000., -double((c % half) / 2 * 2) / half)
                                  : std::pow(10000., double(c % half) / (half - 1));
      for (int t = 0; t < x.t; ++t) {
        double phase =
            frequencies ? (c < half ? t / frequencies : t % frequencies) * factor : t / factor;
        p[c * x.t + t] =
            float((frequencies ? c % 2 : c < half) ? std::cos(phase) : std::sin(phase));
      }
    }
    b = create(int(p.size()));
    write(b, p);
  }
  return point(DM_ADD, x, b);
}

Tensor Gpu::conv(const Tensor& x, const Weight& filter, const std::vector<float>& bias, int of,
                 int ot, int kf, int kt, int sf, int st, int pf, int pt, int dilation,
                 bool transpose) {
  int oc = int(bias.size()), n = of * ot, k = x.c * kf * kt;
  Tensor out(oc, of, ot, *this);
  auto& w = constants[filter.v.data()];
  if (!w && !transpose) {
    w = create(int(filter.v.size()));
    write(w, filter.v);
  } else if (!w) {
    // Upstream stores transposed filters as [in,out,kf,kt].
    std::vector<float> packed(filter.v.size());
    for (int c = 0; c < x.c; ++c)
      for (int o = 0; o < oc; ++o)
        std::copy_n(&filter.v[(c * oc + o) * kf * kt], kf * kt, &packed[(o * x.c + c) * kf * kt]);
    w = create(int(packed.size()));
    write(w, packed);
  }
  if (kf == 1 && kt == 1) {
    gemm({oc, n, k}, out.data, w, x.data);
  } else {
    // Keep im2col bounded even for the full-resolution decoder.
    const int tile = std::min(n, std::max(1, (16 << 20) / k));
    auto columns = allocate(k * tile);
    for (int start = 0; start < n; start += tile) {
      int width = std::min(tile, n - start), size = k * width;
      run({DM_COLUMNS, size, x.c, x.f, x.t, ot, start, width, kf, kt, sf, st, pf, pt, dilation,
           int(transpose)},
          (size + 255) / 256, columns, x.data, {}, {});
      gemm({oc, width, k, 0, 0, start, n}, out.data, w, columns);
    }
  }
  return point(DM_BIAS, out, weight(bias));
}

Tensor Gpu::linear(const Tensor& x, const Weight& w, const std::vector<float>& bias, int out,
                   int offset) {
  Tensor dst(out, 1, x.t, *this);
  gemm({out, x.t, x.c, offset * x.c}, dst.data, weight(w.v), x.data);
  return point(DM_BIAS, dst, weight(bias), {}, offset);
}

Tensor Gpu::attention(const Tensor& q, const Tensor& k, const Tensor& v) {
  const int dim = q.c / 8;
  Tensor out(q.c, 1, q.t, *this);
  auto scores = allocate(q.t * k.t), probs = allocate(q.t * k.t);
  for (int h = 0; h < 8; ++h) {
    int qi = h * dim * q.t, ki = h * dim * k.t;
    gemm({q.t, k.t, dim, qi, ki, 0, 0, 1, 0}, scores, q.data, k.data);
    run({DM_SOFTMAX, q.t * k.t, dim, 1, k.t}, q.t, probs, scores, {}, {});
    gemm({dim, q.t, k.t, ki, 0, qi, 0, 0, 1}, out.data, v.data, probs);
  }
  return out;
}
} // namespace slopfab::demucs
