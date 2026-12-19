// Native MERT-v2 encoder for SheetSage2-Refined. See third_party/sheetsage2-refined.
#include "internal.h"
#include "slopfab/tensor_convert.h"
#include <complex>
#include <cstring>

namespace slopfab::sheetsage {
namespace {
// The original BF16 export and Refined's bundled encoder use the same
// parameters but different module names and singleton dimensions.
std::string refined_name(std::string name) {
  static const std::pair<const char*, const char*> replacements[] = {
      {"feature_extractor.", "frontend."}, {"spectrogram.window", "window"},
      {"mel_scale.fb", "mel_fb"}, {"subsampling_module.", "stages."},
      {"resampling_layer.0.", "down_norm."}, {"resampling_layer.2.", "down_conv."},
      {"convnext_layers.", "layers."}, {"depthwise_block.1.", "depthwise."},
      {"pointwise_block.0.", "norm."}, {"pointwise_block.1.", "fc1."},
      {"pointwise_block.3.weight", "grn_gamma"}, {"pointwise_block.3.bias", "grn_beta"},
      {"pointwise_block.4.", "fc2."}, {"conv_module.layer_norm.", "conv.norm."},
      {"conv_module.conv_block.1.", "conv.pointwise_in."},
      {"conv_module.conv_block.3.", "conv.depthwise."},
      {"conv_module.conv_block.4.1.", "conv.depthwise_norm."},
      {"conv_module.conv_block.6.", "conv.pointwise_out."},
      {"_layer_norm.", "_norm."}, {".w_1.", ".fc1."}, {".w_2.", ".fc2."},
      {"attn.query_proj.", "attn.q."}, {"attn.key_proj.", "attn.k."},
      {"attn.value_proj.", "attn.v."}, {"attn.out_proj.", "attn.out."}};
  for (auto [old_name, new_name] : replacements) {
    auto at = name.find(old_name);
    if (at != std::string::npos)
      name.replace(at, std::strlen(old_name), new_name);
  }
  return name;
}
} // namespace

Samples Network::values(const std::string& name, int count) const {
  const auto* original = file.find(name);
  const auto& view = original ? *original : file.at(refined_name(name));
  if (view.numel() != count || (view.dtype != DType::kF32 && view.dtype != DType::kBF16 &&
                                view.dtype != DType::kF16))
    throw std::invalid_argument("SheetSage2 invalid parameter: " + name);
  return to_f32(view);
}

Matrix Network::linear(const Matrix& x, const Matrix& w, const Samples* bias, bool gelu) const {
  if (x.cols != w.cols || (bias && bias->size() != size_t(w.rows)))
    throw std::invalid_argument("SheetSage2 projection shape");
  auto weight = backend.upload(w.data, w.rows, w.cols);
  whisper::Tensor b;
  if (bias)
    b = backend.upload(*bias, 1, w.rows);
  Matrix out(x.rows, w.rows);
  // Bound scratch and honor the shared Vulkan GEMM plan's row limit.
  for (int first = 0; first < x.rows; first += 3000) {
    int count = std::min(x.rows - first, 3000);
    auto input = backend.upload(Samples(x[first], x[first] + count * x.cols), count, x.cols);
    auto y = backend.linear(input, weight, bias ? &b : nullptr);
    auto v = backend.download(gelu ? backend.gelu(y) : y);
    std::copy(v.begin(), v.end(), out[first]);
  }
  return out;
}

Matrix Network::dense(const Matrix& x, const std::string& name, int width, bool bias, bool gelu) const {
  Matrix w(width, x.cols, values(name + ".weight", width * x.cols));
  auto b = bias ? values(name + ".bias", width) : Samples{};
  return linear(x, w, bias ? &b : nullptr, gelu);
}

Matrix Network::norm(Matrix x, const std::string& name, float eps) const {
  auto w = values(name + ".weight", x.cols), b = values(name + ".bias", x.cols);
  for (int r = 0; r < x.rows; ++r) {
    auto* a = x[r];
    double sum = 0, sq = 0;
    for (int i = 0; i < x.cols; ++i) {
      sum += a[i];
      sq += double(a[i]) * a[i];
    }
    float mean = float(sum / x.cols);
    float inv = 1.f / std::sqrt(float(std::max(0., sq / x.cols - (sum / x.cols) * (sum / x.cols))) + eps);
    for (int i = 0; i < x.cols; ++i)
      a[i] = (a[i] - mean) * inv * w[i] + b[i];
  }
  return x;
}

namespace {
Matrix frontend(const Network& net, const float* wave, int count) {
  const std::string p = "encoder.feature_extractor.";
  auto window = net.values(p + "spectrogram.window", 2048);
  auto filters = net.values(p + "mel_scale.fb", 1025 * 128);
  auto mean = net.values(p + "mel_mean", 128), stddev = net.values(p + "mel_std", 128);
  std::vector<std::pair<int, float>> bins[128];
  for (int k = 0; k < 1025; ++k)
    for (int c = 0; c < 128; ++c)
      if (float v = filters[k * 128 + c])
        bins[c].emplace_back(k, v);
  // Centered, reflected 2048-point power spectrum with a 10 ms hop.
  std::complex<float> roots[1024], buf[2048];
  int order[2048] = {};
  for (int i = 0; i < 1024; ++i)
    roots[i] = std::polar(1.f, float(-3.141592653589793 * i / 1024));
  for (int i = 1; i < 2048; ++i)
    order[i] = (order[i / 2] >> 1) | ((i & 1) << 10);
  Matrix x(count / 240, 128);
  for (int r = 0; r < x.rows; ++r) {
    for (int k = 0; k < 2048; ++k) {
      int at = std::abs(r * 240 + k - 1024);
      if (at >= count)
        at = 2 * count - 2 - at;
      buf[order[k]] = wave[at] * window[k];
    }
    for (int half = 1; half < 2048; half *= 2)
      for (int i = 0; i < 2048; i += 2 * half)
        for (int j = 0; j < half; ++j) {
          auto a = buf[i + j], b = buf[i + j + half] * roots[j * (1024 / half)];
          buf[i + j] = a + b;
          buf[i + j + half] = a - b;
        }
    for (int c = 0; c < 128; ++c) {
      float power = 0;
      for (auto [k, w] : bins[c])
        power += std::norm(buf[k]) * w;
      x[r][c] = (10 * std::log10(std::max(power, 1e-10f)) - mean[c]) / std::max(stddev[c], 1e-5f);
    }
  }
  return x;
}

void add(Matrix& x, const Matrix& y, float scale = 1) {
  if (x.rows != y.rows || x.cols != y.cols)
    throw std::invalid_argument("SheetSage2 residual shape");
  for (size_t i = 0; i < x.data.size(); ++i)
    x.data[i] += scale * y.data[i];
}

Matrix depthwise(const Network& net, const Matrix& x, const std::string& p, int taps, bool bias) {
  auto w = net.values(p + ".weight", x.cols * taps);
  auto b = bias ? net.values(p + ".bias", x.cols) : Samples(x.cols);
  Matrix y(x.rows, x.cols);
  for (int r = 0; r < x.rows; ++r) {
    std::copy(b.begin(), b.end(), y[r]);
    for (int k = 0; k < taps; ++k) {
      int t = r + k - taps / 2;
      if (t >= 0 && t < x.rows)
        for (int c = 0; c < x.cols; ++c)
          y[r][c] += x[t][c] * w[c * taps + k];
    }
  }
  return y;
}

Matrix reduce(const Network& net, Matrix x, const std::string& p, int width) {
  x = net.norm(std::move(x), p + "0", 1e-6f);
  Matrix pairs(x.rows / 2, x.cols * 2);
  for (int t = 0; t < pairs.rows; ++t)
    for (int c = 0; c < x.cols; ++c)
      for (int j = 0; j < 2; ++j)
        pairs[t][2 * c + j] = x[2 * t + j][c];
  return net.dense(pairs, p + "2", width);
}

void convnext(const Network& net, Matrix& x, const std::string& p) {
  auto h = depthwise(net, x, p + "depthwise_block.1", 7, true);
  auto q = p + "pointwise_block.";
  h = net.norm(std::move(h), q + "0", 1e-6f);
  h = net.dense(h, q + "1", 4 * x.cols, true, true);
  auto scale = net.values(q + "3.weight", h.cols), bias = net.values(q + "3.bias", h.cols);
  Samples magnitude(h.cols);
  for (int r = 0; r < h.rows; ++r)
    for (int c = 0; c < h.cols; ++c)
      magnitude[c] += h[r][c] * h[r][c];
  double sum = 0;
  for (auto& m : magnitude)
    sum += m = std::sqrt(m);
  for (int c = 0; c < h.cols; ++c)
    scale[c] *= magnitude[c] / float(sum / h.cols + 1e-6);
  for (int r = 0; r < h.rows; ++r)
    for (int c = 0; c < h.cols; ++c)
      h[r][c] += h[r][c] * scale[c] + bias[c];
  add(x, net.dense(h, q + "4", x.cols));
}

float bf(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, 4);
  bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u;
  std::memcpy(&x, &bits, 4);
  return x;
}

Matrix rotary(int frames) {
  // MERT was trained with positions, frequencies, angles and trig tables
  // rounded to BF16. Full-precision positions break long-range beat tracking.
  Matrix table(frames, 64);
  for (int j = 0; j < 32; ++j) {
    float freq = bf(1.f / std::pow(10000.f, j / 32.f));
    for (int r = 0; r < frames; ++r) {
      float a = bf(bf(float(r)) * freq);
      table[r][j] = bf(std::cos(a));
      table[r][j + 32] = bf(std::sin(a));
    }
  }
  return table;
}

void rotate(Matrix& x, const Matrix& table) {
  for (int r = 0; r < x.rows; ++r)
    for (int i = 0; i < x.cols; i += 64)
      for (int j = 0; j < 32; ++j) {
        float a = x[r][i + j], b = x[r][i + j + 32];
        float c = table[r][j], s = table[r][j + 32];
        x[r][i + j] = a * c - b * s;
        x[r][i + j + 32] = b * c + a * s;
      }
}

void conformer(const Network& net, Matrix& x, const std::string& p, const Matrix& table) {
  auto ffn = [&](const std::string& f) {
    auto h = net.norm(x, f + "_layer_norm");
    h = net.dense(h, f + ".w_1", 4096, true, true);
    add(x, net.dense(h, f + ".w_2", 1024), .5f);
  };
  ffn(p + "ffn1");
  auto h = net.norm(x, p + "attn_layer_norm");
  auto project = [&](const std::string& name, bool rope) {
    auto y = net.dense(h, p + "attn." + name + "_proj", 1024);
    if (rope)
      rotate(y, table);
    return net.backend.upload(y.data, y.rows, y.cols);
  };
  {
    auto q = project("query", true), k = project("key", true), v = project("value", false);
    auto y = net.backend.attention(q, k, v, 16, false);
    add(x, net.dense(Matrix(x.rows, 1024, net.backend.download(y)), p + "attn.out_proj", 1024));
  }
  auto conv = p + "conv_module.conv_block.";
  h = net.dense(net.norm(x, p + "conv_module.layer_norm"), conv + "1", 2048, false);
  Matrix gated(x.rows, 1024);
  for (int r = 0; r < x.rows; ++r)
    for (int i = 0; i < 1024; ++i)
      gated[r][i] = h[r][i] / (1 + std::exp(-h[r][1024 + i]));
  h = net.norm(depthwise(net, gated, conv + "3", 31, false), conv + "4.1");
  for (auto& a : h.data)
    a = .5f * a * (1 + std::erf(a * .7071067811865475f));
  add(x, net.dense(h, conv + "6", 1024, false));
  ffn(p + "ffn2");
  x = net.norm(std::move(x), p + "final_layer_norm");
}
} // namespace

std::vector<Matrix> encode(const Network& net, const float* wave, int count, const Options& options,
                           double start, double span) {
  auto x = frontend(net, wave, count);
  const int widths[] = {128, 512, 1024}, depths[] = {3, 4, 5};
  for (int i = 0; i < 3; ++i) {
    auto p = "encoder.subsampling_module." + std::to_string(i) + ".";
    if (i)
      x = reduce(net, std::move(x), p + "resampling_layer.", widths[i]);
    for (int j = 0; j < depths[i]; ++j) {
      if (options.progress)
        options.progress("subsampling", start + span * (i / 15.));
      convnext(net, x, p + "convnext_layers." + std::to_string(j) + ".");
    }
  }
  auto table = rotary(x.rows);
  std::vector<Matrix> states{x};
  states.reserve(25);
  for (int i = 0; i < 24; ++i) {
    if (options.progress)
      options.progress("encoder", start + span * (.2 + i / 40.));
    conformer(net, x, "encoder.layers." + std::to_string(i) + ".", table);
    states.push_back(x);
  }
  return states;
}
} // namespace slopfab::sheetsage
