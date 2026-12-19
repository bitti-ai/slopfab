// Decoder-free prediction heads from SheetSage2-Refined 0.5.2.
// See third_party/sheetsage2-refined/LICENSE.
#include "internal.h"
#include <filesystem>

namespace slopfab::sheetsage {
namespace {
Matrix mix(const Network& net, const std::vector<Matrix>& states, int mixes, int width) {
  auto weights = net.values("mix", mixes * 25);
  Matrix input(states.front().rows, 1024 * mixes);
  for (int m = 0; m < mixes; ++m) {
    auto* w = weights.data() + m * 25;
    softmax(w, 25);
    Matrix x(input.rows, 1024);
    for (int k = 0; k < 25; ++k)
      for (size_t i = 0; i < x.data.size(); ++i)
        x.data[i] += states[k].data[i] * w[k];
    x = net.norm(std::move(x), "norm");
    for (int r = 0; r < x.rows; ++r)
      std::copy_n(x[r], 1024, input[r] + m * 1024);
  }
  return net.dense(input, "inp", width, true, true);
}

void grouped_conv(const Network& net, Matrix& x, const std::string& p) {
  auto kernel = net.values(p + ".weight", x.cols * 32 * 9);
  auto bias = net.values(p + ".bias", x.cols);
  Matrix patches(x.rows, 32 * 9);
  for (int base = 0; base < x.cols; base += 32) {
    for (int r = 0; r < x.rows; ++r)
      for (int j = 0; j < 32; ++j)
        for (int k = 0; k < 9; ++k) {
          int t = r + k - 4;
          patches[r][j * 9 + k] = t < 0 || t >= x.rows ? 0 : x[t][base + j];
        }
    Matrix w(32, patches.cols);
    std::copy_n(kernel.data() + base * patches.cols, w.data.size(), w.data.data());
    Samples b(bias.begin() + base, bias.begin() + base + 32);
    auto y = net.linear(patches, w, &b, true);
    for (int r = 0; r < x.rows; ++r)
      for (int j = 0; j < 32; ++j)
        x[r][base + j] += y[r][j];
  }
}

float sigmoid(float v) {
  return 1.f / (1.f + std::exp(-v));
}

Matrix gru(const Network& net, Matrix x) {
  const int width = x.cols, hidden = width / 2, gates = 3 * hidden;
  for (int layer = 0; layer < 2; ++layer) {
    Matrix y(x.rows, width);
    for (int dir = 0; dir < 2; ++dir) {
      auto suffix = "_l" + std::to_string(layer) + (dir ? "_reverse" : "");
      Matrix wi(gates, width, net.values("rnn.weight_ih" + suffix, gates * width));
      auto bi = net.values("rnn.bias_ih" + suffix, gates);
      auto input = net.linear(x, wi, &bi);
      auto wh = net.values("rnn.weight_hh" + suffix, gates * hidden);
      auto bh = net.values("rnn.bias_hh" + suffix, gates);
      // Transpose once so the recurrent matrix-vector product walks contiguous
      // output channels. Each direction starts with its own zero state.
      Matrix weights(hidden, gates);
      for (int j = 0; j < hidden; ++j)
        for (int i = 0; i < gates; ++i)
          weights[j][i] = wh[i * hidden + j];
      Samples state(hidden), recurrent(gates);
      for (int step = 0; step < x.rows; ++step) {
        int r = dir ? x.rows - 1 - step : step;
        recurrent = bh;
        for (int j = 0; j < hidden; ++j) {
          const float* w = weights[j];
          const float h = state[j];
          for (int i = 0; i < gates; ++i)
            recurrent[i] += h * w[i];
        }
        for (int i = 0; i < hidden; ++i) {
          float reset = sigmoid(input[r][i] + recurrent[i]);
          float update = sigmoid(input[r][hidden + i] + recurrent[hidden + i]);
          float next = std::tanh(input[r][2 * hidden + i] + reset * recurrent[2 * hidden + i]);
          y[r][dir * hidden + i] = state[i] = next + update * (state[i] - next);
        }
      }
    }
    x = std::move(y);
  }
  return x;
}

Matrix recurrent(const Network& net, Matrix x) {
  // 60-second cores with 15 seconds of context on each side.
  constexpr int core = 1500, margin = 375;
  if (x.rows <= core + 2 * margin)
    return gru(net, std::move(x));
  Matrix out(x.rows, x.cols);
  for (int first = 0; first < x.rows; first += core) {
    int lo = std::max(first - margin, 0), hi = std::min(first + core + margin, x.rows);
    Matrix piece(hi - lo, x.cols);
    std::copy_n(x[lo], piece.data.size(), piece.data.data());
    auto y = gru(net, std::move(piece));
    std::copy_n(y[first - lo], std::min(x.rows - first, core) * x.cols, out[first]);
  }
  return out;
}

void append(Matrix& result, Matrix part) {
  if (!std::all_of(part.data.begin(), part.data.end(), [](float x) { return std::isfinite(x); }))
    throw std::runtime_error("SheetSage2 produced non-finite logits");
  result.cols = part.cols;
  result.rows += part.rows;
  result.data.insert(result.data.end(), part.data.begin(), part.data.end());
}

void predict_head(const Network& net, const std::vector<Matrix>& states, int which, Predictions& p) {
  auto x = mix(net, states, which == 3 ? 3 : 1, which == 3 ? 768 : 384);
  grouped_conv(net, x, "convs.0");
  grouped_conv(net, x, "convs.1");
  x = recurrent(net, std::move(x));
  if (which == 0) {
    append(p.binary, net.dense(x, "binary", 5));
    append(p.bar, net.dense(x, "bar", 40));
    append(p.unit, net.dense(x, "unit", 4));
    append(p.offset, net.dense(x, "offset", 2));
  } else if (which == 1) {
    append(p.line, net.dense(x, "line", 128));
  } else if (which == 2) {
    append(p.key, net.dense(x, "key", 24));
  } else {
    append(p.chord, net.dense(x, "detail", 745));
  }
}
} // namespace

Result transcribe(const Samples& pcm, int rate, int channels, const Options& options) {
  const char* names[] = {"beat-v7u", "melody-m4", "multi-v2", "chord-detail-c3"};
  SafeTensors base, heads[4];
  base.open(options.model);
  for (int i = 0; i < 4; ++i) {
    auto path = std::filesystem::u8path(options.heads) / (std::string(names[i]) + ".safetensors");
    if (!std::filesystem::is_regular_file(path))
      throw std::invalid_argument("missing SheetSage2-Refined head: " + path.u8string());
    heads[i].open(path.u8string());
  }
  auto wave = whisper::resample_mono(pcm, rate, channels, 24000);
  if (wave.size() <= 1024)
    throw std::invalid_argument("SheetSage2 needs more than 1024 samples at 24 kHz");
  if (std::none_of(wave.begin(), wave.end(), [](float x) { return std::abs(x) > 1e-7f; }))
    throw std::invalid_argument("SheetSage2 cannot transcribe silent audio");
  auto backend_name = options.backend;
  auto backend = whisper::make_backend(backend_name);
  Predictions frames;
  constexpr int window = 300 * 24000;
  for (size_t start = 0; start < wave.size(); start += window) {
    int count = int(std::min<size_t>(window, wave.size() - start));
    if (count < 960)
      break;
    // A sub-FFT tail can contain one complete model frame. Reflect padding
    // needs a longer signal, so pad this final fragment and keep that frame.
    Samples tail;
    if (count <= 1024) {
      tail.assign(wave.begin() + start, wave.end());
      tail.resize(24000);
    }
    double from = double(start) / wave.size(), span = double(count) / wave.size();
    auto states = encode({*backend, base}, tail.empty() ? wave.data() + start : tail.data(),
                         tail.empty() ? count : int(tail.size()), options, from, span);
    if (!tail.empty())
      for (auto& s : states) {
        s.rows = 1;
        s.data.resize(s.cols);
      }
    for (int i = 0; i < 4; ++i) {
      if (options.progress)
        options.progress(names[i], from + span * (.8 + i * .05));
      predict_head({*backend, heads[i]}, states, i, frames);
    }
  }
  if (options.progress)
    options.progress("notation", 1.);
  auto result = score(frames);
  result.backend = backend_name;
  return result;
}
} // namespace slopfab::sheetsage
