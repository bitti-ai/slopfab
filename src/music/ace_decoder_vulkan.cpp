#define SLOPFAB_MUSIC_VULKAN 1
#include "ace.cuh"
#include "slopfab/tensor_convert.h"
#include <algorithm>

namespace slopfab::music_vulkan::ace {
namespace {
using vulkan::DeviceTensor;

// Time, frequency, channel. Keep the spectral decoder in FP32, including
// the convolution weights and inverse FFT.
struct Map {
  int time, bins, width;
  mutable DeviceTensor data;

  Map(Runtime& rt, int t, int b, int c)
      : time(t), bins(b), width(c), data(rt.engine->allocate(t * b, c, ScalarType::kFloat32)) {}
};

uint32_t blocks(uint32_t n) {
  return (n + 255) / 256;
}

struct Decoder {
  Runtime& rt;
  Progress& progress;
  std::map<std::string, std::vector<DeviceTensor>> weights;

  DeviceTensor& parameter(const std::string& name, int count) {
    if (rt.checkpoint.at(name).numel() != count)
      throw std::invalid_argument("ACE Music decoder parameter shape: " + name);
    return rt.float_weight(name);
  }

  void activate(Map& x, const std::string& p) {
    int dim = x.bins == 1 ? x.width : x.bins;
    uint32_t n = x.time * x.bins * x.width;
    auto& alpha = parameter(p + ".alpha", dim);
    auto& inv = parameter(p + ".inverse_beta", dim);
    rt.engine->op(x.data, alpha, inv, x.data,
                  {30, n, uint32_t(x.bins == 1 ? 1 : x.width), uint32_t(dim)}, blocks(n));
  }

  // Pack once per layer. Normal convolution contracts [tap,input] against
  // patches. Transposed convolution produces [tap,output] for a later fold.
  std::vector<DeviceTensor>& matrices(const std::string& name, int inputs, int channels,
                                      int taps, int tile, bool up) {
    auto it = weights.find(name);
    if (it != weights.end())
      return it->second;
    const auto& view = rt.checkpoint.at(name);
    if (view.numel() != int64_t(inputs) * channels * taps)
      throw std::invalid_argument("ACE Music decoder weight shape: " + name);
    auto src = to_f32(view);
    auto& result = weights[name];
    for (int first = 0; first < channels; first += tile) {
      progress.poll();
      int count = std::min(tile, channels - first);
      int rows = up ? count * taps : count, cols = up ? inputs : inputs * taps;
      std::vector<float> packed(size_t(rows) * cols);
      for (int c = 0; c < count; ++c)
        for (int k = 0; k < taps; ++k)
          for (int j = 0; j < inputs; ++j) {
            int from = up ? j * channels + first + c : (first + c) * inputs + j;
            int to = up ? k * count + c : c * taps + k;
            packed[to * inputs + j] = src[from * taps + k];
          }
      result.push_back(rt.engine->upload(packed, rows, cols, true));
    }
    return result;
  }

  Map convolution(const Map& x, const std::string& p, int channels, int kernel,
                  const Map* skip = nullptr, int sh = 0, int sw = 0) {
    const bool up = sh > 0;
    int kh = up ? std::max(3, 2 * sh) : kernel, kw = up ? std::max(3, 2 * sw) : kernel;
    int taps = kh * kw;
    // Keep GEMM matrices within 64 MiB, and bound patch/column workspaces
    // independently of the song length and output frequency resolution.
    constexpr int elements = 16 << 20;
    int tile = std::min(channels, elements / (x.width * taps));
    int pitch = taps * (up ? tile : x.width);
    int span = std::max(1, elements / (x.bins * std::max(tile, pitch)) - (up ? 2 : 0));
    auto& matrices_ = matrices(p + ".weight", x.width, channels, taps, tile, up);
    auto& bias = parameter(p + ".bias", channels);
    auto& e = *rt.engine;
    Map y(rt, x.time * (up ? sh : 1), x.bins * (up ? sw : 1), channels);
    for (int first = 0; first < x.time; first += span) {
      progress.poll();
      int last = std::min(x.time, first + span);
      int sites = (last - first) * x.bins;
      int origin = up ? std::max(0, first - 1) : first;
      int rows = up ? (std::min(last + 1, x.time) - origin) * x.bins : sites;
      DeviceTensor patches;
      if (!up && taps > 1) {
        patches = e.allocate(sites, pitch, ScalarType::kFloat32);
        uint32_t n = sites * pitch;
        e.op(x.data, x.data, x.data, patches,
             {31, n, uint32_t(x.width), uint32_t(first * x.bins), uint32_t(x.time),
              uint32_t(x.bins), uint32_t(kernel)}, blocks(n));
      }
      for (int base = 0; base < channels; base += tile) {
        int count = std::min(tile, channels - base);
        DenseGemmPlanDesc d;
        d.mode = DenseGemmMode::kFloat32;
        d.max_rows = rows;
        d.in_features = up ? x.width : pitch;
        d.out_features = up ? count * taps : count;
        auto product = e.allocate(rows, d.out_features, ScalarType::kFloat32);
        auto plan = vulkan::DenseGemmPlan::create(e.context, d);
        plan.record(e.batch(), patches ? patches : x.data, matrices_[base / tile], product, rows,
                    patches ? 0 : origin * x.bins);
        if (up) {
          uint32_t n = sites * sh * sw * count;
          e.op(product, bias, skip->data, y.data,
               {33, n, uint32_t(count), uint32_t(first), uint32_t(origin), uint32_t(base),
                uint32_t(x.time), uint32_t(x.bins), uint32_t(kh), uint32_t(kw), uint32_t(sh),
                uint32_t(sw), uint32_t(channels)}, blocks(n));
        } else {
          uint32_t n = sites * count;
          e.op(product, bias, skip ? skip->data : bias, y.data,
               {32, n, uint32_t(count), uint32_t(first * x.bins), uint32_t(channels),
                uint32_t(base), uint32_t(skip != nullptr)}, blocks(n));
        }
      }
    }
    return y;
  }

  Map spectral(Map x, const std::string& p, int channels, int sh, int sw) {
    auto skip = convolution(x, p + ".projection", channels, 1);
    activate(x, p + ".act");
    auto h = convolution(x, p + ".conv1", channels, 3);
    activate(h, p + ".act");
    return convolution(h, p + ".transposed_conv", channels, 0, &skip, sh, sw);
  }

  Map split(const float* latent, int count) {
    Map x(rt, count, 1, 128);
    rt.engine->flush();
    rt.engine->context.upload_transient(x.data, latent, count * 128);
    const std::string p = "vae.bottleneck_block.";
    auto skip = convolution(x, p + "shortcut", 8192, 1);
    activate(x, p + "act");
    auto h = convolution(x, p + "conv1", 8192, 1);
    activate(h, p + "act2");
    auto flat = convolution(h, p + "conv2", 8192, 1, &skip);
    Map feature(rt, count, 8, 1024);
    uint32_t n = count * 8192;
    rt.engine->op(flat.data, flat.data, flat.data, feature.data, {34, n}, blocks(n));
    return spectral(std::move(feature), "vae.pre_split_block", 2048, 1, 1);
  }

  void channel(const Map& stereo, uint32_t channel, DeviceTensor& chunk) {
    auto& e = *rt.engine;
    Map x(rt, stereo.time, 8, 1024);
    uint32_t n = x.time * 8192;
    e.op(stereo.data, stereo.data, stereo.data, x.data, {35, n, channel}, blocks(n));
    constexpr int widths[] = {1024, 512, 512, 512, 256, 256, 128};
    for (int i = 0; i < 7; ++i)
      x = spectral(std::move(x), "vae.decoder_stream." + std::to_string(i), widths[i],
                   i < 2 ? 2 : 1, i == 4 ? 4 : 2);
    auto spectrum = convolution(x, "vae.output_conv", 2, 7);
    auto frames = e.allocate(spectrum.time, 8192, ScalarType::kFloat32);
    n = spectrum.time * 4096;
    e.op(spectrum.data, spectrum.data, spectrum.data, frames, {36, n}, blocks(n));
    for (uint32_t half = 1; half < 4096; half *= 2)
      e.op(frames, frames, frames, frames, {37, n / 2, half}, blocks(n / 2));
    n = spectrum.time * 480;
    e.op(frames, frames, frames, chunk, {38, n, channel}, blocks(n));
  }
};
} // namespace

std::vector<float> decode(Runtime& rt, const std::vector<float>& latent, Progress& progress,
                          int max_frames) {
  Decoder decoder{rt, progress};
  auto& e = *rt.engine;
  // The largest map has 4 x 2048 x 128 floats per code. Use the same
  // 128-code windows as CUDA when the storage-buffer range permits it.
  int window = int(std::min<uint64_t>(128, e.device.info().max_storage_buffer_bytes >> 22));
  if (window < 32)
    throw std::runtime_error("ACE Music requires 128 MiB Vulkan storage buffers");
  int edge = std::min(16, window / 4);
  int length = int(latent.size() / 128), last = std::max(0, length - window), position = 0;
  const int limit = max_frames > 0 ? std::min(max_frames, length) : length;
  std::vector<float> audio(size_t(limit) * 3840);
  for (int start = 0;; start = std::min(start + window - 2 * edge, last)) {
    int count = std::min(window, length - start);
    auto stereo = decoder.split(latent.data() + start * 128, count);
    auto chunk = e.allocate(count, 3840, ScalarType::kFloat32);
    for (int ch = 0; ch < 2; ++ch)
      decoder.channel(stereo, ch, chunk);
    e.flush();
    std::vector<float> samples(count * 3840);
    e.context.download(chunk, samples.data(), samples.size());
    int stable = std::min(limit, start + count - (start == last ? 0 : edge));
    std::copy(samples.begin() + (position - start) * 3840, samples.begin() + (stable - start) * 3840,
              audio.begin() + position * 3840);
    position = stable;
    if (position == limit)
      break;
  }
  return audio;
}
} // namespace slopfab::music_vulkan::ace
