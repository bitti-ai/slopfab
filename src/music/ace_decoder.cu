#include "ace.cuh"
#include <algorithm>
#include <cmath>
#include <optional>

namespace slopfab::music::ace {
namespace {
// Time, frequency, channel. A chunk contains one stereo pair, with the
// decoder_stream weights shared between left and right after the split.
struct Map {
  int time, bins, width;
  moss::TemporaryBuffer<float> data;

  Map(int t, int b, int c) : time(t), bins(b), width(c), data(size_t(t) * b * c) {
  }
};

int blocks(int n) {
  return (n + 255) / 256;
}

const float* params(Runtime& rt, const std::string& name, int count) {
  if (rt.checkpoint.at(name).numel() != count)
    throw std::invalid_argument("ACE Music decoder parameter shape: " + name);
  return rt.float_weight(name);
}

__global__ void snake(float* x, const float* alpha, const float* inv, int stride, int dim, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    int c = i / stride % dim;
    float s = sinf(x[i] * alpha[c]);
    x[i] += s * s * inv[c];
  }
}

void activate(Runtime& rt, Map& x, const std::string& p) {
  int n = int(x.data.size()), dim = x.bins == 1 ? x.width : x.bins;
  snake<<<blocks(n), 256>>>(x.data.get(), params(rt, p + ".alpha", dim),
                            params(rt, p + ".inverse_beta", dim), x.bins == 1 ? 1 : x.width, dim,
                            n);
}

// Convert [out,in,kh,kw] to [out,kh,kw,in] for contiguous patch loads.
// Transpose convolutions use the same permutation with in/out exchanged.
__global__ void pack(const float* src, float* dst, int channels, int taps, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    dst[i] = src[(i / channels / taps * channels + i % channels) * taps + i / channels % taps];
}

__global__ void patches(const float* x, float* y, int first, int time, int bins, int width,
                        int kernel, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)
    return;
  int p = i / width, site = first + p / (kernel * kernel);
  int t = site / bins + p / kernel % kernel - kernel / 2;
  int b = site % bins + p % kernel - kernel / 2;
  y[i] = t >= 0 && t < time && b >= 0 && b < bins ? x[(t * bins + b) * width + i % width] : 0;
}

__global__ void finish(float* out, const float* bias, const float* skip, int width, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    out[i] += bias[i % width] + (skip ? skip[i] : 0);
}

// Gather only the taps landing at this offset in the upsampled grid.
// Adjacent tiles overlap by one input row so no atomic accumulation is needed.
__global__ void fold(const float* columns, float* out, const float* bias, const float* skip,
                     int first, int origin, int time, int bins, int width, int kh, int kw, int sh,
                     int sw, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)
    return;
  int c = i % width, t = first * sh + i / width / (bins * sw), b = i / width % (bins * sw);
  int u = t + (kh - sh) / 2, v = b + (kw - sw) / 2;
  float sum = 0;
  for (int j = u % sh; j < kh; j += sh) {
    int row = (u - j) / sh;
    if (row < 0 || row >= time)
      continue;
    for (int k = v % sw; k < kw; k += sw) {
      int col = (v - k) / sw;
      if (col >= 0 && col < bins) {
        int site = (row - origin) * bins + col;
        sum += columns[((site * kh + j) * kw + k) * width + c];
      }
    }
  }
  out[i] = sum + bias[c] + skip[((t / sh) * bins + b / sw) * width + c];
}

void multiply(Runtime& rt, bool transpose, int m, int n, int k, const float* weight,
              const float* input, float* output) {
  const float one = 1, zero = 0;
  SLOPFAB_CUBLAS_CHECK(cuda::cublas_sgemm(rt.blas, transpose ? CUBLAS_OP_N : CUBLAS_OP_T,
                                          CUBLAS_OP_N, m, n, k, &one, weight, transpose ? m : k,
                                          input, k, &zero, output, m));
}

Map convolution(Runtime& rt, const Map& x, const std::string& p, int channels, int kernel,
                const Map* skip = nullptr, int sh = 0, int sw = 0) {
  bool up = sh > 0;
  int kh = up ? std::max(3, 2 * sh) : kernel, kw = up ? std::max(3, 2 * sw) : kernel;
  int taps = kh * kw, count = channels * x.width * taps;
  auto w = params(rt, p + ".weight", count);
  auto bias = params(rt, p + ".bias", channels);
  moss::TemporaryBuffer<float> packed;
  if (taps > 1) {
    packed = moss::TemporaryBuffer<float>(count, moss::TemporaryBufferKind::kScratch);
    pack<<<blocks(count), 256>>>(w, packed.get(), up ? channels : x.width, taps, count);
    w = packed.get();
  }
  Map y(x.time * (up ? sh : 1), x.bins * (up ? sw : 1), channels);
  // Cap the temporary GEMM matrix even for the 2048-bin output.
  int pitch = taps * (up ? channels : x.width);
  int tile = std::min(x.time, std::max(1, (32 << 20) / (pitch * x.bins)));
  moss::TemporaryBuffer<float> scratch(taps > 1 ? size_t(tile + 2) * x.bins * pitch : 0,
                                        moss::TemporaryBufferKind::kScratch);
  for (int first = 0; first < x.time; first += tile) {
    int last = std::min(first + tile, x.time);
    int sites = (last - first) * x.bins;
    if (up) {
      int origin = std::max(first - 1, 0);
      int rows = std::min(last + 1, x.time) - origin;
      multiply(rt, true, pitch, rows * x.bins, x.width, w, x.data.get() + origin * x.bins * x.width,
               scratch.get());
      int n = sites * sh * sw * channels;
      fold<<<blocks(n), 256>>>(scratch.get(), y.data.get() + first * sh * y.bins * channels, bias,
                               skip->data.get(), first, origin, x.time, x.bins, channels, kh, kw,
                               sh, sw, n);
    } else {
      auto input = x.data.get() + first * x.bins * x.width;
      if (taps > 1) {
        patches<<<blocks(sites * pitch), 256>>>(x.data.get(), scratch.get(), first * x.bins, x.time,
                                                x.bins, x.width, kernel, sites * pitch);
        input = scratch.get();
      }
      multiply(rt, false, channels, sites, pitch, w, input,
               y.data.get() + first * x.bins * channels);
    }
  }
  if (!up) {
    int n = int(y.data.size());
    finish<<<blocks(n), 256>>>(y.data.get(), bias, skip ? skip->data.get() : nullptr, channels, n);
  }
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
  return y;
}

Map spectral(Runtime& rt, Map x, const std::string& p, int channels, int sh, int sw) {
  auto skip = convolution(rt, x, p + ".projection", channels, 1);
  activate(rt, x, p + ".act");
  auto h = convolution(rt, x, p + ".conv1", channels, 3);
  activate(rt, h, p + ".act");
  return convolution(rt, h, p + ".transposed_conv", channels, 0, &skip, sh, sw);
}

// Inverse real FFT, centered periodic Hann window and 480-sample hop.
// Each block owns one spectrum. The decoder omits the Nyquist bin.
__global__ void inverse_fft(const float2* spec, float* output) {
  __shared__ float2 buf[4096];
  for (int i = threadIdx.x; i < 4096; i += 256) {
    int bin = i <= 2048 ? i : 4096 - i;
    float2 z = bin == 2048 ? make_float2(0, 0) : spec[blockIdx.x * 2048 + bin];
    if (i > 2048)
      z.y = -z.y;
    buf[__brev(unsigned(i)) >> 20] = z;
  }
  __syncthreads();
  for (int half = 1; half < 4096; half *= 2) {
    for (int i = threadIdx.x; i < 2048; i += 256) {
      int j = i % half, at = 2 * i - j;
      float s, c;
      sincosf(3.141592653589793f * j / half, &s, &c);
      float2 a = buf[at], b = buf[at + half];
      float re = b.x * c - b.y * s, im = b.x * s + b.y * c;
      buf[at] = make_float2(a.x + re, a.y + im);
      buf[at + half] = make_float2(a.x - re, a.y - im);
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < 4096; i += 256)
    output[blockIdx.x * 4096 + i] = buf[i].x / 4096;
}

__global__ void overlap(const float* frames, float* audio, int count, int channel) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count * 480)
    return;
  float sum = 0, norm = 0;
  for (int t = max(0, (i - 2048 + 480) / 480); t < count && t * 480 <= i + 2048; ++t) {
    int j = i + 2048 - t * 480;
    float w = .5f - .5f * cosf(6.283185307179586f * j / 4096);
    sum += frames[t * 4096 + j] * w;
    norm += w * w;
  }
  audio[2 * i + channel] = sum / norm;
}

Map split(Runtime& rt, const float* latent, int count) {
  Map x(count, 1, 128);
  SLOPFAB_CUDA_CHECK(cudaMemcpy(x.data.get(), latent, x.data.nbytes(), cudaMemcpyHostToDevice));
  const std::string p = "vae.bottleneck_block.";
  auto skip = convolution(rt, x, p + "shortcut", 8192, 1);
  activate(rt, x, p + "act");
  auto h = convolution(rt, x, p + "conv1", 8192, 1);
  activate(rt, h, p + "act2");
  auto flat = convolution(rt, h, p + "conv2", 8192, 1, &skip);
  Map feature(count, 8, 1024);
  pack<<<blocks(count * 8192), 256>>>(flat.data.get(), feature.data.get(), 1024, 8, count * 8192);
  return spectral(rt, std::move(feature), "vae.pre_split_block", 2048, 1, 1);
}
} // namespace

std::vector<float> decode(Runtime& rt, const std::vector<float>& latent, Progress& progress,
                          int max_frames) {
  // Both channels and successive chunks use the same shapes on one stream.
  // A full 128-code stereo chunk with retained weights and idle blocks
  // uses about 3.6 GiB. Keep the smaller live-only footprint under pressure.
  size_t free = 0, total = 0;
  cuda::memory_info(free, total);
  std::optional<moss::TemporaryBufferScope> buffers;
  if (free >= (size_t(4) << 30)) {
    buffers.emplace();
    rt.prefetch_layers("vae.decoder_stream.", 7, "ACE audio", true);
  }
  int length = int(latent.size() / 128), last = std::max(0, length - 128), position = 0;
  const int limit = max_frames > 0 ? std::min(max_frames, length) : length;
  std::vector<float> audio(size_t(limit) * 1920 * 2);
  for (int start = 0;; start = std::min(start + 96, last)) {
    int count = std::min(128, length - start);
    auto stereo = split(rt, latent.data() + start * 128, count);
    moss::TemporaryBuffer<float> chunk(count * 1920 * 2);
    for (int channel = 0; channel < 2; ++channel) {
      Map x(count, 8, 1024);
      SLOPFAB_CUDA_CHECK(cudaMemcpy2D(x.data.get(), 1024 * sizeof(float),
                                      stereo.data.get() + channel * 1024, 2048 * sizeof(float),
                                      1024 * sizeof(float), count * 8, cudaMemcpyDeviceToDevice));
      constexpr int widths[] = {1024, 512, 512, 512, 256, 256, 128};
      rt.begin_layers("vae.decoder_stream.", 7, "ACE audio", true);
      for (int i = 0; i < 7; ++i) {
        progress.poll();
        rt.acquire_layer(i, i + 1);
        x = spectral(rt, std::move(x), "vae.decoder_stream." + std::to_string(i), widths[i],
                     i < 2 ? 2 : 1, i == 4 ? 4 : 2);
        rt.finish_layer();
      }
      auto spectrum = convolution(rt, x, "vae.output_conv", 2, 7);
      moss::TemporaryBuffer<float> frames(spectrum.time * 4096);
      inverse_fft<<<spectrum.time, 256>>>(reinterpret_cast<const float2*>(spectrum.data.get()),
                                          frames.get());
      overlap<<<blocks(count * 1920), 256>>>(frames.get(), chunk.get(), spectrum.time, channel);
      SLOPFAB_CUDA_CHECK(cudaGetLastError());
    }
    int stable = std::min(limit, start + count - (start == last ? 0 : 16));
    SLOPFAB_CUDA_CHECK(
        cudaMemcpy(audio.data() + position * 3840, chunk.get() + (position - start) * 3840,
                   (stable - position) * 3840 * sizeof(float), cudaMemcpyDeviceToHost));
    position = stable;
    if (position == limit)
      break;
  }
  return audio;
}
} // namespace slopfab::music::ace
