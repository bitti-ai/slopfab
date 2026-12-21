#include "runtime.cuh"
#include "composition.h"
#ifndef SLOPFAB_MUSIC_VULKAN
#include "slopfab/cuda/audio_vae_kernels.cuh"
#endif
#include "slopfab/vae/audio_primitives.h"
#include "slopfab/tensor_convert.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace slopfab::SLOPFAB_MUSIC_NS {
namespace {
#ifdef SLOPFAB_MUSIC_VULKAN
#include "decoder_vulkan_impl.h"
#else
__global__ void raw_snake(float* x, const float* alpha, int length, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float a = alpha[i / length], v = x[i], s = sinf(a * v);
    x[i] = v + s * s / (a + 1e-9f);
  }
}

__global__ void final_tanh(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    x[i] = tanhf(x[i]);
}

struct AudioTensor {
  int channels, length;
  cuda::DeviceBuffer<float> data;

  AudioTensor(Runtime&, int c, int t) : channels(c), length(t), data(size_t(c) * t) {
  }
};

class Decoder {
public:
  Runtime& rt;
  std::map<std::string, cuda::DeviceBuffer<float>> weights;

  explicit Decoder(Runtime& runtime) : rt(runtime) {
  }

  const float* weight(const std::string& p) {
    if (rt.checkpoint.find(p + ".weight"))
      return rt.float_weight(p + ".weight");
    auto it = weights.find(p);
    if (it != weights.end())
      return it->second.get();
    if (const auto* ptr = rt.layer_weight(p + ".weight_v:f32"))
      return static_cast<const float*>(ptr);
    auto v = moss::normalized_conv(rt.checkpoint, p + ".weight_v");
    cuda::DeviceBuffer<float> dev(v.size());
    SLOPFAB_CUDA_CHECK(cudaMemcpy(dev.get(), v.data(), dev.nbytes(), cudaMemcpyHostToDevice));
    return weights.emplace(p, std::move(dev)).first->second.get();
  }

  AudioTensor conv(const AudioTensor& x, const std::string& p, int dilation = 1, int stride = 1) {
    const auto& shape =
        rt.checkpoint.at(p + (rt.checkpoint.find(p + ".weight") ? ".weight" : ".weight_v")).shape;
    const int kernel = int(shape.at(2));
    const bool transpose = stride > 1;
    const int channels = int(shape[transpose ? 1 : 0]);
    if (shape[transpose ? 0 : 1] != x.channels)
      throw std::invalid_argument("music VAE convolution shape: " + p);
    int pad = transpose ? (stride + 1) / 2 : dilation * (kernel - 1) / 2;
    int length = transpose ? (x.length - 1) * stride - 2 * pad + kernel : x.length;
    AudioTensor y(rt, channels, length);
    auto bias = rt.checkpoint.find(p + ".bias") ? rt.float_weight(p + ".bias") : nullptr;
    if (transpose)
      cuda::launch_conv_transpose1d(x.data.get(), weight(p), bias, y.data.get(), 1, x.channels,
                                    channels, x.length, length, kernel, stride, pad, nullptr);
    else
      cuda::launch_conv1d(x.data.get(), weight(p), bias, y.data.get(), 1, x.channels, channels,
                          x.length, length, kernel, pad, dilation, nullptr);
    return y;
  }

  void snake(AudioTensor& x, const std::string& p) {
    if (!rt.checkpoint.find(p + ".beta")) {
      int n = x.channels * x.length;
      raw_snake<<<(n + 255) / 256, 256>>>(x.data.get(), rt.float_weight(p + ".alpha"), x.length, n);
      return;
    }
    cuda::launch_snake_beta(x.data.get(), rt.float_weight(p + ".alpha"),
                            rt.float_weight(p + ".beta"), 1, x.channels, x.length, nullptr);
  }

  AudioTensor residual(AudioTensor x, const std::string& p, int dilation) {
    AudioTensor h(rt, x.channels, x.length);
    SLOPFAB_CUDA_CHECK(
        cudaMemcpy(h.data.get(), x.data.get(), x.data.nbytes(), cudaMemcpyDeviceToDevice));
    snake(h, p + "0");
    h = conv(h, p + "1", dilation);
    snake(h, p + "2");
    h = conv(h, p + "3");
    cuda::launch_add_inplace(x.data.get(), h.data.get(), x.data.size(), nullptr);
    return x;
  }
};

void audio_upload(AudioTensor& x, const std::vector<float>& v) {
  SLOPFAB_CUDA_CHECK(cudaMemcpy(x.data.get(), v.data(), x.data.nbytes(), cudaMemcpyHostToDevice));
}

std::vector<float> audio_download(AudioTensor& x) {
  std::vector<float> v(x.data.size());
  SLOPFAB_CUDA_CHECK(cudaMemcpy(v.data(), x.data.get(), x.data.nbytes(), cudaMemcpyDeviceToHost));
  return v;
}

void audio_tanh(AudioTensor& x) {
  final_tanh<<<(x.length + 255) / 256, 256>>>(x.data.get(), x.length);
}
#endif
}

std::vector<float> decode_yue(Runtime& rt, const std::vector<float>& latent, Hook hook,
                              int max_frames) {
  if (latent.empty() || latent.size() % 64)
    throw std::invalid_argument("YuE2 latent shape");
  int frames = int(latent.size() / 64), total = frames * 1920 - music::yue_tail_samples;
  if (max_frames > 0 && max_frames < frames)
    total = max_frames * 1920;
  std::vector<float> output(size_t(total) * 2);
  Decoder decoder(rt);
  constexpr int core = 256, halo = 16, strides[] = {6, 5, 4, 4, 2, 2};
  const std::string base = "vae.decoder.layers.";
#ifdef __CUDACC__
  rt.prefetch_layers(base, 6, "YuE audio", true, 1);
#endif
  for (int start = 0; start * 1920 < total; start += core) {
    if (hook)
      hook();
    int end = std::min(frames, start + core), left = std::max(0, start - halo),
        right = std::min(frames, end + halo), count = right - left;
    std::vector<float> planar(size_t(count) * 64);
    for (int t = 0; t < count; ++t)
      for (int c = 0; c < 64; ++c)
        planar[size_t(c) * count + t] = latent[size_t(t + left) * 64 + c];
    AudioTensor x(rt, 64, count);
    audio_upload(x, planar);
    x = decoder.conv(x, base + "0");
#ifdef __CUDACC__
    rt.begin_layers(base, 6, "YuE audio", true, 1);
#endif
    for (int i = 0; i < 6; ++i) {
      if (hook)
        hook();
      auto p = base + std::to_string(i + 1) + ".layers.";
#ifdef __CUDACC__
      rt.acquire_layer(i + 1, i + 2);
#endif
      decoder.snake(x, p + "0");
      x = decoder.conv(x, p + "1", 1, strides[i]);
      for (int j = 0, d = 1; j < 3; ++j, d *= 3)
        x = decoder.residual(std::move(x), p + std::to_string(j + 2) + ".layers.", d);
#ifdef __CUDACC__
      rt.finish_layer();
#endif
    }
    decoder.snake(x, base + "7");
    x = decoder.conv(x, base + "8");
    int begin = start * 1920, finish = std::min(end * 1920, total), offset = (start - left) * 1920;
    if (x.channels != 2 || offset + finish - begin > x.length)
      throw std::runtime_error("YuE2 VAE tile extent mismatch");
    planar = audio_download(x);
    for (int t = begin; t < finish; ++t)
      for (int c = 0; c < 2; ++c)
        output[size_t(t) * 2 + c] = planar[size_t(c) * x.length + offset + t - begin];
  }
  return output;
}

std::vector<float> decode_minimax(Runtime& rt, const std::vector<float>& latent, Hook hook) {
  if (latent.empty() || latent.size() % 128)
    throw std::invalid_argument("MiniMax Music3 VAE latent shape");
  int frames = int(latent.size() / 128), total = frames * 512;
  std::vector<float> output(size_t(total) * 2);
  Decoder decoder(rt);
  constexpr int core = 256, halo = 16, strides[] = {8, 8, 4, 2};
#ifdef __CUDACC__
  rt.prefetch_layers("decoder.model.", 4, "Music3 audio", true, 1);
#endif
  for (int channel = 0; channel < 2; ++channel)
    for (int start = 0; start < frames; start += core) {
      if (hook)
        hook();
      int end = std::min(frames, start + core), left = std::max(0, start - halo),
          right = std::min(frames, end + halo), count = right - left;
      std::vector<float> planar(size_t(count) * 64);
      for (int t = 0; t < count; ++t)
        for (int c = 0; c < 64; ++c)
          planar[size_t(c) * count + t] = latent[size_t(t + left) * 128 + channel * 64 + c];
      AudioTensor x(rt, 64, count);
      audio_upload(x, planar);
      x = decoder.conv(x, "dec_in_proj");
      x = decoder.conv(x, "decoder.model.0");
#ifdef __CUDACC__
      rt.begin_layers("decoder.model.", 4, "Music3 audio", true, 1);
#endif
      for (int i = 0; i < 4; ++i) {
        if (hook)
          hook();
        auto p = "decoder.model." + std::to_string(i + 1) + ".block.";
#ifdef __CUDACC__
        rt.acquire_layer(i + 1, i + 2);
#endif
        decoder.snake(x, p + "0");
        x = decoder.conv(x, p + "1", 1, strides[i]);
        for (int j = 0, d = 1; j < 3; ++j, d *= 3)
          x = decoder.residual(std::move(x), p + std::to_string(j + 2) + ".block.", d);
#ifdef __CUDACC__
        rt.finish_layer();
#endif
      }
      decoder.snake(x, "decoder.model.5");
      x = decoder.conv(x, "decoder.model.6");
      audio_tanh(x);
      int begin = start * 512, finish = end * 512, offset = (start - left) * 512;
      if (x.channels != 1 || offset + finish - begin > x.length)
        throw std::runtime_error("MiniMax Music3 VAE tile extent mismatch");
      planar = audio_download(x);
      for (int t = begin; t < finish; ++t)
        output[size_t(t) * 2 + channel] = planar[offset + t - begin];
    }
  return output;
}
}
