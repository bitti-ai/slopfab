#include "backend.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace slopfab::imagesr {
namespace {
constexpr auto method = UpscaleMethod::kImageSr;

std::vector<int> positions(int length, int tile) {
  // 25% overlap with a final tile flush against the far edge.
  std::vector<int> out{0};
  const int last = length - tile;
  while (out.back() < last)
    out.push_back(std::min(last, out.back() + tile * 3 / 4));
  return out;
}

// PyTorch bicubic interpolation, align_corners=false, cubic coefficient -0.75.
// Replicate first to the tile extent, then extend that crop at the filter edges.
struct Filter {
  int index[4];
  float weight[4];

  Filter(int i, int scale, int tile, int remaining) {
    const float p = (i + .5f) / scale - .5f;
    const int first = int(std::floor(p)) - 1;
    for (int j = 0; j < 4; ++j) {
      index[j] = std::clamp(first + j, 0, std::min(tile, remaining) - 1);
      const float x = std::abs(p - (first + j));
      weight[j] = x <= 1 ? ((1.25f * x - 2.25f) * x) * x + 1
                         : ((-.75f * x + 3.75f) * x - 6) * x + 3;
    }
  }
};

Values crop(const PixelBuffer& input, int frames, int h, int w, int frame, int top, int left,
            int tile, int scale) {
  const int side = tile * scale;
  Values pixels(size_t(side) * side * 3);
  std::vector<Filter> horizontal;
  for (int x = 0; x < side; ++x)
    horizontal.emplace_back(x, scale, tile, w - left);
  for (int y = 0; y < side; ++y) {
    const Filter fy(y, scale, tile, h - top);
    for (int x = 0; x < side; ++x) {
      const auto& fx = horizontal[x];
      for (int c = 0; c < 3; ++c) {
        const auto* src = input.data() + ((size_t(c) * frames + frame) * h + top) * w + left;
        float value = 0;
        for (int i = 0; i < 4; ++i) {
          const auto* row = src + size_t(fy.index[i]) * w;
          float sum = 0;
          for (int j = 0; j < 4; ++j)
            sum += row[fx.index[j]] * fx.weight[j];
          value += sum * fy.weight[i];
        }
        pixels[(y * side + x) * 3 + c] = std::clamp(value, 0.f, 1.f) * 2 - 1;
      }
    }
  }
  return pixels;
}

void correct(Backend& backend, Values& latent, int side, Schedule step,
             const std::function<void()>& poll) {
  // Input patch order is (dy,dx,channel), output is (channel,dy,dx).
  Values patches(latent.size());
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x) {
      int token = (y / 2) * (side / 2) + x / 2, sub = (y % 2) * 2 + x % 2;
      for (int c = 0; c < 16; ++c)
        patches[token * 64 + sub * 16 + c] = latent[(y * side + x) * 16 + c] * latent_scale;
    }
  const auto prediction = backend.predict(patches, poll);
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x) {
      int token = (y / 2) * (side / 2) + x / 2, sub = (y % 2) * 2 + x % 2;
      for (int c = 0; c < 16; ++c) {
        const float v = prediction[token * 64 + c * 4 + sub];
        if (!std::isfinite(v))
          throw std::runtime_error("ImageSR: non-finite transformer output");
        latent[(y * side + x) * 16 + c] =
            (patches[token * 64 + sub * 16 + c] - step.timestep * v) / latent_scale;
      }
    }
}

Values window(int side, int start, int length) {
  Values weights(side, 1.f);
  for (int i = 0; i < side; ++i)
    if (i < side / 2 ? start > 0 : start < length - side)
      weights[i] = .5f - .5f * std::cos(6.283185307179586f * i / side);
  return weights;
}

struct ImageSr final : Upscaler {
  using Factory = std::unique_ptr<Backend> (*)(const std::string&, int, int);
  std::string checkpoint;
  Factory create;

  ImageSr(const std::string& path, Factory factory) : checkpoint(path), create(factory) {}

  PixelBuffer upscale(const PixelBuffer& input, int frames, int h, int w, const UpscaleOptions& o,
                      const std::function<bool(int, int)>& progress) override {
    const size_t count = upscale_output_elements(frames, h, w, method, o);
    const int scale = o.imagesr_scale, side = o.tile_size * 8, tile = side / scale;
    const int oh = h * scale, ow = w * scale;
    if (input.size() != count / scale / scale)
      throw std::invalid_argument("ImageSR: input buffer does not match RGB dimensions");
    for (float v : input)
      if (!std::isfinite(v))
        throw std::invalid_argument("ImageSR: non-finite input pixel");
    const auto ys = positions(h, tile), xs = positions(w, tile);
    const size_t tiles = ys.size() * xs.size() * frames;
    if (tiles > std::numeric_limits<int>::max() / 3)
      throw std::length_error("ImageSR: too many tiles");
    int done = 0;
    auto poll = [&] {
      if (progress && !progress(done, int(tiles * 3)))
        throw UpscaleCancelled();
    };
    poll();
    {
      SafeTensors model;
      model.open(checkpoint);
      validate_model(model);
    }
    const auto step = schedule(scale, o.imagesr_creativity);
    auto backend = create(upscale_vae_path(method, o), o.tile_size, o.device);
    std::vector<Values> latents;
    latents.reserve(tiles);
    for (int f = 0; f < frames; ++f)
      for (int y : ys)
        for (int x : xs) {
          latents.push_back(backend->encode(crop(input, frames, h, w, f, y, x, tile, scale)));
          ++done;
          poll();
        }
    backend->begin_transformer(checkpoint, step, o.imagesr_streaming);
    for (auto& latent : latents) {
      correct(*backend, latent, o.tile_size, step, poll);
      ++done;
      poll();
    }
    backend->end_transformer();

    PixelBuffer output(count, 0.f);
    const size_t plane = size_t(oh) * ow;
    Values weights(plane);
    size_t index = 0;
    for (int f = 0; f < frames; ++f) {
      for (int y : ys)
        for (int x : xs) {
          const auto decoded = backend->decode(latents[index]);
          latents[index++].clear();
          const int top = y * scale, left = x * scale;
          const auto wy = window(side, top, oh), wx = window(side, left, ow);
          for (int i = 0; i < std::min(side, oh - top); ++i)
            for (int j = 0; j < std::min(side, ow - left); ++j) {
              const size_t dst = size_t(top + i) * ow + left + j;
              const float weight = wy[i] * wx[j];
              if (!f)
                weights[dst] += weight;
              for (int c = 0; c < 3; ++c)
                output[(size_t(c) * frames + f) * plane + dst] +=
                    weight * decoded[(c * side + i) * side + j];
            }
          ++done;
          poll();
        }
      for (int c = 0; c < 3; ++c) {
        auto* dst = output.data() + (size_t(c) * frames + f) * plane;
        for (size_t i = 0; i < plane; ++i)
          dst[i] = std::clamp(dst[i] / weights[i], 0.f, 1.f);
      }
    }
    return output;
  }
};
} // namespace

std::unique_ptr<Upscaler> make_upscaler(const std::string& path, DeviceBackend backend) {
  switch (backend) {
#if SLOPFAB_WITH_CUDA
  case DeviceBackend::kCuda:
    return std::make_unique<ImageSr>(path, make_cuda);
#endif
#if SLOPFAB_WITH_VULKAN
  case DeviceBackend::kVulkan:
    return std::make_unique<ImageSr>(path, make_vulkan);
#endif
  default:
    throw std::invalid_argument("ImageSR: requested backend was not compiled in");
  }
}
} // namespace slopfab::imagesr
