#pragma once

#include "../dit/layer_stream.h"
#include "slopfab/vae/audio_primitives.h"

namespace slopfab::vae {

struct AudioSlice {
  std::string name;
  size_t count = 0;
};

// Retain just the mapping and the validated convolution descriptors.
// A normalized convolution must be folded before its first GPU use.
struct AudioLayers {
  explicit AudioLayers(size_t count) : weights(count) {
  }

  dit::LayerWeights weights;
  size_t floats = 0;
  size_t layer = 0;

  static void check(const TensorView& t, const std::vector<int64_t>& shape) {
    if (t.shape != shape ||
        (t.dtype != DType::kF32 && t.dtype != DType::kF16 && t.dtype != DType::kBF16))
      throw std::runtime_error("audio VAE: invalid shape or dtype for " + t.name);
  }

  AudioSlice add(const SafeTensors& file, const std::string& name,
                 const std::vector<int64_t>& shape) {
    const auto& t = file.at(name);
    check(t, shape);
    weights.add_float(layer, name, t);
    floats += size_t(t.numel());
    return {name, size_t(t.numel())};
  }

  AudioSlice conv(const SafeTensors& file, const std::string& name,
                  const std::vector<int64_t>& shape) {
    const auto key = name + ".weight";
    if (file.find(key))
      return add(file, key, shape);
    const auto v = file.at(key + "_v"), g = file.at(key + "_g");
    check(v, shape);
    check(g, {shape.at(0), 1, 1});
    weights.add(layer, key, nullptr, v.numel() * sizeof(float), [v, g, key, name](void* dst) {
      auto views = SafeTensors::borrowed({{key + "_v", v}, {key + "_g", g}}, {}, "audio");
      auto w = load_audio_conv_weights(views, name, v.shape, 0, false);
      std::memcpy(dst, w.weight.data(), w.weight.size() * sizeof(float));
    });
    floats += size_t(v.numel());
    return {key, size_t(v.numel())};
  }

  const float* get(const std::string& key) const {
    const auto* ptr = weights.find(key);
    if (!ptr)
      throw std::logic_error("audio VAE: unplanned tensor " + key);
    return static_cast<const float*>(ptr);
  }
};

} // namespace slopfab::vae
