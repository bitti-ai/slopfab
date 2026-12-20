#include "model.h"
#include "slopfab/int8_weight.h"
#include <stdexcept>

namespace slopfab::imagesr {
Schedule schedule(int scale, int creativity) {
  // Rows in the 26-timestep NidAll checkpoint, indexed by creativity.
  constexpr float times[] = {.005f, .01f, .015f, .02f, .025f, .035f, .05f, .07f, .086f,
                             .1f, .118f, .134f, .15f, .17f, .18f, .1885f, .207f, .21f,
                             .2255f, .244f, .27f, .278f, .3f, .312f, .346f, .38f};
  constexpr int rows[][9] = {{0, 2, 4, 5, 6, 7, 8, 9, 10},
                             {7, 8, 10, 11, 12, 14, 17, 20, 22},
                             {13, 15, 16, 18, 19, 21, 23, 24, 25}};
  if (scale != 1 && scale != 2 && scale != 4)
    throw std::invalid_argument("ImageSR scale must be 1, 2 or 4");
  if (creativity < 0 || creativity > 8)
    throw std::invalid_argument("ImageSR creativity must be 0..8");
  const int row = rows[scale / 2][creativity];
  return {row, times[row]};
}

void validate_model(const SafeTensors& file) {
  auto require = [&](const std::string& name, std::vector<int64_t> shape, DType type) {
    const auto* t = file.find(name);
    if (!t || t->shape != shape || t->dtype != type)
      throw std::invalid_argument("ImageSR 2.0: missing or incompatible tensor " + name);
  };
  auto linear = [&](const std::string& name, int out, int in, bool bias, bool quantized) {
    const auto key = name + ".weight";
    const bool i8 = quantized && file.find(key) && file.at(key).dtype == DType::kI8;
    require(key, {out, in}, i8 ? DType::kI8 : DType::kBF16);
    if (i8 && read_int8_weight(file, key, "ImageSR").rotation_group != 256)
      throw std::invalid_argument("ImageSR requires ConvRot-256: " + name);
    if (bias)
      require(name + ".bias", {out}, DType::kBF16);
    else if (file.find(name + ".bias"))
      throw std::invalid_argument("ImageSR: unexpected bias " + name);
  };
  linear("visual_embeddings.in_layer", width, 64, true, false);
  linear("out_layer.out_layer", 64, width, true, false);
  require("out_layer.modulation_table", {26, 2, width}, DType::kF32);
  for (int i = 0; i < blocks; ++i) {
    const auto p = prefix + std::to_string(i) + ".";
    require(p + "modulation_table", {26, 6, width}, DType::kF32);
    require(p + "xattn_bias_table", {26, width}, DType::kF32);
    require(p + "self_attention.query_norm.weight", {128}, DType::kBF16);
    require(p + "self_attention.key_norm.weight", {128}, DType::kBF16);
    linear(p + "self_attention.to_qkv", 3 * width, width, true, true);
    linear(p + "self_attention.out_layer", width, width, true, true);
    linear(p + "feed_forward.in_layer", 4 * width, width, false, true);
    linear(p + "feed_forward.out_layer", width, 4 * width, false, true);
  }
}

void validate_vae(const SafeTensors& file) {
  const auto* enc = file.find("encoder.conv_out.weight");
  const auto* dec = file.find("decoder.conv_in.weight");
  if (!enc || !dec || enc->shape != std::vector<int64_t>{32, 512, 3, 3} ||
      dec->shape != std::vector<int64_t>{512, 16, 3, 3})
    throw std::invalid_argument("ImageSR requires a FLUX.1 VAE (16 latent channels)");
}
} // namespace slopfab::imagesr
