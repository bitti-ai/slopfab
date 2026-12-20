#pragma once
#include "slopfab/safetensors.h"

namespace slopfab::imagesr {
constexpr int blocks = 50;
constexpr int width = 2560;
constexpr int heads = 20;
constexpr float latent_scale = 0.3611f;
constexpr const char* prefix = "visual_transformer_blocks.";

struct Schedule {
  int row;
  float timestep;
};

Schedule schedule(int scale, int creativity);
void validate_model(const SafeTensors& file);
void validate_vae(const SafeTensors& file);
} // namespace slopfab::imagesr
