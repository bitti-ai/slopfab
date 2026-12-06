#pragma once
#include "slopfab/image.h"
#include "slopfab/safetensors.h"
#include <array>
#include <utility>
#include <vector>

namespace slopfab {
struct GenerateRequest;
struct GeneratePlan;
GeneratePlan resolve_ideogram_plan(const GenerateRequest&);

namespace ideogram {
constexpr int text_width = 53248;
constexpr int max_text_tokens = 4096;
constexpr int max_reference_tokens = 20480;
constexpr std::array<int, 13> text_layers = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35};
bool is_transformer(const SafeTensors&);
void validate_transformer(const SafeTensors&);
std::string text_prefix(const SafeTensors&);
void validate_vae(const SafeTensors&);
// V4_6_TURBO_12 noise fractions; model time is 1-sigma.
std::vector<float> sigma_schedule(int steps, int width, int height);
std::string format_prompt(const std::string& prompt, bool has_references);
void validate_dimensions(int width, int height, bool output);
std::vector<std::pair<int, int>> reference_sizes(const std::vector<RGBImage>&);
// Ideogram uses [dy,dx,c] and its own statistics; FLUX.2 uses [c,dy,dx] and BN.
std::vector<float> convert_latents(const std::vector<float>&, const SafeTensors& vae, bool to_flux);
std::vector<float> pack_reference(const std::vector<float>&, int height, int width);
// reference_start < 0 selects the output image plane at 65536. References
// start after text, then advance by max(grid_height, grid_width) + 1 per image.
void append_rope(std::vector<float>& cosine, std::vector<float>& sine, int text_tokens, int height,
                 int width, int reference_start = -1);
}
}
