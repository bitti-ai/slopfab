#include "harness.h"
#include "slopfab/ideogram.h"
#include "slopfab/model_profile.h"
#include "slopfab/pipeline.h"
#include "slopfab/generate.h"
#include "../src/ideogram/latent_norm.h"
#include <cmath>

namespace {
template <class Fn> bool rejected(Fn fn) {
  try {
    fn();
    return false;
  } catch (const std::exception&) {
    return true;
  }
}
}

SLOPFAB_TEST(ideogram_plan_and_inherited_schedule) {
  slopfab::GenerateRequest r;
  r.model_family = "ideogram4.6";
  const auto p = slopfab::resolve_plan(r);
  CHECK(p.model.family == "ideogram4.6" && p.model.supports_references);
  CHECK(p.num_inference_steps == 12 && p.layout.num_audio_rows == 0);
  CHECK(p.layout.num_video_rows == 4096 && p.geometry.video_patch_dim() == 128);
  // Independent NormalDist inverse-CDF values for upstream V4_TURBO_12.
  CHECK_NEAR(p.video_sigmas[0], .9998766054240138, 1e-7);
  CHECK_NEAR(p.video_sigmas[1], .9737474001954659, 1e-7);
  CHECK_NEAR(p.video_sigmas[6], .7673034623811014, 1e-7);
  CHECK_NEAR(p.video_sigmas[11], .22669070399055125, 1e-7);
  CHECK_NEAR(p.video_sigmas[12], .000552778636923601, 1e-7);
  CHECK_NEAR(p.video_timesteps[1], 1 - p.video_sigmas[1], 1e-7);
  for (size_t i = 1; i < p.video_sigmas.size(); ++i)
    CHECK(p.video_sigmas[i] < p.video_sigmas[i - 1]);
  r.negative_prompt = "bad";
  CHECK(rejected([&] {
    slopfab::resolve_plan(r);
  }));
  r.negative_prompt.clear();
  r.guidance_scale_set = true;
  CHECK(rejected([&] {
    slopfab::resolve_plan(r);
  }));
  r.guidance_scale = 1;
  r.canvas_width = 255;
  r.canvas_height = 256;
  CHECK(rejected([&] {
    slopfab::resolve_plan(r);
  }));
  r.canvas_width = r.canvas_height = 256;
  r.sampling.video_sigma_shift = 2;
  CHECK(rejected([&] {
    slopfab::resolve_plan(r);
  }));
  r.sampling.video_sigma_shift.reset();
  auto valid = slopfab::resolve_plan(r);
  slopfab::RunOptions options;
  options.attention_mode = slopfab::AttentionMode::kFlash2;
  slopfab::validate_generation_options(r, valid, options);
  options.sampler = slopfab::sampler::SamplerKind::kErSde;
  CHECK(rejected([&] {
    slopfab::validate_generation_options(r, valid, options);
  }));
}

SLOPFAB_TEST(ideogram_latent_conversion_and_reference_packing) {
  using namespace slopfab;
  std::vector<float> means(128), variances(128), values(4 * 128);
  for (int i = 0; i < 128; ++i) {
    means[i] = i / 128.f;
    variances[i] = .25f + i / 128.f;
  }
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = float(i) / 100;
  auto vae = SafeTensors::borrowed(
      {{"bn.running_mean",
        {"bn.running_mean", DType::kF32, {128}, means.data(), 128 * sizeof(float)}},
       {"bn.running_var",
        {"bn.running_var", DType::kF32, {128}, variances.data(), 128 * sizeof(float)}}},
      {}, "fixture");
  const auto flux = ideogram::convert_latents(values, vae, true);
  const auto back = ideogram::convert_latents(flux, vae, false);
  CHECK_CLOSE(values, back, 2e-6, "Ideogram/FLUX latent conversion round trip");
  // dy=1, dx=0, c=7: Ideogram index 71 maps to FLUX index 30.
  CHECK_NEAR(flux[30],
             (values[71] * ideogram::latent_scale[71] + ideogram::latent_shift[71] - means[30]) /
                 std::sqrt(variances[30] + 1e-4f),
             1e-6);
  // Label the underlying 4x4 grid by y,x,c and ensure repatching preserves it.
  for (int y = 0; y < 4; ++y)
    for (int x = 0; x < 4; ++x)
      for (int c = 0; c < 32; ++c)
        values[((y / 2) * 2 + x / 2) * 128 + ((y % 2) * 2 + x % 2) * 32 + c] =
            float((y * 4 + x) * 32 + c);
  auto packed = ideogram::pack_reference(values, 2, 2);
  for (int i = 0; i < 512; ++i)
    CHECK(packed[i] == float(i));
  CHECK(rejected([&] {
    ideogram::pack_reference(values, 1, 4);
  }));
}

SLOPFAB_TEST(ideogram_edit_dimensions_and_reference_budget) {
  using namespace slopfab;
  GenerateRequest r;
  r.model_family = "ideogram4.6";
  r.image_edit.image =
      std::make_shared<RGBImage>(RGBImage{271, 319, std::vector<uint8_t>(271 * 319 * 3)});
  r.image_edit.width = 271;
  r.image_edit.height = 319;
  r.image_edit.strength = .5f;
  const auto plan = resolve_plan(r);
  CHECK(plan.canvas_width == 272 && plan.canvas_height == 320 && plan.num_inference_steps == 6);
  r.reference_image_paths.push_back("other.png");
  CHECK(rejected([&] {
    resolve_plan(r);
  }));
  const auto sizes =
      ideogram::reference_sizes({RGBImage{4096, 4096, {}}, RGBImage{4096, 4096, {}}});
  int tokens = 0;
  for (const auto& size : sizes) {
    CHECK(size.first % 32 == 0 && size.second % 32 == 0);
    tokens += (size.first / 32) * (size.second / 32);
  }
  CHECK(tokens <= ideogram::max_reference_tokens);
  const auto wide = ideogram::reference_sizes({RGBImage{8192, 2048, {}}, RGBImage{8192, 2048, {}}});
  for (const auto& size : wide)
    CHECK_NEAR(double(size.first) / size.second, 4., .1);
  CHECK(rejected([] {
    ideogram::validate_dimensions(256, 2048, true);
  }));
  CHECK(rejected([] {
    ideogram::validate_dimensions(8192, 8192, true);
  }));
  ideogram::validate_dimensions(8192, 2048, true);
}

SLOPFAB_TEST(ideogram_rejects_minimax_text_encoder) {
  using namespace slopfab;
  auto encoder = SafeTensors::borrowed(
      {{"model.embed_tokens.weight",
        {"model.embed_tokens.weight", DType::kI8, {151936, 5120}, nullptr, 151936ULL * 5120}}},
      {}, "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors");
  CHECK(rejected([&] {
    ideogram::text_prefix(encoder);
  }));
}

SLOPFAB_TEST(ideogram_rotary_text_and_spatial_axes) {
  std::vector<float> c, s;
  slopfab::ideogram::append_rope(c, s, 2, 0, 0, 0);
  CHECK(c.size() == 256 && s.size() == c.size());
  CHECK_NEAR(c[128], std::cos(1.), 1e-7);
  CHECK_NEAR(s[128], std::sin(1.), 1e-7);
  slopfab::ideogram::append_rope(c, s, 0, 2, 2, 0);
  // Frequency 1 uses height, 2 uses width, 61 falls outside spatial sections.
  CHECK(c[256 + 1] == c[384 + 1]);
  CHECK(c[256 + 2] != c[384 + 2]);
  CHECK(c[256 + 61] == c[640 + 61]);
}

SLOPFAB_TEST(ideogram_reference_positions_share_output_patch_units) {
  std::vector<float> output_c, output_s, ref_c, ref_s;
  slopfab::ideogram::append_rope(output_c, output_s, 0, 6, 8, 0);
  slopfab::ideogram::append_rope(ref_c, ref_s, 0, 3, 4, 1);
  // Each 4x4 reference patch spans two 2x2 output patches in each axis.
  // Their spatial positions must align across the complete image extent.
  for (int y = 0; y < 3; ++y)
    for (int x = 0; x < 4; ++x) {
      const int reference_row = y * 4 + x;
      const int output_row = (2 * y) * 8 + 2 * x;
      for (int j = 0; j < 60; ++j)
        if (j % 3 != 0) {
          CHECK(ref_c[reference_row * 128 + j] == output_c[output_row * 128 + j]);
          CHECK(ref_s[reference_row * 128 + j] == output_s[output_row * 128 + j]);
        }
    }
  // Image-plane identities remain distinct even at aligned spatial positions.
  CHECK(ref_c[0] != output_c[0]);
  std::vector<float> second_c, second_s;
  slopfab::ideogram::append_rope(second_c, second_s, 0, 3, 4, 2);
  CHECK(second_c[0] != ref_c[0]);
  CHECK(second_c[128 + 2] == ref_c[128 + 2]);
}
