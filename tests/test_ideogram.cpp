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

SLOPFAB_TEST(ideogram_plan_and_official_schedule) {
  slopfab::GenerateRequest r;
  r.model_family = "ideogram4.6";
  const auto p = slopfab::resolve_plan(r);
  CHECK(p.model.family == "ideogram4.6" && p.model.supports_references);
  CHECK(p.num_inference_steps == 12 && p.layout.num_audio_rows == 0);
  CHECK(p.layout.num_video_rows == 4096 && p.geometry.video_patch_dim() == 128);
  // Independent NormalDist inverse-CDF values for official V4_6_TURBO_12.
  CHECK_NEAR(p.video_sigmas[0], .9998766054240138, 1e-7);
  CHECK_NEAR(p.video_sigmas[1], .9910606280515916, 1e-7);
  CHECK_NEAR(p.video_sigmas[6], .8315389521699809, 1e-7);
  CHECK_NEAR(p.video_sigmas[11], .1801748679959131, 1e-7);
  CHECK_NEAR(p.video_sigmas[12], .000552778636923601, 1e-7);
  CHECK_NEAR(p.video_timesteps[1], 1 - p.video_sigmas[1], 1e-7);
  for (size_t i = 1; i < p.video_sigmas.size(); ++i)
    CHECK(p.video_sigmas[i] < p.video_sigmas[i - 1]);
  CHECK_NEAR(slopfab::ideogram::sigma_schedule(12, 512, 512)[6], .7772998611746912, 1e-7);
  CHECK_NEAR(slopfab::ideogram::sigma_schedule(12, 2048, 2048)[11], .23711001433310153, 1e-7);
  CHECK_NEAR(slopfab::ideogram::sigma_schedule(12, 4096, 4096)[11], .3053358834896609, 1e-7);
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
  slopfab::ideogram::append_rope(c, s, 2, 0, 0);
  CHECK(c.size() == 256 && s.size() == c.size());
  CHECK_NEAR(c[128], std::cos(1.), 1e-7);
  CHECK_NEAR(s[128], std::sin(1.), 1e-7);
  slopfab::ideogram::append_rope(c, s, 0, 2, 2);
  // Frequency 1 uses height, 2 uses width, 61 falls outside spatial sections.
  CHECK(c[256 + 1] == c[384 + 1]);
  CHECK(c[256 + 2] != c[384 + 2]);
  CHECK(c[256 + 61] == c[640 + 61]);
}

SLOPFAB_TEST(ideogram_reference_positions_follow_text) {
  std::vector<float> c, s;
  // Official Qwen-VL layout: text length 100, grids 2x3 and 3x2.
  // The intervening vision-start position makes the second start 104.
  slopfab::ideogram::append_rope(c, s, 0, 2, 3, 100);
  slopfab::ideogram::append_rope(c, s, 0, 3, 2, 104);
  const int positions[][3] = {{100,100,100}, {100,100,101}, {100,100,102},
                              {100,101,100}, {100,101,101}, {100,101,102},
                              {104,104,104}, {104,104,105}, {104,105,104},
                              {104,105,105}, {104,106,104}, {104,106,105}};
  for (int row = 0; row < 12; ++row)
    for (int j = 0; j < 128; ++j) {
      const int axis = j < 60 ? j % 3 : 0;
      const float angle = positions[row][axis] / std::pow(5000000.f, float(j) / 128.f);
      CHECK_NEAR(c[row * 128 + j], std::cos(angle), 1e-5);
      CHECK_NEAR(s[row * 128 + j], std::sin(angle), 1e-5);
    }
  std::vector<float> output_c, output_s;
  slopfab::ideogram::append_rope(output_c, output_s, 0, 1, 1);
  CHECK_NEAR(output_c[0], std::cos(65536.f), 1e-7);
  // Official float32 inverse-frequency and trig values at the output origin.
  // A double-precision negative power moves these enough to change BF16 RoPE.
  CHECK_NEAR(output_c[1], .16698557138442993, 2e-6);
  CHECK_NEAR(output_s[2], -.02787609025835991, 2e-6);
  CHECK_NEAR(output_s[26], -.24673451483249664, 2e-6);
}

SLOPFAB_TEST(ideogram_prompt_template_depends_on_references) {
  using slopfab::ideogram::format_prompt;
  CHECK(format_prompt("A vase", false) ==
        "<|im_start|>user\nA vase<|im_end|>\n<|im_start|>assistant\n");
  CHECK(format_prompt("Make it red", true) == "<|im_start|>user\nMake it red<|im_end|>\n");
  CHECK(format_prompt("{\"instruction_caption\":{}}", true) ==
        "<|im_start|>user\n{\"instruction_caption\":{}}<|im_end|>\n");
}
