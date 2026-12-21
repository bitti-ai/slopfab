// The C ABI, exercised through the DLL.
//
// This binary links slopfab_c and nothing else, which is the point: it is the
// only test in the tree whose subject is the *module* rather than the code. A
// missing export, a mangled name, a calling convention the two sides disagree
// about, or a struct they lay out differently would all pass a test that
// compiled capi.cpp into itself, and fail here — which is where a Rust or C#
// consumer would meet them.
//
// Only small synthetic file fixtures are read; nothing touches the GPU. Everything up to the
// plan is arithmetic, and the generation entry points are called only on the
// paths that reject their arguments before any work starts: a test that
// actually generated would need 34 GB of weights and several minutes.

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <limits>
#include <condition_variable>
#include <mutex>

#include "harness.h"
#include "slopfab/capi.h"
#include "refmod_fixture.h"
#include "latent_fixture.h"
#include "lcs_fixture.h"

SLOPFAB_TEST(capi_image_snapback_setting) {
  auto* request = slopfab_request_create();
  CHECK(slopfab_request_set_image_snapback(nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_image_snapback(request, 2) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_image_snapback(request, -2) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_image_snapback(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_image_snapback(request, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_image_snapback(request, -1) == SLOPFAB_OK);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_regenerated_overlap_validates_and_resets) {
  LatentFixture fixture; fixture.write(192);
  auto* request = slopfab_request_create();
  CHECK(slopfab_request_set_continuation_regenerate_frames(nullptr,17) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_continuation_regenerate_frames(request,18) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_continuation_regenerate_frames(request,-17) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_continuation_regenerate_frames(request,17) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request,&plan) != SLOPFAB_OK);
  CHECK(slopfab_request_set_continuation_file(request,fixture.path.string().c_str(),39) == SLOPFAB_OK);
  CHECK(slopfab_request_set_resolution(request,64,32) == SLOPFAB_OK);
  CHECK(slopfab_request_set_continuation_lock_overlap(request,1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request,&plan) == SLOPFAB_OK);
  CHECK(slopfab_request_clear_continuation(request) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request,&plan) == SLOPFAB_OK);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_preview_is_optional_and_does_not_change_plan) {
  CHECK(slopfab_request_set_preview(nullptr,nullptr,nullptr,nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  auto* request = slopfab_request_create();
  CHECK(request != nullptr);
  slopfab_plan before{}, after{};
  CHECK(slopfab_resolve_plan(request,&before) == SLOPFAB_OK);
  auto callback = +[](const slopfab_preview*, void*) {};
  CHECK(slopfab_request_set_preview(request,"missing-taeh3.safetensors",callback,nullptr) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request,&after) == SLOPFAB_OK);
  CHECK(after.aligned_frames == before.aligned_frames);
  CHECK(after.canvas_width == before.canvas_width && after.canvas_height == before.canvas_height);
  CHECK(slopfab_request_set_preview(request,nullptr,nullptr,nullptr) == SLOPFAB_OK);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_lcs_settings_snapshot_and_mask) {
  auto* request = slopfab_request_create();
  LcsFixture fixture;
  fixture.write();
  const auto path = fixture.path.string();
  CHECK(slopfab_request_set_lcs(nullptr, path.c_str(), "{}") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_lcs(request, path.c_str(), "{\"strength\":0.5}") == SLOPFAB_OK);
  CHECK(slopfab_request_set_lcs(request, path.c_str(), "{\"typo\":1}") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_lcs(request, path.c_str(), "{\"strength\":true}") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_lcs(request, path.c_str(), "{broken") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_lcs(request, path.c_str(), "{\"sharpness\":1}") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  std::filesystem::remove(fixture.path); // immutable request snapshot owns the tensors
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  const size_t plane = size_t(plan.latent_height / 2) * size_t(plan.latent_width / 2);
  std::vector<float> mask(plane, .5f);
  CHECK(slopfab_request_set_lcs_mask(request, mask.data(), mask.size()) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  mask[0] = 2;
  CHECK(slopfab_request_set_lcs_mask(request, mask.data(), mask.size()) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(slopfab_request_set_lcs_mask(request, nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  const float one = 1;
  CHECK(slopfab_request_set_lcs_mask(request, &one, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_lcs(request, nullptr, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_lcs_calibration_cancel_and_busy) {
  auto* request = slopfab_request_create();
  LcsFixture fixture;
  CHECK(slopfab_request_set_model_path(request, SLOPFAB_MODEL_VIDEO_VAE, "missing-vae") ==
        SLOPFAB_OK);
  CHECK(slopfab_lcs_calibrate(nullptr, fixture.path.string().c_str(), 8, 64, nullptr, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_lcs_calibrate(request, fixture.path.string().c_str(), 7, 64, nullptr, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  auto cancel = [](int32_t done, int32_t total, void* user) -> int {
    CHECK(done == 0 && total == 24);
    CHECK(slopfab_lcs_calibrate(static_cast<slopfab_request*>(user), "unused", 8, 64, nullptr,
                                nullptr) == SLOPFAB_ERR_BUSY);
    return 1;
  };
  CHECK(slopfab_lcs_calibrate(request, fixture.path.string().c_str(), 8, 64, cancel, request) ==
        SLOPFAB_ERR_CANCELLED);
  CHECK(!std::filesystem::exists(fixture.path));
  CHECK(slopfab_lcs_calibrate(request, fixture.path.string().c_str(), 8, 64, cancel, request) ==
        SLOPFAB_ERR_CANCELLED);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_sampling_callback) {
  auto* request = slopfab_request_create();
  auto hook = [](const slopfab_sampling_step*, void*) -> int {
    return 0;
  };
  CHECK(slopfab_request_set_sampling_callback(nullptr, hook, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_sampling_callback(request, hook, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_request_set_sampling_callback(request, nullptr, nullptr) == SLOPFAB_OK);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_upscaler_options) {
  auto* request = slopfab_request_create();
  CHECK(slopfab_request_set_upscaler(request, 999, "weights.safetensors", 128, 10, 10) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_upscaler(request, 0, "", 128, 10, 10) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_upscaler(nullptr, SLOPFAB_UPSCALE_REALESRGAN, "weights.safetensors",
                                     128, 10, 10) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_upscaler(request, SLOPFAB_UPSCALE_REALESRGAN, nullptr, 128, 10, 10) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_upscaler(request, SLOPFAB_UPSCALE_REALESRGAN, "weights.safetensors", -1,
                                     10, 10) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_upscaler(request, SLOPFAB_UPSCALE_REALESRGAN, "weights.safetensors",
                                     128, 257, 10) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_upscaler(request, SLOPFAB_UPSCALE_REALESRGAN, "weights.safetensors",
                                     128, 10, 10) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK); // does not read the checkpoint
  const uint8_t rgb[] = {10, 20, 30};
  CHECK(slopfab_request_set_image_edit_rgb24(request, rgb, 3, 1, 1, 3, 0, 0, 1, 1, 1, 0) ==
        SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_upscaler(request, SLOPFAB_UPSCALE_REALESRGAN, "", 128, 10, 10) ==
        SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_seedvr2_validation) {
  auto* request = slopfab_request_create();
  CHECK(slopfab_request_set_upscaler(request, SLOPFAB_UPSCALE_SEEDVR2, "missing", 256, 10, 10) == SLOPFAB_OK);
  CHECK(slopfab_request_set_upscaler(request, SLOPFAB_UPSCALE_SEEDVR2, "missing", 64, 10, 10) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_seedvr2_options(request, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  uint64_t count = 99;
  CHECK(slopfab_seedvr2_upscale(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &count) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(count == 0);
  CHECK(slopfab_seedvr2_upscale_backend(nullptr, 1, nullptr, nullptr, nullptr, nullptr, nullptr, &count) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  slopfab_seedvr2_options o{};
  o.struct_size = sizeof(o);
  o.transformer_path = "missing.safetensors";
  o.vae_path = "missing.safetensors";
  o.width = o.height = 16; o.segment_frames = 2; o.vae_tile = 128;
  auto read = [](void*, float*, uint64_t) -> int { return 0; };
  auto write = [](void*, const float*, uint64_t) -> int { return 0; };
  CHECK(slopfab_seedvr2_upscale(&o, read, write, nullptr, nullptr, nullptr, &count) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  o.segment_frames = 5; o.struct_size--;
  CHECK(slopfab_seedvr2_upscale(&o, read, write, nullptr, nullptr, nullptr, &count) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  o.struct_size = sizeof(o); o.segment_frames = 5;
  CHECK(slopfab_seedvr2_upscale_backend(&o, 2, read, write, nullptr, nullptr, nullptr, &count) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(count == 0);
  CHECK(slopfab_request_set_seedvr2_options(request, &o) == SLOPFAB_OK);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_image_edit_snapshot_validation_and_clear) {
  auto* request = slopfab_request_create();
  std::vector<uint8_t> pixels(40 * 33 * 3, 123); // padded rows, visible width 35
  CHECK(slopfab_request_set_image_edit_rgb24(request, pixels.data(), pixels.size(), 35, 33, 40 * 3,
                                             15, 16, 2, 2, .5f, 1) == SLOPFAB_OK);
  pixels.clear();
  pixels.shrink_to_fit();
  slopfab_plan plan{};
  CHECK(slopfab_request_set_steps(request, 10) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 64 && plan.canvas_height == 64);
  CHECK(plan.aligned_frames == 1 && plan.num_model_evaluations == 5);
  CHECK(slopfab_request_set_image_edit_rgb24(request, nullptr, 0, 35, 33, 105, 0, 0, 1, 1, 1, 0) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 64 && plan.num_model_evaluations == 5);
  CHECK(slopfab_request_set_image_edit_path(request, "", 0, 0, 1, 1, 1, 0) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_clear_image_edit(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_clear_image_edit(request) == SLOPFAB_OK);
  CHECK(slopfab_request_set_resolution(request, 32, 32) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 1 && plan.num_model_evaluations == 10);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_image_edit_pixel_mask_snapshot_validation_and_reset) {
  auto* request = slopfab_request_create();
  std::vector<uint8_t> pixels(35 * 33 * 3, 123);
  std::vector<uint8_t> mask(40 * 32 + 35, 0); // no final-row padding
  mask.back() = 128;
  const auto set_mask = [&] {
    return slopfab_request_set_image_edit_mask_u8(request, mask.data(), mask.size(), 35, 33, 40);
  };
  CHECK(set_mask() == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_image_edit_mask_u8(nullptr, mask.data(), mask.size(), 35, 33, 40) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  const auto set_source = [&] {
    return slopfab_request_set_image_edit_rgb24(request, pixels.data(), pixels.size(), 35, 33,
                                               35 * 3, 0, 0, 32, 32, .5f, 0);
  };
  const auto description = [&] {
    char* text = nullptr;
    CHECK(slopfab_describe_plan(request, &text) == SLOPFAB_OK);
    std::string result(text ? text : "");
    slopfab_free_string(text);
    return result;
  };
  CHECK(set_source() == SLOPFAB_OK);
  CHECK(set_mask() == SLOPFAB_OK);
  const auto masked = description();
  CHECK(masked.find("pixel mask (U8 coverage)") != std::string::npos);
  // Destroy the caller's only selected pixel. The DLL must keep its snapshot.
  mask.back() = 0;
  CHECK(description() == masked);
  CHECK(set_mask() == SLOPFAB_ERR_INVALID_ARGUMENT);
  // Nonzero row padding must not turn an empty selection into a valid mask.
  mask[35] = 255;
  CHECK(set_mask() == SLOPFAB_ERR_INVALID_ARGUMENT);
  mask.back() = 255;
  CHECK(slopfab_request_set_image_edit_mask_u8(request, nullptr, mask.size(), 35, 33, 40) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_image_edit_mask_u8(request, mask.data(), mask.size() - 1, 35, 33, 40) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  for (size_t stride : {size_t(0), size_t(34), std::numeric_limits<size_t>::max()})
    CHECK(slopfab_request_set_image_edit_mask_u8(request, mask.data(), mask.size(), 35, 33, stride) ==
          SLOPFAB_ERR_INVALID_ARGUMENT);
  for (int width : {-1, 0, 34, 36, std::numeric_limits<int>::max()})
    CHECK(slopfab_request_set_image_edit_mask_u8(request, mask.data(), mask.size(), width, 33, 40) ==
          SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_image_edit_mask_u8(request, mask.data(), mask.size(), 35, 32, 40) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_image_edit_invert_mask(request, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(description() == masked); // all failures leave the prior mask/settings intact
  CHECK(slopfab_request_clear_image_edit_mask(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_clear_image_edit_mask(request) == SLOPFAB_OK);
  CHECK(description().find("box 0,0,32,32") != std::string::npos);
  CHECK(slopfab_request_set_image_edit_invert_mask(request, 1) == SLOPFAB_OK);
  CHECK(set_mask() == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(description().find("outpaint") != std::string::npos);
  CHECK(slopfab_request_set_image_edit_invert_mask(request, 0) == SLOPFAB_OK);
  CHECK(set_mask() == SLOPFAB_OK);
  CHECK(set_source() == SLOPFAB_OK);
  CHECK(description().find("pixel mask") == std::string::npos);
  CHECK(set_mask() == SLOPFAB_OK);
  mask.clear();
  mask.shrink_to_fit();
  CHECK(description() == masked);
  CHECK(slopfab_request_clear_image_edit(request) == SLOPFAB_OK);
  CHECK(slopfab_request_clear_image_edit_mask(request) == SLOPFAB_OK);
  CHECK(set_source() == SLOPFAB_OK);
  CHECK(description().find("pixel mask") == std::string::npos);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_dmad_image_edits_and_outpainting) {
  auto* request = slopfab_request_create();
  std::vector<uint8_t> pixels(64 * 64 * 3, 123);
  for (const int backend : {SLOPFAB_INFERENCE_CUDA, SLOPFAB_INFERENCE_VULKAN}) {
    CHECK(slopfab_request_set_inference_backend(request, backend) == SLOPFAB_OK);
    CHECK(slopfab_request_set_schedule(request, SLOPFAB_SCHEDULE_DMAD_4STEP) == SLOPFAB_OK);
    for (const float strength : {1.f, .5f, .01f}) {
      CHECK(slopfab_request_set_image_edit_rgb24(request, pixels.data(), pixels.size(), 64, 64,
                                                 64 * 3, 17, 17, 32, 32, strength, 0) == SLOPFAB_OK);
      for (const int invert : {0, 1}) {
        CHECK(slopfab_request_set_image_edit_invert_mask(request, invert) == SLOPFAB_OK);
        slopfab_plan plan{};
        CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
        CHECK(plan.aligned_frames == 1);
        CHECK(plan.num_model_evaluations == (strength == 1 ? 4 : strength == .5f ? 2 : 1));
      }
    }
  }
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_latent_upscaler_options) {
  auto* request = slopfab_request_create();
  CHECK(slopfab_request_set_latent_upscaler(nullptr, "missing", 2, 1) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_latent_upscaler(request, nullptr, 2, 1) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_latent_upscaler(request, "missing", 2, 2) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  for (float scale : {0.0f, 4.1f, std::numeric_limits<float>::quiet_NaN()})
    CHECK(slopfab_request_set_latent_upscaler(request, "missing", scale, 1) ==
          SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_latent_upscaler(request, "missing", 2, 1) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  const uint8_t rgb[] = {10, 20, 30};
  CHECK(slopfab_request_set_image_edit_rgb24(request, rgb, 3, 1, 1, 3, 0, 0, 1, 1, 1, 0) ==
        SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_latent_upscaler(request, "", 2, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_outpaint_validates_preserved_box_and_resets_on_new_source) {
  auto* request = slopfab_request_create();
  CHECK(slopfab_request_set_image_edit_invert_mask(nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_image_edit_invert_mask(request, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  std::vector<uint8_t> pixels(64 * 64 * 3, 123);
  CHECK(slopfab_request_set_outpaint_blend_overlap(nullptr, 9) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_outpaint_blend_overlap(request, 9) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_outpaint_langevin_steps(nullptr, 5) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_outpaint_langevin_steps(request, 5) == SLOPFAB_ERR_INVALID_ARGUMENT);
  const auto set_edit = [&](int feather) {
    return slopfab_request_set_image_edit_rgb24(request, pixels.data(), pixels.size(), 64, 64,
                                               64 * 3, 16, 16, 32, 32, 1, feather);
  };
  CHECK(set_edit(1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_image_edit_invert_mask(request, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(set_edit(0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_image_edit_invert_mask(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_image_edit_invert_mask(request, 2) == SLOPFAB_ERR_INVALID_ARGUMENT);
  char* description = nullptr;
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(std::string(description).find("outpaint (preserve box)") != std::string::npos);
  CHECK(std::string(description).find("blend overlap 9") != std::string::npos);
  CHECK(std::string(description).find("Langevin steps 5") != std::string::npos);
  slopfab_free_string(description);
  CHECK(slopfab_request_set_outpaint_langevin_steps(request, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_outpaint_langevin_steps(request, 100) == SLOPFAB_OK);
  for (int invalid : {-1, 101})
    CHECK(slopfab_request_set_outpaint_langevin_steps(request, invalid) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_outpaint_blend_overlap(request, 51) == SLOPFAB_OK);
  for (int invalid : {0, 2, 52})
    CHECK(slopfab_request_set_outpaint_blend_overlap(request, invalid) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(std::string(description).find("blend overlap 51") != std::string::npos);
  CHECK(std::string(description).find("Langevin steps 100") != std::string::npos);
  slopfab_free_string(description);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 64 && plan.canvas_height == 64 && plan.aligned_frames == 1);
  CHECK(set_edit(0) == SLOPFAB_OK);
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(std::string(description).find("outpaint") == std::string::npos);
  slopfab_free_string(description);
  CHECK(slopfab_request_set_image_edit_invert_mask(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(std::string(description).find("blend overlap 9") != std::string::npos);
  CHECK(std::string(description).find("Langevin steps 5") != std::string::npos);
  slopfab_free_string(description);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_video_transition) {
  auto* request = slopfab_request_create();
  CHECK(slopfab_request_set_video_transition(nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_video_transition(request, 3) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_video_transition(request, 1) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request, &plan) != SLOPFAB_OK);
  slopfab_reference_video* video = nullptr;
  CHECK(slopfab_reference_video_create(2, &video) == SLOPFAB_OK);
  const uint8_t pixels[] = {10, 20, 30, 255};
  CHECK(slopfab_reference_video_append_rgba8(video, pixels, 4, 1, 1, 4, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_add_reference_video(request, video) == SLOPFAB_OK);
  CHECK(slopfab_request_set_resolution(request, 64, 32) == SLOPFAB_OK);
  CHECK(slopfab_request_set_frames(request, 39) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 39);
  CHECK(slopfab_request_set_video_transition(request, 2) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) != SLOPFAB_OK);
  CHECK(slopfab_request_add_reference_video(request, video) == SLOPFAB_OK);
  slopfab_reference_video_destroy(video); // request owns both snapshots
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 39);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_vulkan_arithmetic_policy) {
  auto* request = slopfab_request_create();
  CHECK(request != nullptr);
  CHECK(slopfab_request_set_vulkan_arithmetic(nullptr, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_vulkan_arithmetic(request, 42) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_vulkan_arithmetic(request, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) ==
        SLOPFAB_OK);
  CHECK(std::strlen(slopfab_last_error()) == 0);
  CHECK(slopfab_request_set_vulkan_arithmetic(request, SLOPFAB_VULKAN_ARITHMETIC_EXACT) ==
        SLOPFAB_OK);
  CHECK(slopfab_request_set_vulkan_arithmetic(request, -1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_disabled_cuda_reports_unavailable) {
#if !SLOPFAB_TEST_WITH_CUDA
  CHECK(slopfab_cuda_set_version(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_cuda_set_version("invalid") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_cuda_set_version("auto") == SLOPFAB_ERR_RUNTIME);
  CHECK(std::strstr(slopfab_last_error(), "disabled") != nullptr);
  int32_t major = -1;
  CHECK(slopfab_cuda_loaded_major(&major) == SLOPFAB_ERR_RUNTIME);
  CHECK(major == 0);
  CHECK(slopfab_cuda_loaded_major(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
#else
  CHECK(slopfab_cuda_set_version(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
#endif
}

SLOPFAB_TEST(capi_prepare_lora_grid) {
  CHECK(slopfab_prepare_lora_grid(nullptr, 2, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_prepare_lora_grid("", 2, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_prepare_lora_grid("unused", 0, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_prepare_lora_grid("unused", -1, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_prepare_lora_grid("unused", 2688, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(std::strstr(slopfab_last_error(), "reserved must be zero") != nullptr);
  CHECK(slopfab_prepare_lora_grid("unused", 2688, -1) == SLOPFAB_ERR_INVALID_ARGUMENT);

  struct Fixture {
    std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("slopfab-capi-grid-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::path adapter = dir / "adapter.safetensors";
    std::filesystem::path companion = dir / "h3_silu_temb_grid.safetensors";

    Fixture() {
      std::filesystem::create_directory(dir);
    }

    ~Fixture() {
      std::error_code ec;
      std::filesystem::remove(adapter, ec);
      std::filesystem::remove(companion, ec);
      std::filesystem::remove(dir, ec);
    }

    void write(const std::filesystem::path& path, std::string header,
               const std::vector<float>& values) {
      while (header.size() % 8)
        header += ' ';
      const uint64_t length = header.size();
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(&length), 8);
      out.write(header.data(), static_cast<std::streamsize>(header.size()));
      out.write(reinterpret_cast<const char*>(values.data()),
                static_cast<std::streamsize>(values.size() * sizeof(float)));
      if (!out)
        throw std::runtime_error("cannot write DLL grid fixture");
    }

    std::string bytes() const {
      std::ifstream in(adapter, std::ios::binary);
      return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }
  } fixture;

  const auto path = fixture.adapter.u8string();
  CHECK(slopfab_prepare_lora_grid(path.c_str(), 2, 0) == SLOPFAB_ERR_RUNTIME);
  CHECK(std::strlen(slopfab_last_error()) > 0);
  fixture.write(fixture.adapter, R"({"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
                {42.0f});
  const auto original = fixture.bytes();
  CHECK(slopfab_prepare_lora_grid(path.c_str(), 2, 0) == SLOPFAB_ERR_RUNTIME);
  CHECK(fixture.bytes() == original); // Missing local grid never rewrites the adapter.
  fixture.write(fixture.companion,
                R"({"silu_t_emb_grid":{"dtype":"F32","shape":[1025,2],"data_offsets":[0,8200]}})",
                std::vector<float>(2050, .5f));
  CHECK(slopfab_prepare_lora_grid(path.c_str(), 3, 0) == SLOPFAB_ERR_RUNTIME);
  CHECK(fixture.bytes() == original); // Shape failure is transactional too.
  CHECK(slopfab_prepare_lora_grid(path.c_str(), 2, 0) == SLOPFAB_OK);
  CHECK(std::strlen(slopfab_last_error()) == 0);
  const auto embedded = fixture.bytes();
  CHECK(embedded.size() >= original.size() + 8200);
  uint64_t header_bytes = 0;
  std::memcpy(&header_bytes, embedded.data(), sizeof(header_bytes));
  const bool valid_payload =
      header_bytes <= embedded.size() - 8 && embedded.size() - 8 - header_bytes == 8204;
  CHECK(valid_payload);
  if (valid_payload) {
    const auto* payload = embedded.data() + 8 + header_bytes;
    CHECK(std::memcmp(payload, original.data() + original.size() - 4, 4) == 0);
    const std::vector<float> grid(2050, .5f);
    CHECK(std::memcmp(payload + 4, grid.data(), 8200) == 0);
  }
  std::filesystem::remove(fixture.companion);
  CHECK(slopfab_prepare_lora_grid(path.c_str(), 2, 0) == SLOPFAB_OK);
  CHECK(slopfab_prepare_lora_grid(path.c_str(), 2, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(fixture.bytes() ==
        embedded); // Neither repeated preparation nor a rejected option rewrites it.
}

SLOPFAB_TEST(capi_motion_cache_validation_and_atomic_setter) {
  auto* request = slopfab_request_create();
  CHECK(request != nullptr);
  CHECK(slopfab_request_set_reference_cache(nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_reference_cache(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_reference_cache(request, 2) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_reference_cache(request, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_motion_cache(nullptr, 1, .15f, 1, 4, 2, .15f, .95f, 8, 0) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_motion_cache(request, 1, .15f, 1, 4, 2, .15f, .95f, 8, 0) ==
        SLOPFAB_OK);
  CHECK(slopfab_request_set_motion_cache(request, 1, std::numeric_limits<float>::quiet_NaN(), 1, 4,
                                         2, .15f, .95f, 8, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_motion_cache(request, 1, .15f, 1, 4, 2, .95f, .15f, 8, 0) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  char* description = nullptr;
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(description && std::strstr(description, "MotionCache") &&
        std::strstr(description, "threshold 0.150"));
  slopfab_free_string(description);
  CHECK(slopfab_request_set_motion_cache(request, 0, .15f, 1, 4, 2, .15f, .95f, 8, 0) ==
        SLOPFAB_OK);
  description = nullptr;
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(description && !std::strstr(description, "MotionCache"));
  slopfab_free_string(description);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_latent_bridge_snapshot_and_references) {
  LatentFixture left, right;
  left.write(73);
  right.write(56);
  auto* request = slopfab_request_create();
  RefModFixture reference;
  reference.write();
  CHECK(slopfab_request_add_refmod(request, reference.path.string().c_str(), 1, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_latent_bridge_files(request, left.path.string().c_str(),
                                                right.path.string().c_str(), 17, 34,
                                                22) == SLOPFAB_OK);
  CHECK(slopfab_request_set_frames(request, 13) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 158 && plan.latent_frames == 37);
  CHECK(slopfab_request_set_latent_bridge_files(request, left.path.string().c_str(),
                                                right.path.string().c_str(), 17, 51,
                                                22) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_latent_bridge_files(request, left.path.string().c_str(),
                                                right.path.string().c_str(), 1, 17,
                                                22) == SLOPFAB_ERR_INVALID_ARGUMENT);
  std::filesystem::remove(left.path);
  std::filesystem::remove(right.path);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 158);
  char* description = nullptr;
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(description && std::string(description).find("refmod") != std::string::npos);
  slopfab_free_string(description);
  CHECK(slopfab_request_set_still_image(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_still_image(request, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_synthetic_latents(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_synthetic_latents(request, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_clear_latent_bridge(request) == SLOPFAB_OK);
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(description && std::string(description).find("refmod") != std::string::npos);
  slopfab_free_string(description);
  CHECK(slopfab_request_clear_latent_bridge(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_latent_bridge_generations(request, nullptr, nullptr, 17, 17, 22) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_keystone_snapshot_lifecycle) {
  LatentFixture source, invalid;
  source.write(39);
  invalid.write(39, false);
  auto* request = slopfab_request_create();
  const auto path = source.path.string();
  CHECK(slopfab_request_set_keystone_file(nullptr, path.c_str(), 1, 4) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_keystone_generation(request, nullptr, 1, 4) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_clear_keystone(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_continuation_file(request, path.c_str(), 22) == SLOPFAB_OK);
  CHECK(slopfab_request_set_frames(request, 17) == SLOPFAB_OK);
  CHECK(slopfab_request_set_keystone_file(request, path.c_str(), 1, 4) == SLOPFAB_OK);
  CHECK(slopfab_request_set_keystone_file(request, path.c_str(), 2, 4) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_keystone_file(request, path.c_str(), 1, -1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_keystone_file(request, invalid.path.string().c_str(), 1, 0) == SLOPFAB_ERR_INVALID_REQUEST);
  std::filesystem::remove(source.path);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 56 && plan.latent_frames == 12);
  char* desc = nullptr;
  CHECK(slopfab_describe_plan(request, &desc) == SLOPFAB_OK);
  CHECK(desc && std::strstr(desc, "capstone locks after 4"));
  slopfab_free_string(desc);
  CHECK(slopfab_request_clear_continuation(request) == SLOPFAB_OK);
  CHECK(slopfab_describe_plan(request, &desc) == SLOPFAB_OK);
  CHECK(desc && std::strstr(desc, "inactive until continuation"));
  slopfab_free_string(desc);
  source.write(56);
  CHECK(slopfab_request_set_continuation_file(request, path.c_str(), 22) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 73 && plan.latent_frames == 12);
  CHECK(slopfab_request_set_synthetic_latents(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_synthetic_latents(request, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_clear_keystone(request) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.latent_frames == 12);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_context_noise_lifecycle) {
  auto* request = slopfab_request_create();
  CHECK(slopfab_request_set_context_noise(nullptr, .8f, 0, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_context_noise(request, .8f, 1, 1) == SLOPFAB_OK);
  for (float v : {-1.f, 1.1f, std::numeric_limits<float>::quiet_NaN()})
    CHECK(slopfab_request_set_context_noise(request, v, 0, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_context_noise(request, .8f, 2, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_context_noise(request, .8f, 0, -1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  char* desc = nullptr;
  CHECK(slopfab_describe_plan(request, &desc) == SLOPFAB_OK);
  CHECK(desc && std::strstr(desc, "strength 0.800000; ease fade; skip first; inactive"));
  slopfab_free_string(desc);
  LatentFixture source;
  source.write(39);
  CHECK(slopfab_request_set_continuation_file(request, source.path.string().c_str(), 22) == SLOPFAB_OK);
  CHECK(slopfab_request_set_keystone_file(request, source.path.string().c_str(), 1, 4) == SLOPFAB_OK);
  CHECK(slopfab_describe_plan(request, &desc) == SLOPFAB_OK);
  CHECK(desc && std::strstr(desc, "held video restored before output"));
  slopfab_free_string(desc);
  CHECK(slopfab_request_clear_keystone(request) == SLOPFAB_OK);
  CHECK(slopfab_describe_plan(request, &desc) == SLOPFAB_OK);
  CHECK(desc && std::strstr(desc, "context noise") && std::strstr(desc, "locked video and audio"));
  slopfab_free_string(desc);
  CHECK(slopfab_request_set_context_noise(request, 0, 0, 1) == SLOPFAB_OK);
  CHECK(slopfab_describe_plan(request, &desc) == SLOPFAB_OK);
  CHECK(desc && !std::strstr(desc, "context noise"));
  slopfab_free_string(desc);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_continuation_lock_overlap) {
  LatentFixture fixture;
  fixture.write();
  auto* request = slopfab_request_create();
  CHECK(slopfab_request_set_continuation_lock_overlap(nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_continuation_lock_overlap(request, 1) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_continuation_file(request, fixture.path.string().c_str(), 22) ==
        SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  for (int value : {-1, 2})
    CHECK(slopfab_request_set_continuation_lock_overlap(request, value) ==
          SLOPFAB_ERR_INVALID_ARGUMENT);
  char* description = nullptr;
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(description &&
        std::string(description).find("locked video and audio") != std::string::npos);
  slopfab_free_string(description);
  CHECK(slopfab_request_set_continuation_lock_overlap(request, 0) == SLOPFAB_OK);
  CHECK(slopfab_describe_plan(request, &description) == SLOPFAB_OK);
  CHECK(description && std::string(description).find("conditioning only") != std::string::npos);
  slopfab_free_string(description);
  CHECK(slopfab_request_set_continuation_lock_overlap(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_clear_continuation(request) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK); // clear also resets the option
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_continuation_snapshot_and_plan) {
  LatentFixture fixture;
  fixture.write();
  auto* request = slopfab_request_create();
  CHECK(request != nullptr);
  CHECK(slopfab_request_set_save_latents(request, "next.safetensors") == SLOPFAB_OK);
  CHECK(slopfab_request_set_save_latents(request, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_request_set_retain_latents(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_continuation_file(request, fixture.path.string().c_str(), 22) ==
        SLOPFAB_OK);
  // The attached snapshot survives replacement by invalid bytes.
  fixture.write(39, true, "unsupported");
  CHECK(slopfab_request_set_continuation_file(request, fixture.path.string().c_str(), 22) !=
        SLOPFAB_OK);
  std::filesystem::remove(fixture.path);
  CHECK(slopfab_request_set_frames(request, 18) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 73 && plan.canvas_width == 64 && plan.canvas_height == 32);
  CHECK(plan.latent_frames == 17);
  CHECK(plan.num_audio_latents == 94); // round(73*5/3) - round(17*5/3)
  CHECK(plan.sequence_rows_without_text == 34 + 188 + 14 + 74);
  CHECK(slopfab_request_set_still_image(request, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_still_image(request, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_synthetic_latents(request, 1) == SLOPFAB_OK);
  slopfab_generation* generation = nullptr;
  CHECK(slopfab_generation_start(request, nullptr, nullptr, &generation) ==
        SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(generation == nullptr);
  CHECK(slopfab_request_clear_continuation(request) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 22);
  slopfab_request_destroy(request);
}

SLOPFAB_TEST(capi_continuation_null_arguments) {
  CHECK(slopfab_request_set_save_latents(nullptr, "x") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_retain_latents(nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_clear_continuation(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_continuation_file(nullptr, "x", 22) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_continuation_generation(nullptr, nullptr, 22) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_generation_save_latents(nullptr, "x") == SLOPFAB_ERR_INVALID_ARGUMENT);
}

SLOPFAB_TEST(capi_refmod_loading_ownership_and_validation) {
  RefModFixture fixture;
  fixture.write();
  slopfab_request* request = slopfab_request_create();
  CHECK(request != nullptr);
  if (!request)
    return;

  struct Guard {
    slopfab_request* p;

    ~Guard() {
      slopfab_request_destroy(p);
    }
  } guard{request};

  slopfab_plan base{}, loaded{}, cleared{};
  CHECK(slopfab_resolve_plan(request, &base) == SLOPFAB_OK);
  CHECK(slopfab_request_add_refmod(nullptr, "x", 1, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_refmod(request, nullptr, 1, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_refmod(request, "", 1, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_refmod(request, "x", NAN, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_refmod(request, "x", 1.1f, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_refmod(request, "x", 1, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_refmod(request, "x", 1, 11) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_refmod(request, fixture.path.string().c_str(), 1, 2) == SLOPFAB_OK);
  std::filesystem::remove(fixture.path); // Neither a retained mapping nor deferred I/O.
  CHECK(slopfab_resolve_plan(request, &loaded) == SLOPFAB_OK);
  CHECK(loaded.sequence_rows_without_text == base.sequence_rows_without_text + 8);
  CHECK(slopfab_request_add_refmod(request, fixture.path.string().c_str(), 1, 1) != SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &loaded) == SLOPFAB_OK);
  CHECK(loaded.sequence_rows_without_text == base.sequence_rows_without_text + 8);
  CHECK(slopfab_request_clear_refmods(request) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &cleared) == SLOPFAB_OK);
  CHECK(cleared.sequence_rows_without_text == base.sequence_rows_without_text);
  fixture.write();
  CHECK(slopfab_request_add_refmod(request, fixture.path.string().c_str(), 0, 2) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &loaded) == SLOPFAB_OK);
  CHECK(loaded.sequence_rows_without_text == base.sequence_rows_without_text);
  CHECK(slopfab_request_clear_refmods(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
}

SLOPFAB_TEST(capi_mixed_refmod_bundle_save_load_and_failure_atomicity) {
  RefModFixture image, video, audio, output;
  image.write();
  video.write(R"({"kind":"video","name":"motion"})", {1, 24, 2, 4, 4});
  audio.write(R"({"kind":"audio","description":"voice"})", {1, 32, 2, 3});
  const std::string ip = image.path.string(), vp = video.path.string(), ap = audio.path.string();
  const std::string out = output.path.string();
  const char* paths[] = {ip.c_str(), vp.c_str(), ap.c_str()};
  CHECK(slopfab_save_refmod_bundle(nullptr, 3, out.c_str(), nullptr, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_save_refmod_bundle(paths, 0, out.c_str(), nullptr, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_save_refmod_bundle(paths, 3, nullptr, nullptr, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_save_refmod_bundle(paths, 3, out.c_str(), "hero", "appearance and voice") ==
        SLOPFAB_OK);
  auto* request = slopfab_request_create();
  CHECK(request != nullptr);
  if (!request)
    return;

  struct Guard {
    slopfab_request* request;

    ~Guard() {
      slopfab_request_destroy(request);
    }
  } guard{request};

  slopfab_plan base{}, loaded{};
  CHECK(slopfab_resolve_plan(request, &base) == SLOPFAB_OK);
  CHECK(slopfab_request_add_refmod(request, out.c_str(), 1, 2) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &loaded) == SLOPFAB_OK);
  CHECK(loaded.sequence_rows_without_text == base.sequence_rows_without_text + 36);
  // A bundle can itself be an input; repacking in place closes all source maps.
  const char* repack[] = {out.c_str(), ip.c_str()};
  CHECK(slopfab_save_refmod_bundle(repack, 2, out.c_str(), nullptr, nullptr) == SLOPFAB_OK);
  const char* invalid[] = {ip.c_str(), "missing-refmod.safetensors"};
  CHECK(slopfab_save_refmod_bundle(invalid, 2, out.c_str(), nullptr, nullptr) != SLOPFAB_OK);
  CHECK(slopfab_request_clear_refmods(request) == SLOPFAB_OK);
  CHECK(slopfab_request_add_refmod(request, out.c_str(), 1, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request, &loaded) == SLOPFAB_OK);
  CHECK(loaded.sequence_rows_without_text == base.sequence_rows_without_text + 22);
  // First member is valid, second is missing. Addition must not partially attach.
  output.write(
      R"({"kind":"bundle","_format_version":5,"members":[{"kind":"image"},{"kind":"audio"}]})");
  {
    std::ifstream input(output.path, std::ios::binary);
    std::string bytes(std::istreambuf_iterator<char>(input), {});
    input.close();
    // Keep header length/offsets unchanged while naming the valid first tensor.
    bytes.replace(bytes.find("\"latent\":"), 9, "\"ref_0\" :");
    std::ofstream out_file(output.path, std::ios::binary);
    out_file.write(bytes.data(), bytes.size());
  }
  CHECK(slopfab_request_add_refmod(request, out.c_str(), 1, 1) != SLOPFAB_OK);
  std::filesystem::remove(output.path);
  CHECK(slopfab_resolve_plan(request, &loaded) == SLOPFAB_OK);
  CHECK(loaded.sequence_rows_without_text == base.sequence_rows_without_text + 22);
}

SLOPFAB_TEST(capi_refmod_export_validation_and_failed_call_releases_gpu_claim) {
  CHECK(slopfab_export_refmod(nullptr, "out.safetensors", nullptr, nullptr, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  auto* request = slopfab_request_create();
  CHECK(request != nullptr);
  if (!request) return;
  struct Guard {
    slopfab_request* request;
    ~Guard() { slopfab_request_destroy(request); }
  } guard{request};
  CHECK(slopfab_export_refmod(request, nullptr, nullptr, nullptr, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_export_refmod(request, "", nullptr, nullptr, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_export_refmod(request, "out.safetensors", nullptr, nullptr, 33) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_export_refmod(request, "out.safetensors", nullptr, nullptr, -32) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_export_refmod(request, "out.safetensors", nullptr, nullptr, 800) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_export_refmod(request, "out.safetensors", nullptr, nullptr, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  std::vector<float> pcm(64000, .1f);
  CHECK(slopfab_request_add_reference_audio_f32(request, pcm.data(), pcm.size(), 1, 32000) == SLOPFAB_OK);
  CHECK(slopfab_export_refmod(request, "out.safetensors", nullptr, nullptr, 32) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_model_path(request, SLOPFAB_MODEL_AUDIO_VAE, "missing-audio-vae.safetensors") == SLOPFAB_OK);
  RefModFixture output;
  output.write(R"({"kind":"image"})", {1,24,1,2,2}, std::vector<float>(96, .25f));
  const auto read_output = [&] {
    std::ifstream file(output.path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  const auto original = read_output();
  for (int i = 0; i < 2; ++i) {
    const int status = slopfab_export_refmod(request, output.path.u8string().c_str(), nullptr, nullptr, 32);
    CHECK(status != SLOPFAB_OK && status != SLOPFAB_ERR_BUSY);
    CHECK(std::strlen(slopfab_last_error()) > 0);
    CHECK(read_output() == original);
  }
}

SLOPFAB_TEST(capi_text_export_validation_and_failed_call_releases_gpu_claim) {
  CHECK(slopfab_export_prompt_embedding(nullptr, "text.safetensors") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  auto* request = slopfab_request_create();
  CHECK(request != nullptr);
  if (!request)
    return;

  struct Guard {
    slopfab_request* request;

    ~Guard() {
      slopfab_request_destroy(request);
    }
  } guard{request};

  CHECK(slopfab_export_prompt_embedding(request, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_export_prompt_embedding(request, "") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_export_prompt_embedding(request, "text.safetensors") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_prompt(request, "A red bird") == SLOPFAB_OK);
  CHECK(slopfab_request_set_model_path(request, SLOPFAB_MODEL_TEXT_ENCODER,
                                       "missing-text-encoder.safetensors") == SLOPFAB_OK);
  for (int attempt = 0; attempt < 2; ++attempt) {
    const int status = slopfab_export_prompt_embedding(request, "text.safetensors");
    CHECK(status != SLOPFAB_OK && status != SLOPFAB_ERR_BUSY);
    CHECK(std::strlen(slopfab_last_error()) > 0);
  }
}

namespace {

// The C API has no RAII of its own — that is what makes it a C API — so the
// tests bring their own, and a CHECK failure part-way through cannot leak a
// handle into the next case.
struct Request {
  slopfab_request* handle = slopfab_request_create();

  ~Request() {
    slopfab_request_destroy(handle);
  }
};

struct OwnedString {
  char* text = nullptr;

  ~OwnedString() {
    slopfab_free_string(text);
  }
};

std::filesystem::path scratch_file(const char* name, const std::string& contents) {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
  std::ofstream out(path, std::ios::binary);
  out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  return path;
}

} // namespace

SLOPFAB_TEST(capi_media_request_options) {
  Request request;
  auto* r = request.handle;
  slopfab_plan plan{};
  CHECK(slopfab_request_set_h3_audio_only(r, 2) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_h3_audio_only(r, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_model_path(r, SLOPFAB_MODEL_AUDIO_VAE, "audio.st") == SLOPFAB_OK);
  CHECK(slopfab_request_set_audio_restore(r, .5f) == SLOPFAB_OK);
  CHECK(slopfab_request_set_audio_restore(r, -1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_audio_restore(r, std::numeric_limits<float>::quiet_NaN()) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
  OwnedString description;
  CHECK(slopfab_describe_plan(r, &description.text) == SLOPFAB_OK);
  CHECK(description.text && std::strstr(description.text, "H3 audio only"));
  CHECK(description.text && std::strstr(description.text, "0.500000"));
  CHECK(slopfab_request_set_h3_audio_only(r, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_audio_restore(r, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_resolution(r, 512, 512) == SLOPFAB_OK);
  CHECK(slopfab_request_set_steps(r, 8) == SLOPFAB_OK);
  CHECK(slopfab_request_add_split_lora(r, "draft.st", 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_split_steps(r, 3, 256, 0, nullptr, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_split_steps(r, 3, 256, 256, "draft.st", "up.st") == SLOPFAB_OK);
  CHECK(slopfab_request_add_split_lora(r, "adapter.st", .5f) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
  OwnedString split;
  CHECK(slopfab_describe_plan(r, &split.text) == SLOPFAB_OK);
  CHECK(split.text && std::strstr(split.text, "split steps") && std::strstr(split.text, "256x256"));
  CHECK(slopfab_request_set_split_steps(r, 0, 0, 0, nullptr, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
  slopfab_imagesr_options o{"model.st", "flux.st", 2, 4, 16, 1, 0};
  CHECK(slopfab_request_set_imagesr_options(r, &o) == SLOPFAB_OK);
  float pixels[3] = {};
  CHECK(slopfab_imagesr_upscale(&o, 0, pixels, 3, 1, 1, 1, pixels, 3, nullptr, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  o.scale = 3;
  CHECK(slopfab_request_set_imagesr_options(r, &o) == SLOPFAB_ERR_INVALID_ARGUMENT);
  o.scale = 1;
  o.creativity = 9;
  CHECK(slopfab_request_set_imagesr_options(r, &o) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_music_abc_file(r, "test.abc") == SLOPFAB_ERR_INVALID_ARGUMENT);
  Request music;
  auto path = scratch_file("slopfab_capi_music.abc", "\xef\xbb\xbfX:1\r\nK:C\r\nCDEF|\r\n");
  CHECK(slopfab_request_set_model_family(music.handle, "yue2") == SLOPFAB_OK);
  CHECK(slopfab_request_set_music_abc_file(music.handle, path.string().c_str()) == SLOPFAB_OK);
  std::filesystem::remove(path);
  CHECK(slopfab_request_set_music_abc_file(music.handle, "") == SLOPFAB_OK);
}

namespace {
int SLOPFAB_CALL cancel_media(const char*, double, void* user) {
  ++*static_cast<int*>(user);
  return 0;
}
} // namespace

SLOPFAB_TEST(capi_media_audio) {
  std::vector<float> samples(32000);
  for (size_t i = 0; i < samples.size(); ++i)
    samples[i] = float(int(i % 64) - 32) / 128.f;
  slopfab_audio_view input{samples.data(), samples.size(), 1, 32000};
  slopfab_audio* original = nullptr;
  CHECK(slopfab_audio_from_pcm(&input, &original) == SLOPFAB_OK);
  samples[0] = std::numeric_limits<float>::infinity();
  slopfab_audio* output = nullptr;
  CHECK(slopfab_audio_from_pcm(&input, &output) == SLOPFAB_ERR_INVALID_ARGUMENT && !output);
  OwnedString styles, analysis, report;
  CHECK(slopfab_audio_mastering_templates(&styles.text) == SLOPFAB_OK);
  CHECK(styles.text && std::strstr(styles.text, "universal") && std::strstr(styles.text, "punch"));
  CHECK(slopfab_audio_analyze(original, &analysis.text) == SLOPFAB_OK);
  CHECK(analysis.text && std::strstr(analysis.text, "integrated_lufs"));
  CHECK(slopfab_audio_process(original, R"({"invalid":1})", 0, &output, nullptr, nullptr, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  int calls = 0;
  CHECK(slopfab_audio_process(original, nullptr, 0, &output, nullptr, cancel_media, &calls) ==
        SLOPFAB_ERR_CANCELLED);
  CHECK(!output && calls == 1);
  const char* chain = R"({"base":"universal","hpf":80,"eq":["500:-2:1"],"sat":1,"comp":"-15:2","limiter":-1,"lufs":-18})";
  CHECK(slopfab_audio_process(original, chain, .25f, &output, &report.text, nullptr, nullptr) == SLOPFAB_OK);
  CHECK(report.text && std::strstr(report.text, "limiter_reduction_db"));
  slopfab_audio_view view{};
  CHECK(slopfab_audio_get_view(output, &view) == SLOPFAB_OK);
  CHECK(view.frames == input.frames && view.channels == 1 && view.sample_rate == 32000);
  CHECK(slopfab_audio_get_view(original, &view) == SLOPFAB_OK && view.samples[0] == -.25f);
  auto path = std::filesystem::temp_directory_path() / "slopfab_capi_media.wav";
  for (auto format : {SLOPFAB_WAV_PCM16, SLOPFAB_WAV_PCM24, SLOPFAB_WAV_FLOAT32}) {
    CHECK(slopfab_audio_write_wav(output, path.string().c_str(), format) == SLOPFAB_OK);
    slopfab_audio* copy = nullptr;
    CHECK(slopfab_audio_read_wav(path.string().c_str(), &copy) == SLOPFAB_OK);
    CHECK(slopfab_audio_get_view(copy, &view) == SLOPFAB_OK && view.frames == input.frames);
    slopfab_audio_destroy(copy);
  }
  std::filesystem::remove(path);
  slopfab_stems stems{};
  CHECK(slopfab_audio_separate(original, "test.st", "cpu", 7.8, .25, &stems, cancel_media, &calls)
        == SLOPFAB_ERR_CANCELLED);
  CHECK(!stems.vocals && !stems.other);
  OwnedString abc;
  CHECK(slopfab_audio_abc(original, "test.st", nullptr, "auto", &abc.text, nullptr, cancel_media,
                          &calls) == SLOPFAB_ERR_CANCELLED);
  slopfab_whisper_options speech{};
  speech.model = "test.st";
  CHECK(slopfab_audio_transcribe(original, &speech, "json", &abc.text, cancel_media, &calls) ==
        SLOPFAB_ERR_CANCELLED);
  slopfab_drama3_options opts{};
  CHECK(slopfab_drama3_defaults(&opts) == SLOPFAB_OK);
  CHECK(opts.max_frames == 2048 && opts.top_k == 30);
  opts.model = opts.codec = opts.tokenizer = "test.st";
  CHECK(slopfab_drama3_synthesize(&opts, "Hello", nullptr, &abc.text, cancel_media, &calls) ==
        SLOPFAB_ERR_CANCELLED);
  CHECK(!abc.text && calls == 5);
  opts.top_p = 0;
  CHECK(slopfab_drama3_synthesize(&opts, "Hello", nullptr, &abc.text, nullptr, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  slopfab_audio_destroy(original);
  slopfab_audio_destroy(output);
  slopfab_audio_destroy(nullptr);
}

SLOPFAB_TEST(capi_version) {
  const uint32_t packed = slopfab_capi_version();
  CHECK((packed >> 24) == SLOPFAB_CAPI_VERSION_MAJOR);
  CHECK(((packed >> 12) & 0xFFF) == SLOPFAB_CAPI_VERSION_MINOR);
  CHECK((packed & 0xFFF) == SLOPFAB_CAPI_VERSION_PATCH);

  // The DLL's number must match the header this test compiled against. If it
  // does not, every other case here is testing something other than what it
  // claims to — and that is precisely the mismatch the version exists to catch
  // in a consumer.
  const char* text = slopfab_capi_version_string();
  CHECK(text != nullptr);
  const std::string expected = std::to_string(SLOPFAB_CAPI_VERSION_MAJOR) + "." +
                               std::to_string(SLOPFAB_CAPI_VERSION_MINOR) + "." +
                               std::to_string(SLOPFAB_CAPI_VERSION_PATCH);
  CHECK(text == expected);
}

SLOPFAB_TEST(capi_reused_models_can_be_cleared_while_idle) {
  CHECK(slopfab_reused_models_clear() == SLOPFAB_OK);
  CHECK(slopfab_reused_models_clear() == SLOPFAB_OK);
}

// Every entry point takes a null handle without crashing and says so. This is
// the failure a binding hits first — an uninitialised or already-freed pointer
// — and the answer has to be a status code rather than an access violation
// inside the DLL.
SLOPFAB_TEST(capi_rejects_null_handles) {
  CHECK(slopfab_request_set_prompt(nullptr, "x") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_seed(nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_frames(nullptr, 5) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_still_image(nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_reuse_models(nullptr, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_model_path(nullptr, SLOPFAB_MODEL_TRANSFORMER, "x") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_prompt_embedding_path(nullptr, "x") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(nullptr, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_describe_plan(nullptr, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_generation_start(nullptr, nullptr, nullptr, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_generation_status(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_generation_release_samples(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  slopfab_video_decode_timings timings{};
  timings.seconds_compute = 123.0;
  CHECK(slopfab_generation_video_decode_timings(nullptr, &timings) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(timings.seconds_compute == 123.0);

  // A null request must be refused rather than dereferenced, even with a
  // perfectly good out-parameter to write into.
  slopfab_plan plan;
  CHECK(slopfab_resolve_plan(nullptr, &plan) == SLOPFAB_ERR_INVALID_ARGUMENT);

  // The accessors with no status to return answer with a neutral value.
  CHECK(std::strcmp(slopfab_generation_error(nullptr), "") == 0);

  // Destroying and freeing null are no-ops, so a binding's Drop impl needs no
  // guard.
  slopfab_request_destroy(nullptr);
  slopfab_generation_destroy(nullptr);
  slopfab_generation_cancel(nullptr);
  slopfab_free_string(nullptr);

  // A failure always leaves a message behind.
  CHECK(std::strlen(slopfab_last_error()) > 0);
}

// A freshly created request resolves to the same geometry the C++ defaults do
// — 16:9 at the trained area, 124 frames, 50 updates. If these ever
// diverge, the DLL is quietly a different product from the CLI.
SLOPFAB_TEST(capi_default_request_matches_cpp_defaults) {
  Request request;
  CHECK(request.handle != nullptr);
  CHECK(slopfab_request_set_prompt(request.handle, "a test prompt") == SLOPFAB_OK);

  slopfab_plan plan;
  std::memset(&plan, 0, sizeof(plan));
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);

  CHECK(plan.canvas_width == 1344);
  CHECK(plan.canvas_height == 768);
  CHECK(plan.aligned_frames == 124);
  CHECK(plan.duration_seconds > 0.0);
  CHECK(plan.num_model_evaluations == 50);
  CHECK(plan.sequence_rows_without_text == 37710);
  CHECK(plan.latent_frames == 37);
  CHECK(plan.latent_height == 48);
  CHECK(plan.latent_width == 84);
  CHECK(plan.num_video_rows == 37296);
  CHECK(plan.num_audio_rows == 414);
}

SLOPFAB_TEST(capi_audio_refinement) {
  Request request;
  auto* r = request.handle;
  slopfab_plan plan{};
  constexpr auto refiner = SLOPFAB_MODEL_AUDIO_REFINE_TRANSFORMER;
  CHECK(slopfab_request_set_steps(r, 3) == SLOPFAB_OK);
  CHECK(slopfab_request_set_model_path(r, SLOPFAB_MODEL_TRANSFORMER, "base.st") == SLOPFAB_OK);
  CHECK(slopfab_request_set_model_path(r, SLOPFAB_MODEL_AUDIO_VAE, "audio.st") == SLOPFAB_OK);
  CHECK(slopfab_request_set_model_path(r, refiner, "second.st") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_audio_refinement(nullptr, 2, 0.08f, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_audio_refinement(r, 2, 0.08f, 1) == SLOPFAB_OK);
  for (int steps : {-1, 65})
    CHECK(slopfab_request_set_audio_refinement(r, steps, 1, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  for (float strength : {0.f, 1.1f})
    CHECK(slopfab_request_set_audio_refinement(r, 1, strength, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_audio_refinement(r, 1, 1.f, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 5);
  auto check_model = [&](const char* path) {
    OwnedString description;
    CHECK(slopfab_describe_plan(r, &description.text) == SLOPFAB_OK);
    CHECK(description.text && std::string(description.text).find(
        std::string("audio transformer   ") + path) != std::string::npos);
  };
  check_model("second.st");
  CHECK(slopfab_request_set_model_path(r, refiner, "") == SLOPFAB_OK);
  check_model("base.st");
  CHECK(slopfab_request_set_audio_refinement(r, 4, 1.0f, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_model_path(r, refiner, "other.st") == SLOPFAB_OK);
  CHECK(slopfab_request_set_audio_refinement(r, 0, 0, 0) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 3);
}

SLOPFAB_TEST(capi_audio_steps) {
  Request request;
  CHECK(slopfab_request_set_audio_steps(nullptr, 4) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_steps(request.handle, 3) == SLOPFAB_OK);
  CHECK(slopfab_request_set_audio_steps(request.handle, 4) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 6);
  for (int value : {-1, 1000001})
    CHECK(slopfab_request_set_audio_steps(request.handle, value) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 6); // invalid setters leave the override intact
  char* description = nullptr;
  CHECK(slopfab_describe_plan(request.handle, &description) == SLOPFAB_OK);
  CHECK(description && std::string(description).find("video 3, audio 4") != std::string::npos);
  slopfab_free_string(description);
  CHECK(slopfab_request_set_audio_steps(request.handle, 0) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 3);
  CHECK(slopfab_request_set_sampling_settings(
            request.handle, R"({"version":1,"base_sigmas":[1,0.5,0],"audio_steps":6})") ==
        SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 6);
  CHECK(slopfab_request_set_audio_steps(request.handle, 4) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 4);
  CHECK(slopfab_request_set_sampling_settings(request.handle, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 3);
}

SLOPFAB_TEST(capi_existing_latents_upscale_lifecycle) {
  LatentFixture fixture;
  fixture.write(39);
  const auto path = fixture.path.string();
  slopfab_generation* job = nullptr;
#if SLOPFAB_WITH_CUDA
  int backend = SLOPFAB_INFERENCE_CUDA;
#else
  int backend = SLOPFAB_INFERENCE_VULKAN;
#endif
  CHECK(slopfab_latent_upscale_decode_file_start(path.c_str(), "missing", 2, nullptr, nullptr, backend, nullptr, nullptr, &job) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(job == nullptr);
  CHECK(slopfab_latent_upscale_decode_file_start(nullptr, "missing", 2, "video", "audio", backend, nullptr, nullptr, &job) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_latent_upscale_file_start(path.c_str(), "missing", 0, 1, 0, nullptr, nullptr, &job) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(job == nullptr);
  CHECK(slopfab_latent_upscale_generation_start(nullptr, "missing", 1, 1, backend, nullptr, nullptr, &job) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_latent_upscale_file_start(path.c_str(), "missing", 1, 2, 0, nullptr, nullptr, &job) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_latent_upscale_file_start(path.c_str(), "missing", 1, 1, 9, nullptr, nullptr, &job) == SLOPFAB_ERR_INVALID_ARGUMENT);
  // Identity needs no checkpoint/GPU, but still exercises the asynchronous API.
  int started = slopfab_latent_upscale_file_start(path.c_str(), "missing", 1, 1, backend, nullptr, nullptr, &job);
  if (started == SLOPFAB_ERR_UNSUPPORTED) {
    backend = SLOPFAB_INFERENCE_VULKAN;
    started = slopfab_latent_upscale_file_start(path.c_str(), "missing", 1, 1, backend, nullptr, nullptr, &job);
  }
  CHECK(started == SLOPFAB_OK);
  if (!job) return;
  std::filesystem::remove(fixture.path);
  CHECK(slopfab_generation_wait(job, -1) == SLOPFAB_OK);
  slopfab_output output{};
  CHECK(slopfab_generation_output(job, &output) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_generation_save_latents(job, path.c_str()) == SLOPFAB_OK);
  Request request;
  CHECK(slopfab_request_set_continuation_generation(request.handle, job, 22) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 64 && plan.canvas_height == 32);
  slopfab_generation* copy = nullptr;
  CHECK(slopfab_latent_upscale_generation_start(job, "missing", 1, 1, backend, nullptr, nullptr, &copy) == SLOPFAB_OK);
  slopfab_generation_destroy(job);
  CHECK(slopfab_generation_wait(copy, -1) == SLOPFAB_OK);
  CHECK(slopfab_generation_save_latents(copy, path.c_str()) == SLOPFAB_OK);
  slopfab_generation_destroy(copy);
  struct Gate {
    std::mutex mutex;
    std::condition_variable cv;
    bool entered = false, release = false;
  } gate;
  auto block = [](const slopfab_progress* progress, void* userdata) {
    if (progress->stage != SLOPFAB_STAGE_STARTING) return;
    auto& g = *static_cast<Gate*>(userdata);
    std::unique_lock<std::mutex> lock(g.mutex);
    g.entered = true;
    g.cv.notify_all();
    g.cv.wait(lock, [&] { return g.release; });
  };
  CHECK(slopfab_latent_upscale_decode_file_start(path.c_str(), "missing", 2, "video", "audio", backend, block, &gate, &job) == SLOPFAB_OK);
  if (!job) return;
  {
    std::unique_lock<std::mutex> lock(gate.mutex);
    gate.cv.wait(lock, [&] { return gate.entered; });
  }
  copy = nullptr;
  CHECK(slopfab_latent_upscale_file_start(path.c_str(), "missing", 1, 1, backend, nullptr, nullptr, &copy) == SLOPFAB_ERR_BUSY);
  CHECK(copy == nullptr);
  slopfab_generation_cancel(job);
  {
    std::lock_guard<std::mutex> lock(gate.mutex);
    gate.release = true;
    gate.cv.notify_all();
  }
  CHECK(slopfab_generation_wait(job, -1) == SLOPFAB_ERR_CANCELLED);
  slopfab_output cancelled_output{};
  CHECK(slopfab_generation_output(job, &cancelled_output) == SLOPFAB_ERR_CANCELLED);
  CHECK(slopfab_generation_save_latents(job, path.c_str()) == SLOPFAB_ERR_CANCELLED);
  slopfab_generation_destroy(job);
  CHECK(slopfab_latent_upscale_file_start(path.c_str(), "missing", 2, 1, backend, nullptr, nullptr, &job) == SLOPFAB_OK);
  CHECK(slopfab_generation_wait(job, -1) != SLOPFAB_OK); // Missing checkpoint; worker releases its claim.
  slopfab_generation_destroy(job);
  CHECK(slopfab_latent_upscale_file_start(path.c_str(), "missing", 1, 1, backend, nullptr, nullptr, &job) == SLOPFAB_OK);
  CHECK(slopfab_generation_wait(job, -1) == SLOPFAB_OK);
  slopfab_generation_destroy(job);
}

SLOPFAB_TEST(capi_source_initialized_continuation) {
  Request request;
  LatentFixture fixture;
  fixture.write(39);
  slopfab_plan plan{};
  CHECK(slopfab_request_set_continuation_source_init(nullptr, 1, .5f) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_continuation_source_init(request.handle, 1, .5f) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_continuation_file(request.handle, fixture.path.string().c_str(), 22) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  for (float bad : {0.f, -1.f, 1.1f, std::numeric_limits<float>::quiet_NaN()})
    CHECK(slopfab_request_set_continuation_source_init(request.handle, 1, bad) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_continuation_source_init(request.handle, 2, .5f) == SLOPFAB_ERR_INVALID_ARGUMENT);
  {
    OwnedString text;
    CHECK(slopfab_describe_plan(request.handle, &text.text) == SLOPFAB_OK);
    CHECK(std::strstr(text.text, "video noise 0.500000") != nullptr);
    CHECK(std::strstr(text.text, "locked video and audio") != nullptr);
  }
  CHECK(slopfab_request_clear_continuation(request.handle) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK); // Also cleared source init.
  CHECK(slopfab_request_set_continuation_source_init(request.handle, 1, .7f) == SLOPFAB_OK);
  CHECK(slopfab_request_set_continuation_source_init(request.handle, 0, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
}

SLOPFAB_TEST(capi_latent_ending_snapshot_and_lifecycle) {
  Request request;
  LatentFixture fixture;
  fixture.write(39);
  const auto path = fixture.path.string();
  CHECK(slopfab_request_set_end_anchor_file(nullptr, path.c_str(), 22) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_end_anchor_file(request.handle, "", 22) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_end_anchor_generation(request.handle, nullptr, 22) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_clear_end_anchor_latents(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_end_anchor_file(request.handle, path.c_str(), 22) == SLOPFAB_OK);
  CHECK(slopfab_request_set_frames(request.handle, 17) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 56 && plan.canvas_width == 64 && plan.canvas_height == 32);
  CHECK(slopfab_request_set_end_anchor_file(request.handle, path.c_str(), 6) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_end_anchor_file(request.handle, path.c_str(), 56) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 56);
  CHECK(slopfab_request_set_continuation_file(request.handle, path.c_str(), 5) == SLOPFAB_OK);
  std::filesystem::remove(fixture.path); // source data was copied/retained by both setters
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 107);
  {
    OwnedString text;
    CHECK(slopfab_describe_plan(request.handle, &text.text) == SLOPFAB_OK);
    CHECK(std::strstr(text.text, "29 new gap frames") != nullptr);
    CHECK(std::strstr(text.text, "locked context 5") != nullptr);
  }
  CHECK(slopfab_request_set_synthetic_latents(request.handle, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_synthetic_latents(request.handle, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_end_anchor(request.handle, "image.png") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_end_anchor(request.handle, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_request_clear_continuation(request.handle) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 56);
  fixture.write(39);
  CHECK(slopfab_request_set_continuation_file(request.handle, path.c_str(), 22) == SLOPFAB_OK);
  CHECK(slopfab_request_clear_end_anchor_latents(request.handle) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 56); // clearing ending retained the beginning
  CHECK(slopfab_request_clear_continuation(request.handle) == SLOPFAB_OK);
  CHECK(slopfab_request_set_synthetic_latents(request.handle, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
}

SLOPFAB_TEST(capi_ending_anchor_lifecycle) {
  Request request;
  CHECK(slopfab_request_set_end_anchor(nullptr, "ending.png") == SLOPFAB_ERR_INVALID_ARGUMENT);
  slopfab_plan before{}, after{};
  CHECK(slopfab_resolve_plan(request.handle, &before) == SLOPFAB_OK);
  std::string path = "ending.png";
  CHECK(slopfab_request_set_end_anchor(request.handle, path.c_str()) == SLOPFAB_OK);
  path = "changed.png";
  CHECK(slopfab_resolve_plan(request.handle, &after) == SLOPFAB_OK);
  CHECK(after.sequence_rows_without_text == before.sequence_rows_without_text +
                                            before.latent_height * before.latent_width / 4);
  CHECK(after.aligned_frames == before.aligned_frames);
  CHECK(slopfab_request_clear_continuation(request.handle) == SLOPFAB_OK);
  {
    OwnedString description;
    CHECK(slopfab_describe_plan(request.handle, &description.text) == SLOPFAB_OK);
    CHECK(std::strstr(description.text, "ending.png") != nullptr);
  }
  CHECK(slopfab_request_set_end_anchor(request.handle, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &after) == SLOPFAB_OK);
  CHECK(after.sequence_rows_without_text == before.sequence_rows_without_text);
  CHECK(slopfab_request_set_end_anchor(request.handle, "other.png") == SLOPFAB_OK);
  CHECK(slopfab_request_set_end_anchor(request.handle, "") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &after) == SLOPFAB_OK);
  CHECK(after.sequence_rows_without_text == before.sequence_rows_without_text);
}

SLOPFAB_TEST(capi_first_last_anchor_lifecycle) {
  Request request;
  CHECK(slopfab_request_set_start_anchor(nullptr, "opening.png") == SLOPFAB_ERR_INVALID_ARGUMENT);
  slopfab_plan before{}, first{}, both{}, after{};
  CHECK(slopfab_resolve_plan(request.handle, &before) == SLOPFAB_OK);
  std::string path = "opening.png";
  CHECK(slopfab_request_set_start_anchor(request.handle, path.c_str()) == SLOPFAB_OK);
  path = "changed.png";
  CHECK(slopfab_resolve_plan(request.handle, &first) == SLOPFAB_OK);
  CHECK(slopfab_request_set_end_anchor(request.handle, "ending.png") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &both) == SLOPFAB_OK);
  const int rows = before.latent_height * before.latent_width / 4;
  CHECK(first.sequence_rows_without_text == before.sequence_rows_without_text + rows);
  CHECK(both.sequence_rows_without_text == before.sequence_rows_without_text + 2 * rows);
  CHECK(both.aligned_frames == before.aligned_frames);
  {
    OwnedString description;
    CHECK(slopfab_describe_plan(request.handle, &description.text) == SLOPFAB_OK);
    CHECK(std::strstr(description.text, "opening.png") != nullptr);
    CHECK(std::strstr(description.text, "ending.png") != nullptr);
  }
  CHECK(slopfab_request_set_start_anchor(request.handle, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &after) == SLOPFAB_OK);
  CHECK(after.sequence_rows_without_text == first.sequence_rows_without_text);
  CHECK(slopfab_request_set_end_anchor(request.handle, "") == SLOPFAB_OK);
  CHECK(slopfab_request_set_start_anchor(request.handle, "again.png") == SLOPFAB_OK);
  CHECK(slopfab_request_set_start_anchor(request.handle, "") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &after) == SLOPFAB_OK);
  CHECK(after.sequence_rows_without_text == before.sequence_rows_without_text);
}

SLOPFAB_TEST(capi_sampling_settings) {
  Request request;
  CHECK(slopfab_request_set_sampling_settings(nullptr, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_sampling_settings(
            request.handle, R"({"version":1,"video_sigma_shift":6,"base_sigmas":[1,0.5,0]})") ==
        SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 2);
  CHECK(slopfab_request_set_sampling_settings(request.handle,
                                              R"({"version":1,"video_sigma_shift":0})") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 2);
  CHECK(slopfab_request_set_sampling_settings(request.handle, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 50);
}

SLOPFAB_TEST(capi_dmad_sampling_settings_without_named_schedule) {
  Request request;
  CHECK(
      slopfab_request_set_sampling_settings(
          request.handle,
          R"({"version":1,"sampler":"renoise","video_sigma_shift":12,"audio_sigma_shift":2,"base_sigmas":[1,0.75,0.5,0.25,0]})") ==
      SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 4);
  CHECK(slopfab_request_set_sampling_settings(request.handle,
                                              R"({"version":1,"sampler":"unknown"})") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  char* description = nullptr;
  CHECK(slopfab_describe_plan(request.handle, &description) == SLOPFAB_OK);
  CHECK(description &&
        std::string(description).find("sampler             renoise") != std::string::npos);
  slopfab_free_string(description);
  CHECK(slopfab_request_set_sampling_settings(request.handle, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_describe_plan(request.handle, &description) == SLOPFAB_OK);
  CHECK(description &&
        std::string(description).find("sampler             euler") != std::string::npos);
  slopfab_free_string(description);
}

SLOPFAB_TEST(capi_beta_er_sde_settings) {
  Request request;
  CHECK(slopfab_request_set_steps(request.handle, 8) == SLOPFAB_OK);
  CHECK(slopfab_request_set_schedule(request.handle, SLOPFAB_SCHEDULE_BETA) == SLOPFAB_OK);
  CHECK(slopfab_request_set_sampling_settings(
            request.handle,
            R"({"version":1,"sampler":"er_sde","beta_alpha":0.6,"beta_beta":0.6})") == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 8);
  char* description = nullptr;
  CHECK(slopfab_describe_plan(request.handle, &description) == SLOPFAB_OK);
  CHECK(description && std::string(description).find("er_sde") != std::string::npos);
  CHECK(description && std::string(description).find("beta quantiles") != std::string::npos);
  slopfab_free_string(description);
  CHECK(slopfab_request_set_sampling_settings(request.handle, R"({"version":1,"beta_alpha":-1})") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK &&
        plan.num_model_evaluations == 8);
}

SLOPFAB_TEST(capi_session_ownership_and_conditioning_setter) {
  Request request;
  slopfab_session* session = nullptr;
  CHECK(slopfab_session_create(nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_session_create(&session) == SLOPFAB_OK);
  CHECK(slopfab_request_set_session(request.handle, session) == SLOPFAB_OK);
  CHECK(slopfab_session_clear(session) == SLOPFAB_OK);
  slopfab_session_destroy(session);
  CHECK(slopfab_request_set_conditioning_settings(
            request.handle, R"({"version":1,"max_frames":22})") == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_conditioning_settings(request.handle, "{}") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_conditioning_settings(request.handle, nullptr) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(slopfab_request_set_session(request.handle, nullptr) == SLOPFAB_OK);
}

SLOPFAB_TEST(capi_request_geometry) {
  Request request;

  CHECK(slopfab_request_set_aspect(request.handle, 0, 9) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_aspect(request.handle, 16, -9) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_frames(request.handle, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  // A requested step is an update; zero is not a valid explicit count.
  CHECK(slopfab_request_set_steps(request.handle, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_resolution(request.handle, -640, 384) == SLOPFAB_ERR_INVALID_ARGUMENT);

  // An explicit canvas wins over the aspect...
  CHECK(slopfab_request_set_resolution(request.handle, 640, 384) == SLOPFAB_OK);
  slopfab_plan plan;
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 640);
  CHECK(plan.canvas_height == 384);

  // ...and setting an aspect afterwards takes it back, rather than leaving a
  // canvas the caller thought they had replaced.
  CHECK(slopfab_request_set_aspect(request.handle, 16, 9) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 1344);

  // Frames snap up to the next 17*k + 5 the video VAE can encode.
  CHECK(slopfab_request_set_frames(request.handle, 100) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames >= 100);
  CHECK((plan.aligned_frames - 5) % 17 == 0);

  // Steps count denoising updates.
  for (int steps : {1, 4}) {
    CHECK(slopfab_request_set_steps(request.handle, steps) == SLOPFAB_OK);
    CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
    CHECK(plan.num_model_evaluations == steps);
  }
  CHECK(slopfab_request_set_steps(request.handle, 8) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 8);
}

SLOPFAB_TEST(capi_ace_music_plan) {
  Request request;
  CHECK(slopfab_request_set_model_family(request.handle, "ace_music_v1_flash") == SLOPFAB_OK);
  CHECK(slopfab_request_set_music_settings(request.handle, R"({"duration":1,"planning":"off"})") == SLOPFAB_OK);
  slopfab_plan plan{};
#if SLOPFAB_TEST_WITH_CUDA
  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_CUDA) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_audio_latents == 25 && plan.num_video_rows == 0);
  CHECK(plan.num_model_evaluations == 32);
#endif
  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_VULKAN) == SLOPFAB_OK);
  CHECK(slopfab_request_set_vulkan_arithmetic(request.handle, SLOPFAB_VULKAN_ARITHMETIC_EXACT) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_vulkan_arithmetic(request.handle, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_audio_latents == 25 && plan.num_model_evaluations == 32);
  CHECK(slopfab_request_set_music_dump(request.handle, "ace.safetensors", 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 0);
}

SLOPFAB_TEST(capi_music_composition) {
  Request request;
  auto* r = request.handle;
  CHECK(slopfab_request_set_model_family(r, "yue2") == SLOPFAB_OK);
  CHECK(slopfab_request_set_inference_backend(r, SLOPFAB_INFERENCE_VULKAN) == SLOPFAB_OK);
  CHECK(slopfab_request_set_vulkan_arithmetic(r, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) == SLOPFAB_OK);
  CHECK(slopfab_request_set_music_dump(r, "", 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_music_dump(r, "composition.safetensors", 1) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 0);
  CHECK(slopfab_request_set_music_dump(r, "", 0) == SLOPFAB_OK);
  CHECK(slopfab_generation_save_wav(nullptr, "file.wav") == SLOPFAB_ERR_INVALID_ARGUMENT);
  const auto path = std::filesystem::temp_directory_path() / "slopfab-capi-music.safetensors";
  const std::string header =
      R"({"__metadata__":{"slopfab.music_version":"1","slopfab.model_family":"ace_music_v1_flash",)"
      R"("music.composer":"ace_music_v1_flash","music.prompt":"piano","music.lyrics":"",)"
      R"("music.planning":"off","music.duration":"8","music.seed":"42","ace.plan":"</think>","ace.abc":""},)"
      R"("semantic_tokens":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
  {
    std::ofstream file(path, std::ios::binary);
    uint64_t size = header.size();
    float codes[] = {0, 32767};
    file.write(reinterpret_cast<const char*>(&size), sizeof(size));
    file << header;
    file.write(reinterpret_cast<const char*>(codes), sizeof(codes));
  }
  CHECK(slopfab_request_set_music_composition(r, path.u8string().c_str()) == SLOPFAB_OK);
  std::filesystem::remove(path);
  CHECK(slopfab_request_set_music_composition(r, path.u8string().c_str()) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
  CHECK(plan.num_audio_latents == 2 && plan.num_model_evaluations == 64);
  CHECK(slopfab_request_set_model_family(r, "ace_music_v1_flash") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
  CHECK(plan.num_audio_latents == 2 && plan.num_model_evaluations == 32);
  CHECK(slopfab_request_set_music_settings(r, R"({"retake_at":0.08})") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
  CHECK(plan.num_audio_latents == 200 && plan.num_model_evaluations == 64);
  CHECK(slopfab_request_set_music_settings(r, R"({"retake_at":0.09})") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_music_settings(r, "{}") == SLOPFAB_OK);
  CHECK(slopfab_request_set_model_family(r, "minimax_music3") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_music_composition(r, "") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(r, &plan) == SLOPFAB_OK);
}

SLOPFAB_TEST(capi_music_plan) {
  Request request;
  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_VULKAN) == SLOPFAB_OK);
  CHECK(slopfab_request_set_vulkan_arithmetic(request.handle, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) == SLOPFAB_OK);
  CHECK(slopfab_request_set_model_family(request.handle,"yue2")==SLOPFAB_OK);
  CHECK(slopfab_request_set_music_settings(request.handle,R"({"duration":8,"planning":"off","lyrics":"[verse] Hello"})")==SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle,&plan)==SLOPFAB_OK);
  CHECK(plan.num_video_rows==0);CHECK(plan.num_audio_rows==200);CHECK(plan.num_audio_latents==200);
  CHECK(plan.num_model_evaluations==64);
  CHECK(slopfab_request_set_music_settings(request.handle,R"({"duration":-1})")!=SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle,&plan)==SLOPFAB_OK);CHECK(plan.duration_seconds==8);
  CHECK(slopfab_request_set_music_settings(request.handle,R"({"flow_sampler":"dpmpp_2m"})")==SLOPFAB_OK);
  CHECK(slopfab_request_set_steps(request.handle,6)==SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle,&plan)==SLOPFAB_OK);
  CHECK(plan.num_model_evaluations==6);
  CHECK(slopfab_request_set_music_settings(request.handle,R"({"flow_sampler":"invalid"})")!=SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle,&plan)==SLOPFAB_OK);
  CHECK(plan.num_model_evaluations==6);
  CHECK(slopfab_request_set_model_family(request.handle,"minimax_music3")==SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle,&plan)==SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_steps(request.handle,30)==SLOPFAB_OK);
  CHECK(slopfab_request_set_music_settings(request.handle,R"({"duration":8.04,"flow_guidance":1.7})")==SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle,&plan)==SLOPFAB_OK);
  CHECK(plan.num_audio_latents==692);CHECK(plan.num_model_evaluations==120);
  CHECK(slopfab_request_set_attention(request.handle,"exact")==SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle,&plan)==SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_attention(request.handle,"flash2")==SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle,&plan)==SLOPFAB_OK);
  CHECK(slopfab_request_set_vulkan_arithmetic(request.handle,SLOPFAB_VULKAN_ARITHMETIC_EXACT)==SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle,&plan)==SLOPFAB_ERR_INVALID_REQUEST);

}

SLOPFAB_TEST(capi_still_image_plan) {
  Request request;
  CHECK(slopfab_request_set_prompt(request.handle, "a still life") == SLOPFAB_OK);
  CHECK(slopfab_request_set_aspect(request.handle, 1, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_frames(request.handle, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_still_image(request.handle, 1) == SLOPFAB_OK);

  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.aligned_frames == 1);
  CHECK(plan.latent_frames == 1);
  CHECK(plan.num_video_rows == 576);
  CHECK(plan.num_audio_latents == 0);
  CHECK(plan.num_audio_rows == 0);
  CHECK(plan.sequence_rows_without_text == 576);

  CHECK(slopfab_request_set_still_image(request.handle, 0) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
}

// A canvas off the 32-pixel grid is well-formed as arguments and impossible as
// a request, which is exactly the distinction the two error codes carry.
SLOPFAB_TEST(capi_rejects_unresolvable_requests) {
  Request request;
  CHECK(slopfab_request_set_resolution(request.handle, 1000, 700) == SLOPFAB_OK);

  slopfab_plan plan;
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(std::strlen(slopfab_last_error()) > 0);

  // A ratio outside 1:4..4:1 is the other kind.
  CHECK(slopfab_request_set_aspect(request.handle, 100, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
}

SLOPFAB_TEST(capi_model_paths_and_attention) {
  Request request;
  CHECK(slopfab_request_set_model_path(request.handle, SLOPFAB_MODEL_VIDEO_DECODER,
                                     "sol_h3_vae.safetensors") == SLOPFAB_OK);
  CHECK(slopfab_request_set_model_path(request.handle, SLOPFAB_MODEL_VIDEO_DECODER,
                                     "") == SLOPFAB_OK);

  CHECK(slopfab_request_set_model_path(request.handle, SLOPFAB_MODEL_TRANSFORMER, "t.st") ==
        SLOPFAB_OK);
  CHECK(slopfab_request_set_model_path(request.handle, SLOPFAB_MODEL_AUDIO_VAE, "a.st") ==
        SLOPFAB_OK);
  // An unknown id is rejected rather than landing on whichever member happens
  // to be next in the struct.
  CHECK(slopfab_request_set_model_path(request.handle, 42, "x") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_model_path(request.handle, SLOPFAB_MODEL_TOKENIZER, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_prompt_embedding_path(request.handle, "prompt.st") == SLOPFAB_OK);
  CHECK(slopfab_request_set_prompt_embedding_path(request.handle, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_reuse_models(request.handle, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_reuse_models(request.handle, 0) == SLOPFAB_OK);

  for (const char* mode : {"none", "flash2", "sage2", "sol", "sol-experimental", "exact", "veda"}) {
    CHECK(slopfab_request_set_attention(request.handle, mode) == SLOPFAB_OK);
  }
  CHECK(slopfab_request_set_attention(request.handle, "flash3") == SLOPFAB_ERR_INVALID_ARGUMENT);
  // The message has to name what was wrong, since there is no enum to consult.
  CHECK(std::string(slopfab_last_error()).find("flash3") != std::string::npos);
  CHECK(slopfab_request_set_veda(request.handle, "predictor.safetensors", nullptr) == SLOPFAB_OK);
  CHECK(slopfab_request_set_veda(request.handle, "predictor.safetensors", "90%") == SLOPFAB_OK);
  CHECK(slopfab_request_set_veda(request.handle, "predictor.safetensors", "32") == SLOPFAB_OK);
  CHECK(slopfab_request_set_veda(request.handle, "predictor.safetensors", "100%") ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_veda(request.handle, nullptr, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_veda(nullptr, "p", nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_veda(request.handle, "", nullptr) == SLOPFAB_OK);

  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_CUDA) ==
        SLOPFAB_OK);
  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_VULKAN) ==
        SLOPFAB_OK);
  CHECK(slopfab_request_set_attention(request.handle, "exact") == SLOPFAB_OK);
  CHECK(slopfab_request_set_inference_backend(request.handle, 42) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(std::string(slopfab_last_error()).find("42") != std::string::npos);

  CHECK(slopfab_request_set_synthetic_latents(request.handle, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_verbose(request.handle, 0) == SLOPFAB_OK);
}

SLOPFAB_TEST(capi_reference_image_limit) {
  Request request;
  for (int i = 0; i < 9; ++i) {
    CHECK(slopfab_request_add_reference_image(request.handle, "ref.png") == SLOPFAB_OK);
  }
  // Refused at the setter, so the caller learns which call was the tenth
  // rather than finding out when a checkpoint is already open.
  CHECK(slopfab_request_add_reference_image(request.handle, "ref.png") ==
        SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_add_reference_image(request.handle, nullptr) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
}

// The same normalisation the CLI applies, so a prompt file that works there
// conditions identically here.
SLOPFAB_TEST(capi_moss_plan_and_guidance) {
  Request request;
  CHECK(slopfab_request_set_model_family(request.handle, "moss") == SLOPFAB_OK);
  CHECK(slopfab_request_set_model_family(request.handle, "unknown") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_CUDA) == SLOPFAB_OK);
  CHECK(slopfab_request_set_attention(request.handle, "flash2") == SLOPFAB_OK);
  CHECK(slopfab_request_set_image_guidance(request.handle, 3.f, "", nullptr, 0) == SLOPFAB_OK);
  const int32_t bad = 42;
  CHECK(slopfab_request_set_image_guidance(request.handle, 3.f, "", &bad, 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_steps(request.handle, 1) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 1024 && plan.canvas_height == 1024);
  CHECK(plan.aligned_frames == 1 && plan.num_audio_rows == 0);
  CHECK(plan.num_model_evaluations == 1);
}

SLOPFAB_TEST(capi_h3_image_sixteen_references) {
  Request request;
#if !SLOPFAB_TEST_WITH_CUDA
  CHECK(slopfab_request_set_vulkan_arithmetic(request.handle, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) == SLOPFAB_OK);
#endif
  CHECK(slopfab_request_set_model_family(request.handle, "h3_image") == SLOPFAB_OK);
  CHECK(slopfab_request_set_resolution(request.handle, 512, 512) == SLOPFAB_OK);
  for (int i = 0; i < 16; ++i)
    CHECK(slopfab_request_add_reference_image(request.handle, "ref.png") == SLOPFAB_OK);
  CHECK(slopfab_request_add_reference_image(request.handle, "ref.png") == SLOPFAB_ERR_INVALID_REQUEST);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 6 && plan.num_audio_rows == 0 && plan.aligned_frames == 1);
  OwnedString description;
  CHECK(slopfab_describe_plan(request.handle, &description.text) == SLOPFAB_OK);
  CHECK(description.text && std::string(description.text).find("16 references") != std::string::npos);
}

SLOPFAB_TEST(capi_h3_image_outpaint) {
  Request request;
#if !SLOPFAB_TEST_WITH_CUDA
  CHECK(slopfab_request_set_vulkan_arithmetic(request.handle, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) == SLOPFAB_OK);
#endif
  CHECK(slopfab_request_set_model_family(request.handle, "h3_image") == SLOPFAB_OK);
  std::vector<uint8_t> pixels(97 * 65 * 3, 123);
  CHECK(slopfab_request_set_image_edit_rgb24(request.handle, pixels.data(), pixels.size(),
      97, 65, 97 * 3, 32, 16, 32, 32, 1, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_image_edit_invert_mask(request.handle, 1) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_set_outpaint_langevin_steps(request.handle, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_outpaint_blend_overlap(request.handle, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 128 && plan.canvas_height == 96 && plan.num_model_evaluations == 6);
  OwnedString description;
  CHECK(slopfab_describe_plan(request.handle, &description.text) == SLOPFAB_OK);
  CHECK(description.text && std::string(description.text).find("outpainting") != std::string::npos);
  for (int i = 0; i < 15; ++i)
    CHECK(slopfab_request_add_reference_image(request.handle, "ref.png") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(slopfab_request_add_reference_image(request.handle, "ref.png") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
}

SLOPFAB_TEST(capi_h3_image_pixel_mask) {
  Request request;
#if !SLOPFAB_TEST_WITH_CUDA
  CHECK(slopfab_request_set_vulkan_arithmetic(request.handle, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) == SLOPFAB_OK);
#endif
  CHECK(slopfab_request_set_model_family(request.handle, "h3_image") == SLOPFAB_OK);
  std::vector<uint8_t> pixels(67 * 65 * 3, 123), mask(67 * 65, 0);
  mask[67 * 20 + 20] = 128;
  CHECK(slopfab_request_set_image_edit_rgb24(request.handle, pixels.data(), pixels.size(),
      67, 65, 67 * 3, 16, 16, 32, 32, 1, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_image_edit_mask_u8(request.handle, mask.data(), mask.size(),
      67, 65, 67) == SLOPFAB_OK);
  std::fill(mask.begin(), mask.end(), 0); // The request owns the mask snapshot.
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 96 && plan.canvas_height == 96 && plan.num_model_evaluations == 6);
  OwnedString description;
  CHECK(slopfab_describe_plan(request.handle, &description.text) == SLOPFAB_OK);
  CHECK(description.text && std::string(description.text).find("pixel mask") != std::string::npos);
  CHECK(slopfab_request_clear_image_edit_mask(request.handle) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
}

SLOPFAB_TEST(capi_ph3_image_plan_and_invalid_attention) {
  Request request;
#if !SLOPFAB_TEST_WITH_CUDA
  CHECK(slopfab_request_set_vulkan_arithmetic(request.handle, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) == SLOPFAB_OK);
#endif
  CHECK(slopfab_request_set_model_family(request.handle, "ph3_image") == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 2912 && plan.canvas_height == 2912);
  CHECK(plan.aligned_frames == 1 && plan.num_audio_rows == 4);
  CHECK(plan.num_model_evaluations == 8);
  OwnedString description;
  CHECK(slopfab_describe_plan(request.handle, &description.text) == SLOPFAB_OK);
  CHECK(description.text && std::string(description.text).find("P-H3 Image") != std::string::npos);
  CHECK(slopfab_request_set_attention(request.handle, "exact") == SLOPFAB_OK);
  slopfab_generation* generation = nullptr;
  CHECK(slopfab_generation_start(request.handle, nullptr, nullptr, &generation) ==
        SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(generation == nullptr);
  CHECK(slopfab_request_set_steps(request.handle, 4) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
}

SLOPFAB_TEST(capi_krea_plan_and_guidance) {
  Request request;
  CHECK(slopfab_request_set_model_family(request.handle, "krea2") == SLOPFAB_OK);
  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_CUDA) == SLOPFAB_OK);
  CHECK(slopfab_request_set_attention(request.handle, "flash2") == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 1024 && plan.canvas_height == 1024);
  CHECK(plan.aligned_frames == 1 && plan.num_audio_rows == 0);
  CHECK(plan.num_model_evaluations == 8);
  OwnedString description;
  CHECK(slopfab_describe_plan(request.handle, &description.text) == SLOPFAB_OK);
  CHECK(std::string(description.text).find("guidance    0") != std::string::npos);
  CHECK(slopfab_request_set_image_guidance(request.handle, 3.5f, "blurry", nullptr, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_steps(request.handle, 52) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 52);
  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_VULKAN) == SLOPFAB_OK);
  CHECK(slopfab_request_set_vulkan_arithmetic(request.handle, SLOPFAB_VULKAN_ARITHMETIC_PORTABLE) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
}

SLOPFAB_TEST(capi_fibo_plan_and_mask) {
  Request request;
  CHECK(slopfab_request_set_model_family(request.handle, "fibo2") == SLOPFAB_OK);
  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_CUDA) == SLOPFAB_OK);
  CHECK(slopfab_request_set_attention(request.handle, "flash2") == SLOPFAB_OK);
  std::vector<uint8_t> pixels(63 * 45 * 3, 128), mask(63 * 45, 255);
  CHECK(slopfab_request_set_image_edit_rgb24(request.handle, pixels.data(), pixels.size(),
      63, 45, 63 * 3, 0, 0, 63, 45, 1, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_set_image_edit_mask_u8(request.handle, mask.data(), mask.size(),
      63, 45, 63) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 64 && plan.canvas_height == 48);
  CHECK(plan.aligned_frames == 1 && plan.num_audio_rows == 0);
  CHECK(plan.num_model_evaluations == 4);
  CHECK(slopfab_request_set_steps(request.handle, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 1);
}

SLOPFAB_TEST(capi_prompt_file) {
  Request request;
  CHECK(slopfab_request_set_prompt_file(request.handle, "definitely-not-here.txt") ==
        SLOPFAB_ERR_NOT_FOUND);

  const std::filesystem::path good =
      scratch_file("slopfab_capi_prompt.txt", "\xEF\xBB\xBF  a lit room\r\nwith rain\r\n  ");
  CHECK(slopfab_request_set_prompt_file(request.handle, good.string().c_str()) == SLOPFAB_OK);

  // `describe_plan` reports the prompt's length rather than its text, which
  // makes the count the assertion: "a lit room\nwith rain" is 20 characters
  // once the BOM, both CRs and the surrounding blank space are gone. The
  // interior newline stays, because it is part of the prompt. Any of those
  // four rules breaking moves this number.
  OwnedString described;
  CHECK(slopfab_describe_plan(request.handle, &described.text) == SLOPFAB_OK);
  const std::string text = described.text;
  CHECK(text.find("20 characters") != std::string::npos);

  const std::filesystem::path blank = scratch_file("slopfab_capi_blank.txt", "  \r\n\t ");
  CHECK(slopfab_request_set_prompt_file(request.handle, blank.string().c_str()) ==
        SLOPFAB_ERR_INVALID_REQUEST);

  std::filesystem::remove(good);
  std::filesystem::remove(blank);
}

SLOPFAB_TEST(capi_describe_plan) {
  Request request;
  CHECK(slopfab_request_set_prompt(request.handle, "a describable thing") == SLOPFAB_OK);

  OwnedString described;
  CHECK(slopfab_describe_plan(request.handle, &described.text) == SLOPFAB_OK);
  CHECK(described.text != nullptr);
  CHECK(std::strlen(described.text) > 0);

  // An unresolvable request leaves the out-parameter null rather than a
  // pointer the caller would have to know not to free.
  CHECK(slopfab_request_set_resolution(request.handle, 1000, 700) == SLOPFAB_OK);
  char* text = reinterpret_cast<char*>(0x1);
  CHECK(slopfab_describe_plan(request.handle, &text) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(text == nullptr);
}

// Only the path that refuses before any work starts. Starting a real
// generation would begin loading tens of gigabytes from inside a unit test.
SLOPFAB_TEST(capi_generation_start_validates_first) {
  Request request;
  // No transformer, but that is not what is being checked: an unsatisfiable
  // *geometry* must be reported synchronously, as a return code, rather than
  // as a handle that fails a millisecond later on a worker thread.
  CHECK(slopfab_request_set_resolution(request.handle, 1000, 700) == SLOPFAB_OK);

  slopfab_generation* generation = reinterpret_cast<slopfab_generation*>(0x1);
  CHECK(slopfab_generation_start(request.handle, nullptr, nullptr, &generation) ==
        SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(generation == nullptr);

  // A refused start must not have claimed the process-wide generation slot,
  // or every later run would come back SLOPFAB_ERR_BUSY forever.
  CHECK(slopfab_generation_start(request.handle, nullptr, nullptr, &generation) ==
        SLOPFAB_ERR_INVALID_REQUEST);
}

// Its own, rather than tests/test_main.cpp: that file registers C++ cases that
// would pull slopfab_core into a binary whose whole point is linking nothing
// but the DLL.
SLOPFAB_TEST(capi_reference_video_audio_ingestion) {
  Request request;
  slopfab_reference_video* video = reinterpret_cast<slopfab_reference_video*>(1);
  CHECK(slopfab_reference_video_create(1, &video) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(video == nullptr);
  CHECK(slopfab_reference_video_create(2, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_reference_video_create(2, &video) == SLOPFAB_OK);
  CHECK(slopfab_request_add_reference_video(request.handle, video) == SLOPFAB_ERR_INVALID_ARGUMENT);
  uint8_t rgba[] = {10, 20, 30, 255};
  CHECK(slopfab_reference_video_append_rgba8(video, rgba, sizeof(rgba), 1, 1, 4, 0) == SLOPFAB_OK);
  CHECK(slopfab_reference_video_append_rgb24(video, rgba, 2, 1, 1, 3, 1) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_reference_video_append_rgb24(video, rgba, 3, 1, 1, 3, 1) == SLOPFAB_OK);
  CHECK(slopfab_reference_video_append_rgb24(video, rgba, 3, 1, 1, 3, 1) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_reference_video_append_rgb24(nullptr, rgba, 3, 1, 1, 3, 0) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  std::vector<float> pcm(64000 * 2, .25f);
  CHECK(slopfab_reference_video_set_audio_f32(video, pcm.data(), pcm.size(), 2, 32000, 0) ==
        SLOPFAB_OK);
  CHECK(slopfab_reference_video_set_audio_f32(video, pcm.data(), pcm.size(), 2, 32000, 1) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_reference_video(request.handle, video) == SLOPFAB_OK);
  slopfab_reference_video_destroy(video);
  slopfab_reference_video_destroy(nullptr);
  rgba[0] = 99;
  CHECK(slopfab_request_add_reference_audio_f32(request.handle, pcm.data(), pcm.size(), 2, 32000) ==
        SLOPFAB_OK);
  pcm.assign(pcm.size(), std::numeric_limits<float>::quiet_NaN());
  CHECK(slopfab_request_add_reference_audio_f32(request.handle, pcm.data(), pcm.size(), 2, 32000) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  OwnedString description;
  CHECK(slopfab_describe_plan(request.handle, &description.text) == SLOPFAB_OK);
  CHECK(std::strstr(description.text, "reference videos    1 (1 with audio)") != nullptr);
  CHECK(std::strstr(description.text, "reference audios    1") != nullptr);
  slopfab_generation* generation = reinterpret_cast<slopfab_generation*>(1);
  CHECK(slopfab_request_set_inference_backend(request.handle, SLOPFAB_INFERENCE_VULKAN) ==
        SLOPFAB_OK);
  slopfab_session* session = nullptr;
  CHECK(slopfab_session_create(&session) == SLOPFAB_OK);
  CHECK(slopfab_request_set_session(request.handle, session) == SLOPFAB_OK);
  slopfab_session_destroy(session);
  CHECK(slopfab_generation_start(request.handle, nullptr, nullptr, &generation) == SLOPFAB_OK);
  CHECK(generation != nullptr);
  slopfab_request_destroy(request.handle);
  request.handle = nullptr;
  // The request is accepted without loading models synchronously. This fixture
  // intentionally has no checkpoints; the worker reports that failure.
  const int failed_status = slopfab_generation_wait(generation, -1);
  CHECK(failed_status != SLOPFAB_OK);
  slopfab_video_decode_timings timings{};
  timings.seconds_compute = 123.0;
  CHECK(slopfab_generation_video_decode_timings(generation, &timings) == failed_status);
  CHECK(timings.seconds_compute == 123.0);
  CHECK(slopfab_generation_video_decode_timings(generation, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_generation_release_samples(generation) == SLOPFAB_OK);
  CHECK(slopfab_generation_release_samples(generation) == SLOPFAB_OK);
  CHECK(slopfab_generation_status(generation) == failed_status);
  slopfab_generation_destroy(generation);
}

SLOPFAB_TEST(capi_release_samples_waits_for_completion) {
  struct State {
    std::mutex mutex;
    std::condition_variable ready;
    slopfab_generation* generation = nullptr;
    int release_status = SLOPFAB_OK;
    int timings_status = SLOPFAB_OK;
  } state;

  Request request;
  CHECK(slopfab_request_set_synthetic_latents(request.handle, 1) == SLOPFAB_OK);
  auto callback = [](const slopfab_progress*, void* userdata) {
    auto& state = *static_cast<State*>(userdata);
    std::unique_lock<std::mutex> lock(state.mutex);
    state.ready.wait(lock, [&] {
      return state.generation != nullptr;
    });
    state.release_status = slopfab_generation_release_samples(state.generation);
    slopfab_video_decode_timings timings{};
    state.timings_status = slopfab_generation_video_decode_timings(state.generation, &timings);
    slopfab_generation_cancel(state.generation);
  };
  slopfab_generation* generation = nullptr;
  CHECK(slopfab_generation_start(request.handle, callback, &state, &generation) == SLOPFAB_OK);
  if (!generation)
    return;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    state.generation = generation;
  }
  state.ready.notify_one();
  CHECK(slopfab_generation_wait(generation, -1) == SLOPFAB_ERR_CANCELLED);
  CHECK(state.release_status == SLOPFAB_ERR_NOT_READY);
  CHECK(state.timings_status == SLOPFAB_ERR_NOT_READY);
  CHECK(slopfab_generation_release_samples(generation) == SLOPFAB_OK);
  CHECK(slopfab_generation_status(generation) == SLOPFAB_ERR_CANCELLED);
  slopfab_generation_destroy(generation);
}

int main() {
  return slopfab::test::run_all();
}

SLOPFAB_TEST(capi_lora_and_taomate_schedule) {
  Request request;
  CHECK(slopfab_request_add_lora(nullptr, "lora", 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_lora(request.handle, "", 1) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_add_lora(request.handle, "lora", std::numeric_limits<float>::infinity()) ==
        SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_schedule(request.handle, 99) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_prompt(request.handle, "a video") == SLOPFAB_OK);
  CHECK(slopfab_request_set_schedule(request.handle, SLOPFAB_SCHEDULE_TAOMATE_3STEP) == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  CHECK(slopfab_request_add_lora(request.handle, "TaoMate.safetensors", 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 3);
  CHECK(slopfab_request_set_schedule(request.handle, SLOPFAB_SCHEDULE_DMAD_4STEP) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 4);
  CHECK(slopfab_request_clear_loras(request.handle) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(slopfab_request_set_schedule(request.handle, SLOPFAB_SCHEDULE_DEFAULT) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 50);
}

SLOPFAB_TEST(capi_regenerate_settings_validation) {
  Request request;
  CHECK(slopfab_request_set_regenerate_2k(nullptr, "up3", "silence", "up") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_regenerate_2k(request.handle, nullptr, "silence", "up") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_regenerate_2k(request.handle, "bad", "silence", "up") != SLOPFAB_OK);
  CHECK(slopfab_request_set_regenerate_2k(request.handle, "up3", "silence", nullptr) != SLOPFAB_OK);
  CHECK(slopfab_request_set_regenerate_2k(request.handle, "up3", "silence", "up") == SLOPFAB_OK);
  CHECK(slopfab_request_set_regenerate_2k(request.handle, "hf8", "silence", nullptr) == SLOPFAB_OK);
  CHECK(slopfab_request_set_regenerate_2k(request.handle, "", nullptr, nullptr) == SLOPFAB_OK);
}

SLOPFAB_TEST(capi_remake_plan_and_silent_source) {
  Request request;
  CHECK(slopfab_request_set_remake(nullptr, "swap") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_remake(request.handle, nullptr) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_remake(request.handle, "other") == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_remake(request.handle, "swap") == SLOPFAB_OK);
  CHECK(slopfab_request_set_prompt(request.handle, "subject_definitions: mascot; summary: dance; retention_analysis: motion; detailed_description: dancing; overall_soundscape: source; non_diegetic_music: source") == SLOPFAB_OK);
  CHECK(slopfab_request_set_frames(request.handle, 124) == SLOPFAB_OK);
  slopfab_reference_video* video = nullptr;
  CHECK(slopfab_reference_video_create(124.0 / 24, &video) == SLOPFAB_OK);
  std::vector<uint8_t> rgb(64*96*3, 127);
  CHECK(slopfab_reference_video_append_rgb24(video, rgb.data(), rgb.size(), 64, 96, 64*3, 0) == SLOPFAB_OK);
  CHECK(slopfab_request_add_reference_video(request.handle, video) == SLOPFAB_OK);
  slopfab_reference_video_destroy(video);
  CHECK(slopfab_request_add_reference_image(request.handle, "painted.png") == SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 6);
  CHECK(slopfab_request_set_remake(request.handle, "edit") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 6);
  const int32_t pin = 123, invalid_pin = 124, negative = -1;
  CHECK(slopfab_request_set_remake_pins(nullptr, &pin, 1, .9f) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_remake_pins(request.handle, nullptr, 1, .9f) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_remake_pins(request.handle, &pin, 5, .9f) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_remake_pins(request.handle, &pin, 1, 1.1f) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_remake_pins(request.handle, &negative, 1, .9f) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_remake_pins(request.handle, &pin, 1, .9f) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(slopfab_request_set_remake_pins(request.handle, &invalid_pin, 1, .9f) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) != SLOPFAB_OK);
  CHECK(slopfab_request_set_remake_pins(request.handle, nullptr, 0, .9f) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(slopfab_request_set_remake(request.handle, "") == SLOPFAB_OK);
}

SLOPFAB_TEST(capi_animate_plan_and_audio_mode) {
  Request request;
  CHECK(slopfab_request_set_animate(nullptr, 1, 0) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(slopfab_request_set_animate(request.handle, 1, 1) == SLOPFAB_OK);
  CHECK(slopfab_request_set_frames(request.handle, 39) == SLOPFAB_OK);
  CHECK(slopfab_request_set_prompt_embedding_path(request.handle, "fixed.safetensors") ==
        SLOPFAB_OK);
  slopfab_plan plan{};
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_ERR_INVALID_REQUEST);
  slopfab_reference_video* video = nullptr;
  CHECK(slopfab_reference_video_create(2, &video) == SLOPFAB_OK);
  std::vector<uint8_t> rgb(64 * 96 * 3, 127);
  CHECK(slopfab_reference_video_append_rgb24(video, rgb.data(), rgb.size(), 64, 96, 64 * 3, 0) ==
        SLOPFAB_OK);
  std::vector<float> pcm(64000, .25f);
  CHECK(slopfab_reference_video_set_audio_f32(video, pcm.data(), pcm.size(), 1, 32000, 0) ==
        SLOPFAB_OK);
  CHECK(slopfab_request_add_reference_video(request.handle, video) == SLOPFAB_OK);
  slopfab_reference_video_destroy(video);
  CHECK(slopfab_request_add_reference_image(request.handle, "repainted.png") == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 64 && plan.canvas_height == 96);
  CHECK(plan.num_model_evaluations == 4);
  CHECK(plan.num_audio_rows == 130);
  OwnedString description;
  CHECK(slopfab_describe_plan(request.handle, &description.text) == SLOPFAB_OK);
  CHECK(std::strstr(description.text, "fixed 362-token embedding") != nullptr);
  CHECK(std::strstr(description.text, "pinned driving soundtrack") != nullptr);
  CHECK(std::strstr(description.text, "shift 3)") != nullptr);
  CHECK(slopfab_request_set_steps(request.handle, 8) == SLOPFAB_OK);
  CHECK(slopfab_request_set_animate(request.handle, 1, 1) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.num_model_evaluations == 8);
  CHECK(slopfab_request_set_animate(request.handle, 0, 0) == SLOPFAB_OK);
  CHECK(slopfab_resolve_plan(request.handle, &plan) == SLOPFAB_OK);
  CHECK(plan.canvas_width == 1344 && plan.canvas_height == 768);
}

SLOPFAB_TEST(capi_realesrgan_stream_validates_and_cancels_before_loading_weights) {
  uint64_t written = 99;
  auto read = +[](void*, float*, uint64_t) { return 0; };
  auto write = +[](void*, const float*, uint64_t) { return 0; };
  auto cancel = +[](void*) { return 1; };
  CHECK(slopfab_realesrgan_upscale(nullptr, 32, 32, 0, 128, read, write, cancel,
                                  nullptr, &written) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(written == 0);
  CHECK(slopfab_realesrgan_upscale("absent.safetensors", 32, 32, 0, 128, read, write,
                                  cancel, nullptr, &written) == SLOPFAB_ERR_CANCELLED);
  CHECK(written == 0);
  CHECK(slopfab_realesrgan_upscale("absent.safetensors", 4097, 32, 0, 128, read,
                                  write, cancel, nullptr, &written) == SLOPFAB_ERR_INVALID_ARGUMENT);
  int reads = 0;
  auto count_reads = +[](void* user, float*, uint64_t) {
    ++*static_cast<int*>(user);
    return 0;
  };
  CHECK(slopfab_realesrgan_upscale("absent.safetensors", 32, 32, 0, 513, count_reads,
                                  write, nullptr, &reads, &written) == SLOPFAB_ERR_INVALID_ARGUMENT);
  CHECK(reads == 0 && written == 0);
}
