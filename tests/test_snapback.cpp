#include "harness.h"
#include "slopfab/snapback.h"
#include "slopfab/pipeline.h"
#include <algorithm>

namespace {
slopfab::RGBImage source_image(int w = 256, int h = 256) {
  slopfab::RGBImage image{w, h, std::vector<uint8_t>(size_t(w) * h * 3)};
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int c = 0; c < 3; ++c)
        image.pixels[(size_t(y) * w + x) * 3 + c] = uint8_t(60 + c * 20 + (x * 7 + y * 3) % 70);
  return image;
}

slopfab::PixelBuffer drifted(const slopfab::RGBImage& image, int drift = 3) {
  const size_t plane = size_t(image.width) * image.height;
  slopfab::PixelBuffer result(plane * 3);
  for (size_t i = 0; i < plane; ++i)
    for (int c = 0; c < 3; ++c)
      result[c * plane + i] = (image.pixels[i * 3 + c] + drift) / 255.f;
  return result;
}
}

SLOPFAB_TEST(snapback_restores_drift_and_preserves_changes) {
  auto reference = source_image();
  auto output = drifted(reference);
  slopfab::snapback_image(output, 256, 256, reference);
  CHECK(output == drifted(reference, 0));
  slopfab::snapback_image(output, 256, 256, reference);
  CHECK(output == drifted(reference, 0));
  output = drifted(reference);
  for (int c = 0; c < 3; ++c)
    for (int y = 64; y < 128; ++y)
      for (int x = 64; x < 128; ++x)
        output[(size_t(c) * 256 + y) * 256 + x] = 250 / 255.f;
  slopfab::snapback_image(output, 256, 256, reference);
  for (int c = 0; c < 3; ++c) {
    CHECK(output[(size_t(c) * 256 + 96) * 256 + 96] > 200 / 255.f);
    for (int y = 200; y < 256; ++y)
      for (int x = 200; x < 256; ++x)
        CHECK(output[(size_t(c) * 256 + y) * 256 + x] ==
              reference.pixels[(size_t(y) * 256 + x) * 3 + c] / 255.f);
  }
  // A change everywhere has no reference ring; retain the generated image.
  std::fill(output.begin(), output.end(), 1.f);
  slopfab::snapback_image(output, 256, 256, reference);
  CHECK(std::all_of(output.begin(), output.end(), [](float v) {
    return v == 1.f;
  }));
}

SLOPFAB_TEST(snapback_model_defaults_optout_and_size_guard) {
  const auto reference = source_image();
  const auto raw = drifted(reference);
  slopfab::GenerateRequest request;
  int width = 256, height = 256;
  auto output = raw;
  slopfab::finish_image_edit(request, output, width, height, false, &reference);
  CHECK(output == raw); // Other editing models are opt-in.
  slopfab::finish_image_edit(request, output, width, height, true, &reference);
  CHECK(output == drifted(reference, 0)); // Ideogram's default.
  request.image_snapback = false;
  output = raw;
  slopfab::finish_image_edit(request, output, width, height, true, &reference);
  CHECK(output == raw);
  request.image_snapback = true;
  slopfab::finish_image_edit(request, output, width, height, false, &reference);
  CHECK(output == drifted(reference, 0));
  output = raw;
  slopfab::finish_image_edit(request, output, width, height); // Text-to-image, no source.
  CHECK(output == raw);
  auto different_size = source_image(320, 256);
  slopfab::finish_image_edit(request, output, width, height, true, &different_size);
  CHECK(output == raw);
}

SLOPFAB_TEST(snapback_precedes_masks_and_handles_lattice_padding) {
  slopfab::GenerateRequest request;
  auto& edit = request.image_edit;
  edit.image = std::make_shared<const slopfab::RGBImage>(source_image(271, 319));
  edit.width = 271;
  edit.height = 319;
  request.image_snapback = true;
  int width = 272, height = 320;
  auto padded = slopfab::pad_edit_image(edit, width, height);
  auto output = drifted(padded);
  for (int c = 0; c < 3; ++c)
    for (int y = 64; y < 128; ++y)
      for (int x = 64; x < 128; ++x)
        output[(size_t(c) * height + y) * width + x] = 250 / 255.f;
  auto unmasked = output;
  int unmasked_w = width, unmasked_h = height;
  slopfab::finish_image_edit(request, unmasked, unmasked_w, unmasked_h);
  auto mask = std::make_shared<std::vector<uint8_t>>(size_t(271) * 319, 0);
  for (int y = 80; y < 112; ++y)
    for (int x = 80; x < 112; ++x)
      (*mask)[size_t(y) * 271 + x] = 128;
  edit.mask = mask;
  const auto expected = slopfab::composite_image_edit(edit, unmasked, 271, 319);
  slopfab::finish_image_edit(request, output, width, height);
  CHECK(width == 271 && height == 319);
  CHECK(output == expected);
  CHECK(output[96 * 271 + 96] > edit.image->pixels[(96 * 271 + 96) * 3] / 255.f);
  CHECK(output[0] == edit.image->pixels[0] / 255.f);
}

SLOPFAB_TEST(snapback_skips_outpaint_padding) {
  slopfab::GenerateRequest request;
  request.image_snapback = true;
  request.image_edit = slopfab::make_outpaint_edit(source_image(), 32, 32, 32, 32);
  int width = request.image_edit.image->width, height = request.image_edit.image->height;
  slopfab::PixelBuffer output(size_t(width) * height * 3, .4f);
  const auto expected = slopfab::composite_image_edit(request.image_edit, output, width, height);
  slopfab::finish_image_edit(request, output, width, height);
  CHECK(output == expected);
}
