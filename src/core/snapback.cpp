// Native implementation of Ideogram 4.6 diff_snapback (Apache-2.0).
// See third_party/ideogram/LICENSE. Uses the same blur, 5x5 chamfer distance,
// elliptical shade ring and smoothstep blend without a runtime OpenCV dependency.
#include "slopfab/snapback.h"
#include "slopfab/pipeline.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace slopfab {
namespace {
constexpr float change_threshold = 15.f;
constexpr int blur_radius = 32; // OpenCV float GaussianBlur: round(sigma*8+1), sigma=8.
constexpr int feather = 60;

int reflect(int x, int length) {
  if (length == 1)
    return 0;
  while (x < 0 || x >= length)
    x = x < 0 ? -x : 2 * length - x - 2; // BORDER_REFLECT_101
  return x;
}

void blur(std::vector<float>& values, int w, int h) {
  std::array<float, 2 * blur_radius + 1> kernel;
  double sum = 0;
  for (int i = -blur_radius; i <= blur_radius; ++i)
    sum += std::exp(-double(i * i) / 128.);
  for (int i = -blur_radius; i <= blur_radius; ++i)
    kernel[i + blur_radius] = float(std::exp(-double(i * i) / 128.) / sum);
  std::vector<float> tmp(values.size());
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      float v = 0;
      for (int k = -blur_radius; k <= blur_radius; ++k)
        v += kernel[k + blur_radius] * values[size_t(y) * w + reflect(x + k, w)];
      tmp[size_t(y) * w + x] = v;
    }
  // Traverse contiguous rows so the vertical pass also has good locality.
  std::fill(values.begin(), values.end(), 0.f);
  for (int y = 0; y < h; ++y)
    for (int k = -blur_radius; k <= blur_radius; ++k) {
      const auto* row = tmp.data() + size_t(reflect(y + k, h)) * w;
      auto* out = values.data() + size_t(y) * w;
      for (int x = 0; x < w; ++x)
        out[x] += kernel[k + blur_radius] * row[x];
    }
}

std::vector<float> distances(const std::vector<uint8_t>& core, int w, int h) {
  std::vector<float> result(core.size());
  for (size_t i = 0; i < core.size(); ++i)
    result[i] = core[i] ? 0.f : float(feather + 3);
  // OpenCV DIST_L2 / DIST_MASK_5 weights. Distances beyond the feather
  // radius can be saturated because their blend weight is zero.
  const int dx[] = {-1, -2, -1, 0, 1, 2, -1, 1};
  const int dy[] = {0, -1, -1, -1, -1, -1, -2, -2};
  const float cost[] = {1.f, 2.1969f, 1.4f, 1.f, 1.4f, 2.1969f, 2.1969f, 2.1969f};
  for (int direction : {1, -1})
    for (int yi = 0; yi < h; ++yi) {
      const int y = direction == 1 ? yi : h - yi - 1;
      for (int xi = 0; xi < w; ++xi) {
        const int x = direction == 1 ? xi : w - xi - 1;
        auto& value = result[size_t(y) * w + x];
        for (int k = 0; k < 8; ++k) {
          const int xx = x + direction * dx[k], yy = y + direction * dy[k];
          if (xx >= 0 && xx < w && yy >= 0 && yy < h)
            value = std::min(value, result[size_t(yy) * w + xx] + cost[k]);
        }
      }
    }
  return result;
}

std::vector<uint8_t> shade_ring(const std::vector<uint8_t>& core, int w, int h) {
  // Dilate horizontal core runs with the rows of OpenCV's 121x121 ellipse.
  // Difference rows avoid scanning every pixel of every structuring element.
  std::vector<int> changes(size_t(h) * (w + 1));
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w;) {
      if (!core[size_t(y) * w + x]) {
        ++x;
        continue;
      }
      const int begin = x;
      while (x < w && core[size_t(y) * w + x])
        ++x;
      for (int dy = -feather; dy <= feather; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= h)
          continue;
        const int dx = int(std::nearbyint(std::sqrt(double(feather * feather - dy * dy))));
        auto* row = changes.data() + size_t(yy) * (w + 1);
        ++row[std::max(0, begin - dx)];
        --row[std::min(w, x + dx)];
      }
    }
  std::vector<uint8_t> ring(core.size());
  for (int y = 0; y < h; ++y) {
    int coverage = 0;
    for (int x = 0; x < w; ++x) {
      coverage += changes[size_t(y) * (w + 1) + x];
      const size_t i = size_t(y) * w + x;
      ring[i] = coverage > 0 && !core[i];
    }
  }
  return ring;
}

using Color = std::array<float, 3>;

Color to_lab(const uint8_t* rgb) {
  Color c;
  for (int i = 0; i < 3; ++i) {
    const float s = rgb[i] / 255.f;
    c[i] = s <= .04045f ? s / 12.92f : std::pow((s + .055f) / 1.055f, 2.4f);
  }
  auto f = [](float t) {
    return t > .008856452f ? std::cbrt(t) : 7.787037f * t + 16.f / 116.f;
  };
  const float x = f((.412453f * c[0] + .357580f * c[1] + .180423f * c[2]) / .950456f);
  const float y = f(.212671f * c[0] + .715160f * c[1] + .072169f * c[2]);
  const float z = f((.019334f * c[0] + .119193f * c[1] + .950227f * c[2]) / 1.088754f);
  return {116.f * y - 16.f, 500.f * (x - y), 200.f * (y - z)};
}

std::array<uint8_t, 3> from_lab(const Color& lab) {
  auto f = [](float t) {
    return t > 6.f / 29.f ? t * t * t : (t - 16.f / 116.f) / 7.787037f;
  };
  const float fy = (lab[0] + 16.f) / 116.f;
  const float x = .950456f * f(fy + lab[1] / 500.f), y = f(fy);
  const float z = 1.088754f * f(fy - lab[2] / 200.f);
  const Color linear = {3.240479f * x - 1.537150f * y - .498535f * z,
                        -.969256f * x + 1.875991f * y + .041556f * z,
                        .055648f * x - .204043f * y + 1.057311f * z};
  std::array<uint8_t, 3> rgb;
  for (int i = 0; i < 3; ++i) {
    const float v = linear[i] <= .0031308f ? 12.92f * linear[i]
                                           : 1.055f * std::pow(linear[i], 1.f / 2.4f) - .055f;
    rgb[i] = uint8_t(std::nearbyint(std::clamp(v, 0.f, 1.f) * 255.f));
  }
  return rgb;
}
}

void snapback_image(PixelBuffer& pixels, int width, int height, const RGBImage& reference) {
  if (width != reference.width || height != reference.height)
    return;
  if (width < 1 || height < 1 ||
      pixels.size() != size_t(width) * height * 3 || reference.pixels.size() != pixels.size())
    throw std::invalid_argument("Snapback image dimensions");
  const size_t plane = size_t(width) * height;
  std::vector<uint8_t> output(pixels.size());
  std::vector<float> difference(plane);
  for (size_t i = 0; i < plane; ++i) {
    float d = 0;
    for (int c = 0; c < 3; ++c) {
      const float v = pixels[c * plane + i];
      if (!std::isfinite(v))
        throw std::invalid_argument("Non-finite snapback pixels");
      output[3 * i + c] = uint8_t(std::nearbyint(std::clamp(v, 0.f, 1.f) * 255.f));
      d += float(std::abs(int(output[3 * i + c]) - int(reference.pixels[3 * i + c])));
    }
    difference[i] = d / 3.f;
  }
  blur(difference, width, height);
  std::vector<uint8_t> core(plane);
  size_t changed = 0;
  for (size_t i = 0; i < plane; ++i)
    changed += (core[i] = difference[i] >= change_threshold);
  if (!changed) {
    for (size_t i = 0; i < plane; ++i)
      for (int c = 0; c < 3; ++c)
        pixels[c * plane + i] = reference.pixels[3 * i + c] / 255.f;
    return;
  }
  difference = distances(core, width, height);
  const auto ring = shade_ring(core, width, height);
  size_t count = 0;
  std::array<double, 3> delta{};
  for (size_t i = 0; i < plane; ++i)
    if (ring[i]) {
      const auto a = to_lab(reference.pixels.data() + 3 * i);
      const auto b = to_lab(output.data() + 3 * i);
      for (int c = 0; c < 3; ++c)
        delta[c] += double(a[c]) - b[c];
      ++count;
    }
  if (count > 50)
    for (auto& v : delta)
      v /= double(count);
  for (size_t i = 0; i < plane; ++i) {
    float a = std::clamp(1.f - difference[i] / feather, 0.f, 1.f);
    a = a * a * (3.f - 2.f * a);
    std::array<uint8_t, 3> rgb = {output[3 * i], output[3 * i + 1], output[3 * i + 2]};
    if (a > 0 && count > 50) {
      auto lab = to_lab(rgb.data());
      for (int c = 0; c < 3; ++c)
        lab[c] += float(delta[c]);
      rgb = from_lab(lab);
    }
    for (int c = 0; c < 3; ++c) {
      const auto original = reference.pixels[3 * i + c];
      // The reference uses uint8 truncation after blending. Branch at zero
      // coverage to guarantee byte-exact preservation outside the feather.
      const uint8_t value =
          a == 0 ? original : uint8_t(std::clamp(original * (1.f - a) + rgb[c] * a, 0.f, 255.f));
      pixels[c * plane + i] = value / 255.f;
    }
  }
}

void finish_image_edit(const GenerateRequest& request, PixelBuffer& pixels, int& width, int& height,
                       bool default_snapback, const RGBImage* first_reference) {
  const bool enabled = request.image_snapback.value_or(default_snapback);
  const auto& edit = request.image_edit;
  if (edit.image) {
    edit.validate();
    // Outpainting has a synthetic padded reference, so it must not restore
    // those padding pixels. Explicit edit masks are always applied last.
    if (enabled && !edit.invert_mask) {
      const auto& source = *edit.image;
      if (width < source.width || height < source.height ||
          pixels.size() != size_t(width) * height * 3)
        throw std::invalid_argument("Snapback edit canvas dimensions");
      if (width != source.width || height != source.height) {
        PixelBuffer cropped(size_t(source.width) * source.height * 3);
        for (int c = 0; c < 3; ++c)
          for (int y = 0; y < source.height; ++y)
            std::copy_n(pixels.data() + (size_t(c) * height + y) * width, source.width,
                        cropped.data() + (size_t(c) * source.height + y) * source.width);
        pixels = std::move(cropped);
        width = source.width;
        height = source.height;
      }
      snapback_image(pixels, width, height, source);
    }
    pixels = composite_image_edit(edit, pixels, width, height);
    width = edit.image->width;
    height = edit.image->height;
  } else if (enabled) {
    if (first_reference)
      snapback_image(pixels, width, height, *first_reference);
    else if (!request.reference_image_paths.empty())
      snapback_image(pixels, width, height,
                     load_reference_image(request.reference_image_paths.front()));
  }
}
}
