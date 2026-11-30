#include "harness.h"
#include "../src/core/latent_pack_coder.h"
#include "../src/core/latent_pack_exact.h"
#include "../src/core/latent_pack_transform.h"
#include "slopfab/continuation.h"
#include "slopfab/latent_pack.h"
#include "slopfab/sha256.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace slopfab::latent_pack;

namespace {

uint32_t next_random(uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return state >> 8;
}

// Roughly Gaussian integers, deterministic across standard libraries.
int32_t noise(uint32_t& state, double sigma) {
  double sum = 0;
  for (int i = 0; i < 12; ++i)
    sum += double(next_random(state) & 0xFFFF) / 65536.0;
  return int32_t(std::lround((sum - 6.0) * sigma));
}

} // namespace

SLOPFAB_TEST(latent_pack_class_tables_are_fixed_by_the_format) {
  for (int cls = 0; cls < kClasses; ++cls) {
    const uint16_t* f = class_frequencies(cls);
    uint32_t sum = 0;
    bool positive = true;
    for (int s = 0; s < kSymbols; ++s) {
      sum += f[s];
      positive = positive && f[s] > 0;
    }
    CHECK(sum == 1u << kPrecision);
    CHECK(positive);
    CHECK(sigma_class(class_sigma(cls)) == cls);
  }
  // Direct classes are a Gaussian of the nominal deviation integrated over each
  // integer, with about one percent of the mass in a wider outlier component.
  for (int cls = 0; cls < 64; ++cls) {
    const uint16_t* f = class_frequencies(cls);
    const double scale = class_sigma(cls) * std::sqrt(2.0);
    double worst = 0;
    for (int k = -3; k <= 3; ++k) {
      const double p = 0.5 * (std::erfc((k - 0.5) / scale) - std::erfc((k + 0.5) / scale));
      worst = std::max(worst, std::fabs(double(f[k + kMaxMagnitude]) / (1 << kPrecision) - p));
    }
    CHECK_MSG(worst < 0.012, "class %d differs from its Gaussian by %.4f", cls, worst);
  }
  for (double sigma : {0.2, 0.5, 1.0, 4.0, 40.0, 4000.0})
    CHECK_MSG(std::abs(rms_class(std::sqrt(sigma * sigma + (sigma > 1 ? 1.0 / 12 : 0.0))) -
                       sigma_class(sigma)) <= (sigma < 1 ? 3 : 1),
              "rms class for sigma %.1f", sigma);
  CHECK(rms_class(0) == 0);
  CHECK(class_shift(63) == 0);
  CHECK(class_shift(64) == 1);
  CHECK(class_shift(159) == 12);
  // Integer-only construction: any change here breaks every existing pack.
  CHECK_MSG(class_tables_digest() ==
                "5c3010d8a21b9fd7b8da447422a4998938e6e41c22afafd10545d1f571821808",
            "digest %s", class_tables_digest().c_str());
}

SLOPFAB_TEST(latent_pack_integers_round_trip) {
  uint32_t state = 7;
  std::vector<int32_t> values;
  std::vector<uint8_t> classes;
  for (int cls = 0; cls < kClasses; ++cls)
    for (int i = 0; i < 400; ++i) {
      classes.push_back(uint8_t(cls));
      values.push_back(noise(state, std::min(class_sigma(cls), 1e9)));
    }
  // Outliers far outside their class, and the extremes of the value range.
  for (int32_t v : {0, 1, -1, 96, -96, 95, -95, 100000, -100000,
                    std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::min()})
    for (int cls : {0, 30, 63, 64, 100, 159}) {
      classes.push_back(uint8_t(cls));
      values.push_back(v);
    }
  std::vector<uint8_t> bytes;
  encode_integers(values.data(), classes.data(), values.size(), bytes);
  std::vector<int32_t> decoded(values.size());
  ByteReader in(bytes.data(), bytes.size());
  decode_integers(in, classes.data(), values.size(), decoded.data());
  CHECK(decoded == values);
  CHECK(in.remaining() == 0);

  std::vector<uint8_t> empty;
  encode_integers({}, 40, empty);
  ByteReader none(empty.data(), empty.size());
  CHECK(decode_integers(none, 40, 0).empty());
}

SLOPFAB_TEST(latent_pack_integers_cost_close_to_entropy) {
  uint32_t state = 11;
  for (double sigma : {0.15, 0.3, 0.7, 2.0, 9.0, 300.0}) {
    std::vector<int32_t> values(200000);
    std::map<int32_t, double> histogram;
    double squares = 0;
    for (auto& v : values) {
      v = noise(state, sigma);
      histogram[v] += 1;
      squares += double(v) * v;
    }
    double entropy = 0;
    for (const auto& [value, n] : histogram)
      entropy -= n / double(values.size()) * std::log2(n / double(values.size()));
    std::vector<uint8_t> bytes;
    encode_integers(values, rms_class(std::sqrt(squares / double(values.size()))), bytes);
    const double bits = 8.0 * double(bytes.size()) / double(values.size());
    CHECK_MSG(bits < entropy + 0.06, "sigma %.2f: %.3f bits, entropy %.3f", sigma, bits, entropy);
  }
}

SLOPFAB_TEST(latent_pack_integers_reject_damage) {
  uint32_t state = 3;
  std::vector<int32_t> values(5000);
  for (auto& v : values)
    v = noise(state, 40.0);
  std::vector<uint8_t> bytes;
  encode_integers(values, sigma_class(40.0), bytes);
  const int cls = sigma_class(40.0);
  auto decodes = [&](const std::vector<uint8_t>& data, size_t count) {
    try {
      ByteReader in(data.data(), data.size());
      return decode_integers(in, cls, count) == values;
    } catch (const std::runtime_error&) {
      return false;
    }
  };
  CHECK(decodes(bytes, values.size()));
  for (size_t cut : {size_t(0), size_t(3), size_t(11), bytes.size() / 2, bytes.size() - 1})
    CHECK(!decodes(std::vector<uint8_t>(bytes.begin(), bytes.begin() + cut), values.size()));
  CHECK(!decodes(bytes, values.size() - 1));
  CHECK(!decodes(bytes, values.size() + 1));
  // Flipped bits either fail the final state check or change values; never crash.
  for (size_t at = 0; at < bytes.size(); at += 97) {
    auto damaged = bytes;
    damaged[at] ^= 0x10;
    CHECK(!decodes(damaged, values.size()));
  }
}

SLOPFAB_TEST(latent_pack_bits_round_trip) {
  BitWriter w;
  uint32_t state = 5;
  std::vector<std::pair<uint32_t, int>> items;
  for (int i = 0; i < 5000; ++i) {
    const int bits = int(next_random(state) % 33);
    const uint32_t value = (next_random(state) << 8 ^ next_random(state)) &
                           (bits == 32 ? 0xFFFFFFFFu : (1u << bits) - 1);
    items.emplace_back(value, bits);
    w.put(value, bits);
  }
  const auto bytes = w.finish();
  BitReader r(bytes.data(), bytes.size());
  bool same = true;
  for (const auto& [value, bits] : items)
    same = same && r.get(bits) == value;
  CHECK(same);
  CHECK(slopfab::test::throws([] {
    const uint8_t one = 0;
    BitReader short_reader(&one, 1);
    short_reader.get(9);
  }));
}

namespace {

// Smooth in space, time and across channels, plus noise: enough structure for
// every stage of the transform to matter.
std::vector<float> synthetic_latents(const SegmentShape& s, uint32_t seed) {
  std::vector<float> x(s.values());
  uint32_t state = seed;
  size_t at = 0;
  for (int m = 0; m < s.units; ++m)
    for (int l = 0; l < s.frames; ++l)
      for (int c = 0; c < s.channels; ++c)
        for (int h = 0; h < s.height; ++h)
          for (int w = 0; w < s.width; ++w) {
            const double wave =
                std::sin(0.31 * h + 0.07 * l + 0.9 * m) * std::cos(0.23 * w + 0.4 * (c % 5));
            x[at++] = float(0.2 * (c % 7) - 0.5 + 0.8 * wave + 0.002 * noise(state, 100.0));
          }
  return x;
}

struct Coded {
  std::vector<uint8_t> bytes;
  std::vector<float> decoded;
  double rmse = 0, weighted_rmse = 0;
};

Coded code(const std::vector<float>& x, const SegmentShape& s, double step,
           const Weights& weights) {
  Coded r;
  CHECK(encode_transform_segment(x.data(), s, step, weights, r.bytes));
  r.decoded.assign(x.size(), 0.f);
  ByteReader in(r.bytes.data(), r.bytes.size());
  decode_transform_segment(in, s, weights, r.decoded.data());
  CHECK(in.remaining() == 0);
  const size_t area = size_t(s.height) * s.width;
  double sum = 0, weighted = 0;
  for (size_t i = 0; i < x.size(); ++i)
    sum += double(r.decoded[i] - x[i]) * (r.decoded[i] - x[i]);
  if (!weights.channel.empty())
    for (int f = 0; f < s.units * s.frames; ++f)
      for (size_t i = 0; i < area; ++i)
        for (int c = 0; c < s.channels; ++c) {
          double e = 0;
          for (int d = 0; d < s.channels; ++d) {
            const size_t at = (size_t(f) * s.channels + d) * area + i;
            e += weights.channel[size_t(c) * s.channels + d] * double(r.decoded[at] - x[at]);
          }
          e *= weights.position[f % s.frames];
          weighted += e * e;
        }
  r.rmse = std::sqrt(sum / double(x.size()));
  r.weighted_rmse = std::sqrt(weighted / double(x.size()));
  return r;
}

} // namespace

SLOPFAB_TEST(latent_pack_transform_error_follows_the_step) {
  const SegmentShape s{3, 5, 24, 24, 36};
  const auto x = synthetic_latents(s, 21);
  for (double step : {0.02, 0.08}) {
    // Without weighting the transform is orthonormal apart from the rounded
    // rotations, so uniform quantisation gives step / sqrt(12).
    const Coded plain = code(x, s, step, {});
    CHECK_MSG(std::fabs(plain.rmse / (step / std::sqrt(12.0)) - 1) < 0.08, "step %.2f rmse %.5f",
              step, plain.rmse);
    CHECK(plain.bytes.size() < x.size() * 4 / 4);
    // With weighting the same holds in the weighted domain.
    const Coded shaped = code(x, s, step, h3_video_weights());
    CHECK_MSG(std::fabs(shaped.weighted_rmse / (step / std::sqrt(12.0)) - 1) < 0.08,
              "step %.2f weighted rmse %.5f", step, shaped.weighted_rmse);
  }
  CHECK(code(x, s, 0.02, {}).bytes.size() > code(x, s, 0.08, {}).bytes.size());
  CHECK_NEAR(quality_step(45.0), 0.085, 1e-12);
  CHECK_NEAR(quality_step(45.0 - 6.0206), 2 * quality_step(45.0), 1e-9);
}

SLOPFAB_TEST(latent_pack_transform_handles_odd_shapes) {
  // A single frame, a two-frame tail, a canvas without small divisors, and too
  // few blocks to fit channel rotations.
  for (const SegmentShape& s : {SegmentShape{1, 1, 24, 18, 32}, SegmentShape{1, 2, 24, 48, 84},
                                SegmentShape{2, 5, 24, 26, 34}, SegmentShape{1, 5, 3, 2, 2}}) {
    const auto x = synthetic_latents(s, 5);
    const Coded r = code(x, s, 0.05, s.channels == 24 ? h3_video_weights() : Weights{});
    CHECK_MSG(r.rmse < 0.05, "shape %dx%dx%dx%dx%d rmse %.4f", s.units, s.frames, s.channels,
              s.height, s.width, r.rmse);
  }
}

SLOPFAB_TEST(latent_pack_transform_codes_many_units) {
  // More units than worker threads or energy slots: every unit must be
  // quantised, and a bad value in the last one must still be noticed.
  const SegmentShape s{37, 2, 24, 12, 16};
  auto x = synthetic_latents(s, 13);
  const Coded r = code(x, s, 0.05, {});
  CHECK_MSG(std::fabs(r.rmse / (0.05 / std::sqrt(12.0)) - 1) < 0.08, "rmse %.5f", r.rmse);
  for (int m = 0; m < s.units; ++m) {
    double worst = 0;
    for (size_t i = size_t(m) * s.unit_values(); i < size_t(m + 1) * s.unit_values(); ++i)
      worst = std::max(worst, std::fabs(double(r.decoded[i]) - x[i]));
    CHECK_MSG(worst < 0.2, "unit %d max error %.4f", m, worst);
  }
  // The stream does not depend on how the work was split.
  std::vector<uint8_t> again;
  CHECK(encode_transform_segment(x.data(), s, 0.05, {}, again));
  CHECK(again == r.bytes);
  x.back() = std::numeric_limits<float>::quiet_NaN();
  std::vector<uint8_t> bytes;
  CHECK(!encode_transform_segment(x.data(), s, 0.05, {}, bytes));
  CHECK(bytes.empty());
}

SLOPFAB_TEST(latent_pack_transform_rejects_unquantisable_and_damaged_input) {
  const SegmentShape s{2, 5, 24, 12, 16};
  auto x = synthetic_latents(s, 9);
  std::vector<uint8_t> bytes;
  x[100] = std::numeric_limits<float>::quiet_NaN();
  CHECK(!encode_transform_segment(x.data(), s, 0.05, {}, bytes));
  x[100] = std::numeric_limits<float>::infinity();
  CHECK(!encode_transform_segment(x.data(), s, 0.05, {}, bytes));
  x[100] = 1e30f;
  CHECK(!encode_transform_segment(x.data(), s, 0.05, {}, bytes));
  CHECK(bytes.empty());
  x[100] = 1e5f; // large but representable: must survive within the step
  const Coded outlier = code(x, s, 0.05, {});
  CHECK(std::fabs(outlier.decoded[100] - 1e5f) < 0.2f);

  x = synthetic_latents(s, 9);
  CHECK(encode_transform_segment(x.data(), s, 0.05, h3_video_weights(), bytes));
  std::vector<float> decoded(x.size());
  auto decodes = [&](const std::vector<uint8_t>& data, const SegmentShape& shape) {
    try {
      ByteReader in(data.data(), data.size());
      decode_transform_segment(in, shape, h3_video_weights(), decoded.data());
      return true;
    } catch (const std::runtime_error&) {
      return false;
    }
  };
  CHECK(decodes(bytes, s));
  for (size_t cut : {size_t(0), size_t(2), size_t(40), bytes.size() / 3, bytes.size() - 1})
    CHECK(!decodes(std::vector<uint8_t>(bytes.begin(), bytes.begin() + cut), s));
  for (size_t at : {size_t(0), size_t(1)}) {
    auto damaged = bytes;
    damaged[at] = 0; // zero block size
    CHECK(!decodes(damaged, s));
  }
}

SLOPFAB_TEST(latent_pack_exact_planes_are_bit_identical) {
  const SegmentShape s{2, 5, 24, 12, 16};
  auto x = synthetic_latents(s, 33);
  // Every kind of value a float can hold, including ones outside the coarse range.
  const uint32_t special[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x7F800000u,
                              0xFF800000u, 0x7FC00001u, 0xFFFFFFFFu, 0x39800000u, 0x397FFFFFu,
                              0x457FFFFFu, 0x45800000u, 0x7F7FFFFFu, 0x3F800000u, 0xBF800000u};
  for (size_t i = 0; i < sizeof(special) / 4; ++i)
    std::memcpy(&x[37 * i + 5], &special[i], 4);
  const size_t planes = size_t(s.units) * s.frames * s.channels;
  std::vector<uint8_t> bytes;
  encode_exact_planes(x.data(), planes, s.height, s.width, s.frames * s.channels, bytes);
  std::vector<float> decoded(x.size());
  ByteReader in(bytes.data(), bytes.size());
  decode_exact_planes(in, planes, s.height, s.width, s.frames * s.channels, decoded.data());
  CHECK(in.remaining() == 0);
  CHECK(std::memcmp(decoded.data(), x.data(), x.size() * 4) == 0);
  // The noise floor of the fixture is far above float precision, so the coarse
  // part is predictable and the file shrinks.
  CHECK_MSG(bytes.size() < x.size() * 4 * 9 / 10, "%zu of %zu bytes", bytes.size(), x.size() * 4);

  auto decodes = [&](const std::vector<uint8_t>& data, int rows, int cols) {
    try {
      ByteReader reader(data.data(), data.size());
      decode_exact_planes(reader, planes, rows, cols, s.frames * s.channels, decoded.data());
      return true;
    } catch (const std::runtime_error&) {
      return false;
    }
  };
  for (size_t cut : {size_t(0), size_t(50), size_t(500), bytes.size() / 2, bytes.size() - 1})
    CHECK(!decodes(std::vector<uint8_t>(bytes.begin(), bytes.begin() + cut), s.height, s.width));
  CHECK(!decodes(bytes, s.width, s.height + 4));
  auto damaged = bytes;
  damaged[0] = 200; // not a scale class
  CHECK(!decodes(damaged, s.height, s.width));

  // One row, one column and one value exercise each predictor edge.
  for (auto [rows, cols] : {std::pair{1, 9}, std::pair{9, 1}, std::pair{1, 1}}) {
    std::vector<uint8_t> small;
    encode_exact_planes(x.data(), 3, rows, cols, 1, small);
    std::vector<float> back(size_t(3) * rows * cols);
    ByteReader reader(small.data(), small.size());
    decode_exact_planes(reader, 3, rows, cols, 1, back.data());
    CHECK(std::memcmp(back.data(), x.data(), back.size() * 4) == 0);
  }
}

namespace {

namespace fs = std::filesystem;

struct PackFixture {
  fs::path root = fs::temp_directory_path() /
                  ("slopfab-latent-pack-" +
                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

  PackFixture() {
    fs::create_directories(root);
  }

  ~PackFixture() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }

  std::string path(const std::string& name) const {
    return (root / name).u8string();
  }

  // A sampled clip on a 192x128 canvas. Latent frames below `shared` repeat
  // the content of every other clip made with the same seed, as the cumulative
  // archives of a continuation do.
  std::string clip(const std::string& name, int frames, uint32_t seed, int shared = 0) const {
    slopfab::LatentClip c;
    c.width = 192;
    c.height = 128;
    c.frames = frames;
    c.geometry = slopfab::h3_latent_geometry();
    c.transformer = "transformer \"quoted\" \\ path/\xC3\xA4.safetensors";
    c.video_vae = "vae.safetensors";
    c.audio_vae = "audio.safetensors";
    const auto layout = c.layout();
    const int rows = layout.rows_per_frame();
    c.video_rows.resize(size_t(layout.num_video_rows) * 96);
    for (int t = 0; t < layout.num_latent_frames; ++t) {
      uint32_t state = (t < shared ? seed : seed ^ (uint32_t(frames) * 2654435761u)) + 977u * t;
      for (int r = 0; r < rows; ++r)
        for (int f = 0; f < 96; ++f)
          c.video_rows[(size_t(t) * rows + r) * 96 + f] =
              float(0.6 * std::sin(0.4 * r + 0.2 * (f / 4) + 0.3 * t) + 0.004 * noise(state, 50.0));
    }
    c.audio_rows.resize(size_t(layout.num_audio_rows) * 32);
    uint32_t state = seed;
    for (int ch = 0; ch < 2; ++ch)
      for (int t = 0; t < layout.num_audio_latents; ++t) {
        if (t == shared * 8)
          state ^= uint32_t(frames);
        for (int f = 0; f < 32; ++f)
          c.audio_rows[(size_t(ch) * layout.num_audio_latents + t) * 32 + f] =
              float(0.003 * noise(state, 100.0));
      }
    c.save(path(name));
    return path(name);
  }
};

std::vector<uint8_t> file_bytes(const std::string& path) {
  std::ifstream in(fs::u8path(path), std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_bytes(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream out(fs::u8path(path), std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
}

bool fails(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

} // namespace

SLOPFAB_TEST(latent_pack_lossless_restores_identical_files) {
  PackFixture fx;
  const auto a = fx.clip("a.safetensors", 39, 1), b = fx.clip("b.safetensors", 56, 2);
  slopfab::LatentPackOptions options;
  options.lossless = true;
  const auto info = slopfab::pack_latents({a, b}, fx.path("pack.h3z"), options);
  CHECK(info.lossless && info.archives.size() == 2);
  CHECK(info.archives[0].name == "a.safetensors" && info.archives[0].latent_frames == 12);
  CHECK(info.archives[1].new_latent_frames == 17 && info.archives[1].frames == 56);
  CHECK(info.archives[0].video_max_error == 0 && info.archives[1].video_rmse == 0);
  CHECK(info.original_bytes == file_bytes(a).size() + file_bytes(b).size());
  CHECK(info.packed_bytes == file_bytes(fx.path("pack.h3z")).size());
  CHECK(info.packed_bytes < info.original_bytes);
  CHECK(slopfab::is_latent_pack(fx.path("pack.h3z")) && !slopfab::is_latent_pack(a));

  const auto seen = slopfab::inspect_latent_pack(fx.path("pack.h3z"));
  CHECK(seen.lossless && seen.archives.size() == 2 && seen.original_bytes == info.original_bytes);
  CHECK(seen.archives[1].width == 192 && seen.archives[1].height == 128);

  const auto out = slopfab::unpack_latents(fx.path("pack.h3z"), fx.path("out"));
  CHECK(out.size() == 2);
  CHECK(file_bytes(fx.path("out/a.safetensors")) == file_bytes(a));
  CHECK(file_bytes(fx.path("out/b.safetensors")) == file_bytes(b));
  // The result is an archive the rest of the program accepts.
  CHECK(slopfab::LatentClip::load(fx.path("out/b.safetensors"))->frames == 56);
}

SLOPFAB_TEST(latent_pack_stores_shared_windows_once) {
  PackFixture fx;
  // A continuation chain: each archive repeats its predecessor and adds frames.
  const auto base = fx.clip("base.safetensors", 39, 7, 12);
  const auto longer = fx.clip("longer.safetensors", 73, 7, 12);
  const auto copy = fx.path("copy.safetensors");
  fs::copy_file(fs::u8path(longer), fs::u8path(copy));
  slopfab::LatentPackOptions options;
  options.step = 0.02;
  const auto info = slopfab::pack_latents({base, longer, copy}, fx.path("pack.h3z"), options);
  CHECK(!info.lossless && info.decoder_weighting && info.step == 0.02);
  CHECK(info.archives[0].new_latent_frames == 12);
  // Ten of the twelve shared latents are whole windows; the base's two-frame
  // tail is the start of a full window in the longer clip and is coded again.
  CHECK(info.archives[1].latent_frames == 22 && info.archives[1].new_latent_frames == 12);
  CHECK(info.archives[2].new_latent_frames == 0);
  for (const auto& archive : info.archives) {
    CHECK_MSG(archive.video_rmse > 0.002 && archive.video_rmse < 0.02, "rmse %.5f",
              archive.video_rmse);
    CHECK(archive.video_max_error < 0.2);
  }
  CHECK(info.packed_bytes * 4 < info.original_bytes);

  slopfab::unpack_latents(fx.path("pack.h3z"), fx.path("out"));
  const auto a = slopfab::LatentClip::load(fx.path("out/base.safetensors"));
  const auto b = slopfab::LatentClip::load(fx.path("out/longer.safetensors"));
  const auto original = slopfab::LatentClip::load(longer);
  CHECK(file_bytes(fx.path("out/copy.safetensors")) ==
        file_bytes(fx.path("out/longer.safetensors")));
  CHECK(b->frames == 73 && b->transformer == original->transformer);
  // Shared windows decode to the same values in every archive that uses them.
  const size_t shared = size_t(10) * a->layout().rows_per_frame() * 96;
  CHECK(std::equal(a->video_rows.begin(), a->video_rows.begin() + shared, b->video_rows.begin()));
  double worst = 0, worst_audio = 0;
  for (size_t i = 0; i < b->video_rows.size(); ++i)
    worst = std::max(worst, std::fabs(double(b->video_rows[i]) - original->video_rows[i]));
  for (size_t i = 0; i < b->audio_rows.size(); ++i)
    worst_audio =
        std::max(worst_audio, std::fabs(double(b->audio_rows[i]) - original->audio_rows[i]));
  CHECK_NEAR(worst, info.archives[1].video_max_error, 1e-6);
  CHECK(worst_audio <= 0.5 / 512 + 1e-6);

  // Only the requested archive is written, and existing files are protected.
  const auto one =
      slopfab::unpack_latents(fx.path("pack.h3z"), fx.path("one"), {"base.safetensors"});
  CHECK(one.size() == 1 && fs::exists(fx.root / "one" / "base.safetensors"));
  CHECK(!fs::exists(fx.root / "one" / "longer.safetensors"));
  CHECK(fails([&] {
    slopfab::unpack_latents(fx.path("pack.h3z"), fx.path("one"));
  }));
  CHECK(!fs::exists(fx.root / "one" / "longer.safetensors"));
  CHECK(slopfab::unpack_latents(fx.path("pack.h3z"), fx.path("one"), {}, true).size() == 3);
  CHECK(fails([&] {
    slopfab::unpack_latents(fx.path("pack.h3z"), fx.path("x"), {"missing"});
  }));

  // Splitting the windows into short runs changes the size a little, not the result's shape.
  options.segment_values = 1;
  const auto split = slopfab::pack_latents({base, longer}, fx.path("split.h3z"), options);
  CHECK(split.archives[1].new_latent_frames == 12);
  CHECK(split.packed_bytes > info.packed_bytes / 2 && split.archives[1].video_max_error < 0.2);
  slopfab::unpack_latents(fx.path("split.h3z"), fx.path("split"));
  CHECK(slopfab::LatentClip::load(fx.path("split/longer.safetensors"))->frames == 73);
  options.segment_values = 0;
  CHECK(fails([&] {
    slopfab::pack_latents({base}, fx.path("zero.h3z"), options);
  }));
  options.segment_values = size_t(1) << 25;

  // Without weighting the same step gives the plain uniform-quantiser error.
  options.decoder_weighting = false;
  const auto plain = slopfab::pack_latents({base}, fx.path("plain.h3z"), options);
  CHECK(!plain.decoder_weighting);
  CHECK_MSG(std::fabs(plain.archives[0].video_rmse / (0.02 / std::sqrt(12.0)) - 1) < 0.1,
            "rmse %.5f", plain.archives[0].video_rmse);
}

SLOPFAB_TEST(latent_pack_rejects_bad_input) {
  PackFixture fx;
  const auto a = fx.clip("a.safetensors", 39, 3);
  fs::create_directories(fx.root / "other");
  fs::copy_file(fs::u8path(a), fx.root / "other" / "a.safetensors");
  CHECK(fails([&] {
    slopfab::pack_latents({}, fx.path("p.h3z"));
  }));
  CHECK(fails([&] {
    slopfab::pack_latents({a, fx.path("other/a.safetensors")}, fx.path("p.h3z"));
  }));
  CHECK(fails([&] {
    slopfab::pack_latents({fx.path("missing.safetensors")}, fx.path("p.h3z"));
  }));
  slopfab::LatentPackOptions bad;
  bad.step = -1;
  bad.quality = std::numeric_limits<double>::quiet_NaN();
  CHECK(fails([&] {
    slopfab::pack_latents({a}, fx.path("p.h3z"), bad);
  }));
  CHECK(!fs::exists(fx.root / "p.h3z"));

  slopfab::pack_latents({a}, fx.path("p.h3z"));
  const auto pack = file_bytes(fx.path("p.h3z"));
  auto unpacks = [&](const std::vector<uint8_t>& bytes) {
    write_bytes(fx.path("damaged.h3z"), bytes);
    std::error_code ec;
    fs::remove_all(fx.root / "damaged", ec);
    return !fails([&] {
      slopfab::unpack_latents(fx.path("damaged.h3z"), fx.path("damaged"));
    });
  };
  CHECK(unpacks(pack));
  CHECK(fails([&] {
    slopfab::inspect_latent_pack(a);
  }));
  for (size_t cut :
       {size_t(0), size_t(3), size_t(15), size_t(200), pack.size() / 2, pack.size() - 1})
    CHECK(!unpacks(std::vector<uint8_t>(pack.begin(), pack.begin() + cut)));
  for (size_t at = 4; at < pack.size(); at += pack.size() / 61 + 1) {
    auto damaged = pack;
    damaged[at] ^= 0x55;
    // Every byte is covered by a digest, so no damage goes unnoticed.
    CHECK_MSG(!unpacks(damaged), "damage at byte %zu was accepted", at);
  }
  // A crafted name must not escape the output directory. The directory digest
  // is recomputed so only the name can be at fault; a harmless rename made the
  // same way must still unpack.
  auto rename = [&](const std::string& to, bool resign) {
    auto bytes = pack;
    const std::string from = "\"name\":\"a.safetensors\"";
    CHECK(from.size() == to.size());
    const auto found = std::search(bytes.begin(), bytes.end(), from.begin(), from.end());
    CHECK(found != bytes.end());
    std::copy(to.begin(), to.end(), found);
    if (resign) {
      uint64_t header_bytes = 0;
      for (int i = 0; i < 8; ++i)
        header_bytes |= uint64_t(bytes[8 + i]) << (8 * i);
      const auto digest = slopfab::sha256_bytes(bytes.data() + 48, size_t(header_bytes));
      std::copy(digest.begin(), digest.end(), bytes.begin() + 16);
    }
    return bytes;
  };
  CHECK(!unpacks(rename("\"name\":\"b.safetensors\"", false)));
  CHECK(unpacks(rename("\"name\":\"b.safetensors\"", true)));
  CHECK(fs::exists(fx.root / "damaged" / "b.safetensors"));
  CHECK(!unpacks(rename("\"name\":\"../../x.safet\"", true)));
  CHECK(!unpacks(rename("\"name\":\"sub/x.tensors\"", true)));
  CHECK(!fs::exists(fx.root / "x.safet") && !fs::exists(fx.root.parent_path() / "x.safet"));
}
