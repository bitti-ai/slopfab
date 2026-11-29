#include "harness.h"
#include "../src/core/latent_pack_coder.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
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
