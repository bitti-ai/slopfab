#include "latent_pack_exact.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace slopfab::latent_pack {
namespace {

// Biased exponents of [2^-12, 2^12): the range with a non-zero coarse part
// that still fits 24 bits.
constexpr uint32_t kExponentLow = 127 - 12, kExponentHigh = 127 + 11;

// Coarse part: floor(|x| * 2^12) with the sign of x, or 0 for a value stored raw.
// `refine` receives the mantissa bits below the coarse resolution.
int32_t coarse(uint32_t bits, uint32_t& refine, int& refine_bits) {
  const uint32_t exponent = bits >> 23 & 0xFF;
  if (exponent < kExponentLow || exponent > kExponentHigh) {
    refine = bits;
    refine_bits = 32;
    return 0;
  }
  const uint32_t mantissa = (bits & 0x7FFFFF) | 0x800000;
  refine_bits = int(kExponentHigh - exponent);
  refine = mantissa & ((1u << refine_bits) - 1);
  const int32_t magnitude = int32_t(mantissa >> refine_bits);
  return bits >> 31 ? -magnitude : magnitude;
}

int top_bit(uint32_t v) {
  int bit = 0;
  while (v >>= 1)
    ++bit;
  return bit;
}

int32_t predict(const int32_t* plane, int cols, int r, int c) {
  const size_t at = size_t(r) * cols + c;
  if (r && c) {
    const int64_t sum = int64_t(plane[at - 1]) + plane[at - cols];
    return int32_t(sum >= 0 ? sum >> 1 : -((-sum + 1) >> 1));
  }
  return c ? plane[at - 1] : r ? plane[at - cols] : 0;
}

void check_layout(size_t planes, int rows, int cols, int groups) {
  if (rows <= 0 || cols <= 0 || groups <= 0 || groups > 65536 || !planes)
    throw std::runtime_error("latent pack: invalid plane layout");
}

} // namespace

void encode_exact_planes(const float* values, size_t planes, int rows, int cols, int groups,
                         std::vector<uint8_t>& out) {
  check_layout(planes, rows, cols, groups);
  const size_t area = size_t(rows) * cols, count = planes * area;
  std::vector<int32_t> residual(count), plane(area);
  std::vector<double> energy(groups, 0.0);
  std::vector<size_t> members(groups, 0);
  BitWriter refinement;
  for (size_t p = 0; p < planes; ++p) {
    for (size_t i = 0; i < area; ++i) {
      uint32_t bits, refine;
      int refine_bits;
      std::memcpy(&bits, values + p * area + i, 4);
      plane[i] = coarse(bits, refine, refine_bits);
      refinement.put(refine, refine_bits);
    }
    double sum = 0;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c) {
        const size_t at = size_t(r) * cols + c;
        const int32_t d = plane[at] - predict(plane.data(), cols, r, c);
        residual[p * area + at] = d;
        sum += double(d) * d;
      }
    energy[p % groups] += sum;
    members[p % groups] += area;
  }
  std::vector<uint8_t> group_class(groups), classes(count);
  for (int g = 0; g < groups; ++g)
    group_class[g] = uint8_t(members[g] ? rms_class(std::sqrt(energy[g] / double(members[g]))) : 0);
  for (size_t p = 0; p < planes; ++p)
    std::memset(&classes[p * area], group_class[p % groups], area);
  ByteWriter w(out);
  w.bytes(group_class.data(), group_class.size());
  encode_integers(residual.data(), classes.data(), count, out);
  const std::vector<uint8_t> bits = refinement.finish();
  w.u64(bits.size());
  w.bytes(bits.data(), bits.size());
}

void decode_exact_planes(ByteReader& in, size_t planes, int rows, int cols, int groups,
                         float* values) {
  check_layout(planes, rows, cols, groups);
  const size_t area = size_t(rows) * cols, count = planes * area;
  const uint8_t* group_class = in.bytes(size_t(groups));
  std::vector<uint8_t> classes(count);
  for (size_t p = 0; p < planes; ++p) {
    if (group_class[p % groups] >= kClasses)
      throw std::runtime_error("latent pack: invalid scale class");
    std::memset(&classes[p * area], group_class[p % groups], area);
  }
  std::vector<int32_t> residual(count), plane(area);
  decode_integers(in, classes.data(), count, residual.data());
  classes = {};
  const size_t bit_bytes = in.count(1);
  BitReader refinement(in.bytes(bit_bytes), bit_bytes);
  for (size_t p = 0; p < planes; ++p) {
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c) {
        const size_t at = size_t(r) * cols + c;
        // Bounded so a damaged stream cannot overflow the next prediction.
        const int64_t v = int64_t(predict(plane.data(), cols, r, c)) + residual[p * area + at];
        if (v <= -(int64_t(1) << 24) || v >= int64_t(1) << 24)
          throw std::runtime_error("latent pack: corrupt exact stream");
        plane[at] = int32_t(v);
      }
    for (size_t i = 0; i < area; ++i) {
      uint32_t bits;
      if (plane[i] == 0) {
        bits = refinement.get(32);
      } else {
        const uint32_t magnitude = uint32_t(plane[i] < 0 ? -plane[i] : plane[i]);
        const int high = top_bit(magnitude), refine_bits = 23 - high;
        const uint32_t mantissa = magnitude << refine_bits | refinement.get(refine_bits);
        bits = (plane[i] < 0 ? 0x80000000u : 0u) | (kExponentLow + uint32_t(high)) << 23 |
               (mantissa & 0x7FFFFF);
      }
      std::memcpy(values + p * area + i, &bits, 4);
    }
  }
}

} // namespace slopfab::latent_pack
