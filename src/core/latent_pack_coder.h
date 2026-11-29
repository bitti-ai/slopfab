// Entropy coding for packed latent archives (see docs/latent_packing.md).
//
// Signed integers are coded with a static rANS coder. Each value names one of
// 160 scale classes, eight per octave of standard deviation; the class picks a
// discretised Gaussian with a small wide component for outliers. Values too
// large for a class's 193-symbol alphabet are split into an entropy-coded high
// part and raw low bits, or escaped whole.
//
// The probability tables are part of the format. They are built with integer
// arithmetic only, so a pack written on one platform decodes on any other
// regardless of the math library or floating point contraction in use.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace slopfab::latent_pack {

inline constexpr int kClasses = 160;
inline constexpr int kClassesPerOctave = 8;
inline constexpr int kMaxMagnitude = 96;
inline constexpr int kSymbols = 2 * kMaxMagnitude + 1;
inline constexpr int kPrecision = 15;

// Nominal standard deviation of a class, 0.05 * 2^(cls / 8), and its inverse.
double class_sigma(int cls);
int sigma_class(double sigma);
// The class that best models integers of this root mean square, assuming they
// are a rounded Gaussian. This is how an encoder should choose a class.
int rms_class(double rms);
// Root mean square of integers drawn from a class's rounded Gaussian.
double class_rms(int cls);
// Raw low bits carried beside the entropy-coded part of a value.
int class_shift(int cls);
// Bits spent on `value` under `cls`, including raw low bits and escapes. For
// encoder decisions only; it is never needed to decode.
float integer_cost(int32_t value, int cls);
// Frequencies of one class; they sum to 1 << kPrecision and none is zero.
const uint16_t* class_frequencies(int cls);
// SHA-256 over every table, as lowercase hex. Fixed by the format version.
std::string class_tables_digest();

class ByteWriter {
public:
  explicit ByteWriter(std::vector<uint8_t>& out) : out_(out) {
  }

  void u8(uint8_t v) {
    out_.push_back(v);
  }

  void u32(uint32_t v);
  void u64(uint64_t v);
  void f32(float v);
  void f64(double v);
  void bytes(const void* data, size_t count);

private:
  std::vector<uint8_t>& out_;
};

// Bounds-checked reader over untrusted bytes. Every overrun throws.
class ByteReader {
public:
  ByteReader(const uint8_t* data, size_t size) : data_(data), size_(size) {
  }

  uint8_t u8();
  uint32_t u32();
  uint64_t u64();
  float f32();
  double f64();
  // Returns a pointer into the buffer and advances past `count` bytes.
  const uint8_t* bytes(size_t count);
  // A count read from the stream, rejected unless `count * unit` bytes remain.
  size_t count(size_t unit);

  size_t remaining() const {
    return size_ - at_;
  }

private:
  const uint8_t* data_;
  size_t size_, at_ = 0;
};

// MSB-first bit packing for raw, incompressible bits.
class BitWriter {
public:
  void put(uint32_t value, int bits);
  // Pads the final byte with zeros.
  std::vector<uint8_t> finish();

private:
  std::vector<uint8_t> out_;
  uint64_t hold_ = 0;
  int held_ = 0;
};

class BitReader {
public:
  BitReader(const uint8_t* data, size_t size) : data_(data), size_(size) {
  }

  uint32_t get(int bits);

private:
  const uint8_t* data_;
  size_t size_, at_ = 0;
  uint64_t hold_ = 0;
  int held_ = 0;
};

// Appends a self-delimiting stream holding `count` values. classes[i] is the
// scale class of values[i] and must be supplied again, unchanged, to decode.
void encode_integers(const int32_t* values, const uint8_t* classes, size_t count,
                     std::vector<uint8_t>& out);
// Throws std::runtime_error on truncated or inconsistent input.
void decode_integers(ByteReader& in, const uint8_t* classes, size_t count, int32_t* values);
// One class for every value.
void encode_integers(const std::vector<int32_t>& values, int cls, std::vector<uint8_t>& out);
std::vector<int32_t> decode_integers(ByteReader& in, int cls, size_t count);

} // namespace slopfab::latent_pack
