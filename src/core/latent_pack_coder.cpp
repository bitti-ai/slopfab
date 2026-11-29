#include "latent_pack_coder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "slopfab/sha256.h"

namespace slopfab::latent_pack {
namespace {

// Classes 0..63 code a value directly. From class 64 up the nominal deviation
// exceeds 12 steps, so the value is halved once per octave and the eight
// tables of the last direct octave are reused, centred between integers.
constexpr int kDirectClasses = 64;
constexpr int kTables = kDirectClasses + kClassesPerOctave;
constexpr uint32_t kTotal = 1u << kPrecision;
constexpr uint32_t kStateLow = 1u << 16;

// round(exp(-2^(k - 24)) * 2^30), k = 0..29.
constexpr uint32_t kExpTable[30] = {
    0x3FFFFFC0u, 0x3FFFFF80u, 0x3FFFFF00u, 0x3FFFFE00u, 0x3FFFFC00u, 0x3FFFF800u,
    0x3FFFF000u, 0x3FFFE000u, 0x3FFFC000u, 0x3FFF8000u, 0x3FFF0002u, 0x3FFE0008u,
    0x3FFC0020u, 0x3FF80080u, 0x3FF00200u, 0x3FE007FFu, 0x3FC01FF5u, 0x3F807FABu,
    0x3F01FD58u, 0x3E07EAD5u, 0x3C1F57F8u, 0x387AD44Au, 0x31D7DF3Du, 0x26D165F9u,
    0x178B5636u, 0x08A95552u, 0x012C155Cu, 0x00057F08u, 0x00000079u, 0x00000000u};
// round(2^40 / (512 sigma^2)) for sigma = 0.05 * 2^(j / 8), j = 0..3: the
// exponent scale for distances measured in sixteenths of a quantiser step.
constexpr uint64_t kInverseVariance[4] = {0x00C800000000ULL, 0x00A82DE57E78ULL, 0x008D6BDE009BULL,
                                          0x0076EBB3BFB7ULL};
constexpr int kSubSamples = 8;

// exp(-t) in Q30 for t in Q24.
uint64_t exp_negative(uint64_t t) {
  if (t >> 30)
    return 0;
  uint64_t r = 1ull << 30;
  for (int k = 0; k < 30; ++k)
    if (t >> k & 1)
      r = r * kExpTable[k] >> 30;
  return r;
}

struct Tables {
  uint16_t freq[kTables][kSymbols];
  uint16_t start[kTables][kSymbols];
  uint8_t slot[kTables][kTotal];

  Tables() {
    for (int t = 0; t < kTables; ++t) {
      const bool centred = t >= kDirectClasses;
      const int cls = centred ? t - kClassesPerOctave : t;
      const uint64_t a = kInverseVariance[cls % 4] >> (cls / 4);
      uint64_t weight[kSymbols], sum = 0;
      for (int s = 0; s < kSymbols; ++s) {
        // Midpoint rule over the symbol's interval: [k - 1/2, k + 1/2) for a
        // direct class and [k, k + 1) for a centred one.
        weight[s] = 0;
        for (int j = 0; j < kSubSamples; ++j) {
          const int64_t d = 16 * int64_t(s - kMaxMagnitude) + 2 * j + (centred ? 1 : -7);
          const uint64_t x = uint64_t(d * d) * a >> 16;
          weight[s] += exp_negative(x) + (exp_negative(x / 9) >> 8);
        }
        sum += weight[s];
      }
      uint32_t used = 0;
      int mode = 0;
      for (int s = 0; s < kSymbols; ++s) {
        const uint64_t f = weight[s] * (kTotal - kSymbols) / sum;
        freq[t][s] = uint16_t(std::max<uint64_t>(1, f));
        used += freq[t][s];
        if (weight[s] > weight[mode])
          mode = s;
      }
      freq[t][mode] = uint16_t(freq[t][mode] + (kTotal - used));
      uint32_t at = 0;
      for (int s = 0; s < kSymbols; ++s) {
        start[t][s] = uint16_t(at);
        std::fill(slot[t] + at, slot[t] + at + freq[t][s], uint8_t(s));
        at += freq[t][s];
      }
    }
  }
};

const Tables& tables() {
  static const std::unique_ptr<const Tables> built = std::make_unique<Tables>();
  return *built;
}

int table_index(int cls) {
  return cls < kDirectClasses ? cls : kDirectClasses + (cls - kDirectClasses) % kClassesPerOctave;
}

void check_class(int cls) {
  if (cls < 0 || cls >= kClasses)
    throw std::runtime_error("latent pack: invalid scale class");
}

// Symbol and low bits of a value. Symbols 0 and kSymbols - 1 are escapes.
struct Split {
  int symbol;
  uint32_t low;
};

Split split(int32_t value, int shift) {
  const int64_t v = value;
  const int64_t high = v >= 0 ? v >> shift : -((-v + (int64_t(1) << shift) - 1) >> shift);
  const int64_t symbol = high + kMaxMagnitude;
  if (symbol <= 0)
    return {0, 0};
  if (symbol >= kSymbols - 1)
    return {kSymbols - 1, 0};
  return {int(symbol), uint32_t(v - high * (int64_t(1) << shift))};
}

} // namespace

double class_sigma(int cls) {
  return 0.05 * std::pow(2.0, double(cls) / kClassesPerOctave);
}

int sigma_class(double sigma) {
  if (!(sigma > 0))
    return 0;
  const double cls = std::floor(std::log2(sigma / 0.05) * kClassesPerOctave + 0.5);
  return int(std::min<double>(kClasses - 1, std::max(0.0, cls)));
}

namespace {
// Root mean square of a Gaussian of each nominal deviation after rounding to
// integers. Only the encoder consults this, so floating point is harmless.
const std::vector<double>& rounded_rms() {
  static const std::vector<double> rounded = [] {
    std::vector<double> table(kClasses);
    for (int cls = 0; cls < kClasses; ++cls) {
      const double sigma = class_sigma(cls);
      if (sigma > 8) {
        table[cls] = std::sqrt(sigma * sigma + 1.0 / 12);
        continue;
      }
      double sum = 0;
      for (int k = 1; k <= 80; ++k) {
        const double lo = (k - 0.5) / (sigma * std::sqrt(2.0));
        const double hi = (k + 0.5) / (sigma * std::sqrt(2.0));
        sum += double(k) * k * (std::erfc(lo) - std::erfc(hi));
      }
      table[cls] = std::sqrt(sum);
    }
    return table;
  }();
  return rounded;
}

// Cost in bits of every symbol of every table; escapes include their raw value.
const std::vector<float>& symbol_costs() {
  static const std::vector<float> costs = [] {
    std::vector<float> table(size_t(kTables) * kSymbols);
    for (int t = 0; t < kTables; ++t)
      for (int s = 0; s < kSymbols; ++s) {
        const double bits = kPrecision - std::log2(double(tables().freq[t][s]));
        table[size_t(t) * kSymbols + s] = float(bits + (s == 0 || s == kSymbols - 1 ? 32 : 0));
      }
    return table;
  }();
  return costs;
}
} // namespace

double class_rms(int cls) {
  check_class(cls);
  return rounded_rms()[cls];
}

int rms_class(double rms) {
  if (!(rms > 0))
    return 0;
  const auto& rounded = rounded_rms();
  int best = 0;
  double error = 1e300;
  for (int cls = 0; cls < kClasses; ++cls) {
    const double e = std::fabs(std::log(std::max(rounded[cls], 1e-30) / rms));
    if (e < error) {
      error = e;
      best = cls;
    }
  }
  return best;
}

float integer_cost(int32_t value, int cls) {
  const int shift = cls < kDirectClasses ? 0 : (cls - kDirectClasses) / kClassesPerOctave + 1;
  const int symbol = split(value, shift).symbol;
  const float bits = symbol_costs()[size_t(table_index(cls)) * kSymbols + symbol];
  return symbol == 0 || symbol == kSymbols - 1 ? bits : bits + float(shift);
}

int class_shift(int cls) {
  check_class(cls);
  return cls < kDirectClasses ? 0 : (cls - kDirectClasses) / kClassesPerOctave + 1;
}

const uint16_t* class_frequencies(int cls) {
  check_class(cls);
  return tables().freq[table_index(cls)];
}

std::string class_tables_digest() {
  std::vector<uint8_t> bytes;
  ByteWriter w(bytes);
  for (int t = 0; t < kTables; ++t)
    for (int s = 0; s < kSymbols; ++s) {
      w.u8(uint8_t(tables().freq[t][s]));
      w.u8(uint8_t(tables().freq[t][s] >> 8));
    }
  const auto digest = sha256_bytes(bytes.data(), bytes.size());
  static const char hex[] = "0123456789abcdef";
  std::string text;
  for (uint8_t b : digest) {
    text += hex[b >> 4];
    text += hex[b & 15];
  }
  return text;
}

void ByteWriter::u32(uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out_.push_back(uint8_t(v >> (8 * i)));
}

void ByteWriter::u64(uint64_t v) {
  for (int i = 0; i < 8; ++i)
    out_.push_back(uint8_t(v >> (8 * i)));
}

void ByteWriter::f32(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  u32(bits);
}

void ByteWriter::f64(double v) {
  uint64_t bits;
  std::memcpy(&bits, &v, 8);
  u64(bits);
}

void ByteWriter::bytes(const void* data, size_t count) {
  const auto* p = static_cast<const uint8_t*>(data);
  out_.insert(out_.end(), p, p + count);
}

const uint8_t* ByteReader::bytes(size_t count) {
  if (count > size_ - at_)
    throw std::runtime_error("latent pack: truncated data");
  const uint8_t* p = data_ + at_;
  at_ += count;
  return p;
}

uint8_t ByteReader::u8() {
  return *bytes(1);
}

uint32_t ByteReader::u32() {
  const uint8_t* p = bytes(4);
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

uint64_t ByteReader::u64() {
  const uint64_t low = u32();
  return low | uint64_t(u32()) << 32;
}

float ByteReader::f32() {
  const uint32_t bits = u32();
  float v;
  std::memcpy(&v, &bits, 4);
  return v;
}

double ByteReader::f64() {
  const uint64_t bits = u64();
  double v;
  std::memcpy(&v, &bits, 8);
  return v;
}

size_t ByteReader::count(size_t unit) {
  const uint64_t n = u64();
  if (n > remaining() / unit)
    throw std::runtime_error("latent pack: truncated data");
  return size_t(n);
}

void BitWriter::put(uint32_t value, int bits) {
  if (bits <= 0)
    return;
  hold_ = hold_ << bits | (bits == 32 ? value : value & ((1u << bits) - 1));
  held_ += bits;
  while (held_ >= 8) {
    held_ -= 8;
    out_.push_back(uint8_t(hold_ >> held_));
  }
}

std::vector<uint8_t> BitWriter::finish() {
  if (held_) {
    out_.push_back(uint8_t(hold_ << (8 - held_)));
    held_ = 0;
  }
  return std::move(out_);
}

uint32_t BitReader::get(int bits) {
  if (bits <= 0)
    return 0;
  while (held_ < bits) {
    if (at_ >= size_)
      throw std::runtime_error("latent pack: truncated bits");
    hold_ = hold_ << 8 | data_[at_++];
    held_ += 8;
  }
  held_ -= bits;
  return uint32_t(hold_ >> held_ & (bits == 32 ? 0xFFFFFFFFull : (1ull << bits) - 1));
}

void encode_integers(const int32_t* values, const uint8_t* classes, size_t count,
                     std::vector<uint8_t>& out) {
  const Tables& t = tables();
  BitWriter low;
  std::vector<int32_t> escapes;
  for (size_t i = 0; i < count; ++i) {
    const int shift = class_shift(classes[i]);
    const Split s = split(values[i], shift);
    if (s.symbol == 0 || s.symbol == kSymbols - 1)
      escapes.push_back(values[i]);
    else
      low.put(s.low, shift);
  }
  // rANS is last in, first out: encode backwards so decoding runs forwards.
  std::vector<uint16_t> words;
  words.reserve(count / 2 + 16);
  uint32_t x = kStateLow;
  for (size_t i = count; i-- > 0;) {
    const int cls = classes[i];
    const int table = table_index(cls);
    const int symbol = split(values[i], class_shift(cls)).symbol;
    const uint32_t f = t.freq[table][symbol];
    if (x >= uint64_t(f) << (32 - kPrecision)) {
      words.push_back(uint16_t(x));
      x >>= 16;
    }
    x = (x / f << kPrecision) + x % f + t.start[table][symbol];
  }
  const std::vector<uint8_t> bits = low.finish();
  ByteWriter w(out);
  w.u32(x);
  w.u64(words.size());
  for (size_t i = words.size(); i-- > 0;) {
    w.u8(uint8_t(words[i]));
    w.u8(uint8_t(words[i] >> 8));
  }
  w.u64(bits.size());
  w.bytes(bits.data(), bits.size());
  w.u64(escapes.size());
  for (int32_t e : escapes)
    w.u32(uint32_t(e));
}

void decode_integers(ByteReader& in, const uint8_t* classes, size_t count, int32_t* values) {
  const Tables& t = tables();
  uint32_t x = in.u32();
  const size_t word_count = in.count(2);
  const uint8_t* words = in.bytes(word_count * 2);
  const size_t bit_bytes = in.count(1);
  BitReader low(in.bytes(bit_bytes), bit_bytes);
  const size_t escape_count = in.count(4);
  ByteReader escapes(in.bytes(escape_count * 4), escape_count * 4);
  size_t word = 0;
  for (size_t i = 0; i < count; ++i) {
    const int cls = classes[i];
    check_class(cls);
    const int table = table_index(cls);
    const uint32_t slot = x & (kTotal - 1);
    const int symbol = t.slot[table][slot];
    x = t.freq[table][symbol] * (x >> kPrecision) + slot - t.start[table][symbol];
    if (x < kStateLow) {
      if (word >= word_count)
        throw std::runtime_error("latent pack: truncated entropy stream");
      x = x << 16 | uint32_t(words[2 * word]) | uint32_t(words[2 * word + 1]) << 8;
      ++word;
    }
    if (symbol == 0 || symbol == kSymbols - 1) {
      values[i] = int32_t(escapes.u32());
    } else {
      const int shift = class_shift(cls);
      const int64_t high = int64_t(symbol) - kMaxMagnitude;
      values[i] = int32_t(high * (int64_t(1) << shift) + int64_t(low.get(shift)));
    }
  }
  // A valid stream returns the coder to its initial state having used every word.
  if (x != kStateLow || word != word_count || escapes.remaining())
    throw std::runtime_error("latent pack: corrupt entropy stream");
}

void encode_integers(const std::vector<int32_t>& values, int cls, std::vector<uint8_t>& out) {
  check_class(cls);
  const std::vector<uint8_t> classes(values.size(), uint8_t(cls));
  encode_integers(values.data(), classes.data(), values.size(), out);
}

std::vector<int32_t> decode_integers(ByteReader& in, int cls, size_t count) {
  check_class(cls);
  const std::vector<uint8_t> classes(count, uint8_t(cls));
  std::vector<int32_t> values(count);
  decode_integers(in, classes.data(), count, values.data());
  return values;
}

} // namespace slopfab::latent_pack
