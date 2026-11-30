#include "slopfab/latent_pack.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

#include "latent_pack_coder.h"
#include "latent_pack_exact.h"
#include "latent_pack_parallel.h"
#include "latent_pack_transform.h"
#include "slopfab/continuation.h"
#include "slopfab/json.h"
#include "slopfab/sha256.h"

namespace slopfab {
namespace {

using namespace latent_pack;
namespace fs = std::filesystem;

constexpr char kMagic[4] = {'H', '3', 'L', 'P'};
constexpr uint32_t kVersion = 1;
// Signature, version, directory size and the directory's SHA-256.
constexpr int kPrefixBytes = 4 + 4 + 8 + 32;
constexpr int kAudioBlock = 64; // audio latents per stored block; the last may be shorter
constexpr uint64_t kMaxSegmentValues = uint64_t(1) << 31;
constexpr uint64_t kMaxHeaderBytes = uint64_t(1) << 28;

[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error("latent pack: " + what);
}

void require(bool ok, const char* what) {
  if (!ok)
    fail(what);
}

std::string hex_digest(const void* data, size_t bytes) {
  static const char hex[] = "0123456789abcdef";
  std::string out;
  for (uint8_t b : sha256_bytes(data, bytes)) {
    out += hex[b >> 4];
    out += hex[b & 15];
  }
  return out;
}

// A unit's place in the pack: segment index and position inside it.
using Ref = std::pair<int, int>;

struct VideoSegment {
  bool exact = false;
  SegmentShape shape;
  uint64_t offset = 0, bytes = 0;
  std::string digest; // SHA-256 of the coded bytes, lowercase hex
};

struct AudioSegment {
  bool exact = false;
  int blocks = 0, latents = 0, channels = 0,
      features = 0; // values: [blocks][channels][latents][features]
  uint64_t offset = 0, bytes = 0;
  std::string digest;

  size_t block_values() const {
    return size_t(channels) * latents * features;
  }

  size_t values() const {
    return size_t(blocks) * block_values();
  }
};

struct Archive {
  std::string name, header;
  int channels = 0, latent_frames = 0, latent_height = 0, latent_width = 0;
  int patch_height = 0, patch_width = 0, unit_frames = 0;
  int audio_channels = 0, audio_latents = 0, audio_features = 0;
  int width = 0, height = 0, frames = 0;
  std::vector<Ref> video, audio;

  int64_t video_rows() const {
    return int64_t(latent_frames) * (latent_height / patch_height) * (latent_width / patch_width);
  }

  int video_columns() const {
    return channels * patch_height * patch_width;
  }

  uint64_t original_bytes() const {
    return 8 + header.size() +
           4 * (uint64_t(video_rows()) * video_columns() +
                uint64_t(audio_channels) * audio_latents * audio_features);
  }
};

struct Directory {
  bool lossless = false, weighted = false;
  double step = 0, audio_step = 0;
  uint64_t weights_offset = 0, weights_bytes = 0;
  std::string weights_digest;
  std::vector<Archive> archives;
  std::vector<VideoSegment> video_segments;
  std::vector<AudioSegment> audio_segments;
  uint64_t payload_start = 0, payload_bytes = 0;
};

// --- archive files -----------------------------------------------------------

bool plain_name(const std::string& name) {
  if (name.empty() || name.size() > 255 || name == "." || name == "..")
    return false;
  for (unsigned char c : name)
    if (c < 32 || c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' ||
        c == '<' || c == '>' || c == '|')
      return false;
  return true;
}

// Confirms the safetensors header describes exactly the two row tensors, in
// file order, so header + video + audio reproduces the archive byte for byte.
void check_archive_header(const std::string& header, const Archive& a) {
  const json::Value root = json::parse(header);
  require(root.is_object(), "archive header is not an object");
  auto tensor = [&](const char* name, int64_t rows, int64_t columns, uint64_t begin) {
    const json::Value* t = root.find(name);
    require(t && t->is_object(), "archive header lacks a row tensor");
    const json::Value* dtype = t->find("dtype");
    const json::Value* shape = t->find("shape");
    const json::Value* offsets = t->find("data_offsets");
    require(dtype && dtype->is_string() && dtype->as_string() == "F32", "row tensor is not F32");
    require(shape && shape->is_array() && shape->as_array().size() == 2 &&
                shape->as_array()[0].as_number() == double(rows) &&
                shape->as_array()[1].as_number() == double(columns),
            "row tensor shape disagrees with the clip");
    const uint64_t end = begin + uint64_t(rows) * uint64_t(columns) * 4;
    require(offsets && offsets->is_array() && offsets->as_array().size() == 2 &&
                offsets->as_array()[0].as_number() == double(begin) &&
                offsets->as_array()[1].as_number() == double(end),
            "unsupported tensor layout");
    return end;
  };
  const uint64_t video_end = tensor("video_rows", a.video_rows(), a.video_columns(), 0);
  tensor("audio_rows", int64_t(a.audio_channels) * a.audio_latents, a.audio_features, video_end);
  for (const auto& item : root.as_object())
    require(item.first == "__metadata__" || item.first == "video_rows" ||
                item.first == "audio_rows",
            "archive holds unexpected tensors");
}

std::string read_archive_header(const std::string& path) {
  std::ifstream in(fs::u8path(path), std::ios::binary);
  uint8_t prefix[8];
  if (!in.read(reinterpret_cast<char*>(prefix), 8))
    fail("cannot read " + path);
  uint64_t bytes = 0;
  for (int i = 0; i < 8; ++i)
    bytes |= uint64_t(prefix[i]) << (8 * i);
  require(bytes <= kMaxHeaderBytes, "archive header is too large");
  std::string header(size_t(bytes), '\0');
  if (!in.read(header.data(), std::streamsize(bytes)))
    fail("cannot read " + path);
  return header;
}

// rows [frames * hp * wp][channels * ph * pw] -> [frames][channels][height][width].
// The rows of one latent frame hold exactly that frame's values.
std::vector<float> unpatch(const std::vector<float>& rows, const Archive& a) {
  const int C = a.channels, H = a.latent_height, W = a.latent_width, ph = a.patch_height,
            pw = a.patch_width;
  const size_t frame_values = size_t(C) * H * W;
  std::vector<float> x(size_t(a.latent_frames) * frame_values);
  parallel_for(a.latent_frames, [&](int t) {
    const float* source = &rows[size_t(t) * frame_values];
    float* frame = &x[size_t(t) * frame_values];
    for (int y = 0; y < H / ph; ++y)
      for (int xx = 0; xx < W / pw; ++xx)
        for (int c = 0; c < C; ++c)
          for (int i = 0; i < ph; ++i)
            for (int j = 0; j < pw; ++j)
              frame[(size_t(c) * H + y * ph + i) * W + xx * pw + j] = *source++;
  });
  return x;
}

// One latent frame [channels][height][width] -> its rows.
void patch_frame(const float* frame, const Archive& a, float* rows) {
  const int C = a.channels, H = a.latent_height, W = a.latent_width, ph = a.patch_height,
            pw = a.patch_width;
  for (int y = 0; y < H / ph; ++y)
    for (int xx = 0; xx < W / pw; ++xx)
      for (int c = 0; c < C; ++c)
        for (int i = 0; i < ph; ++i)
          for (int j = 0; j < pw; ++j)
            *rows++ = frame[(size_t(c) * H + y * ph + i) * W + xx * pw + j];
}

std::string unit_key(const float* data, size_t count, std::initializer_list<int> shape) {
  const auto digest = sha256_bytes(data, count * sizeof(float));
  std::string key(reinterpret_cast<const char*>(digest.data()), digest.size());
  for (int d : shape)
    key += ':' + std::to_string(d);
  return key;
}

// --- segment coding ----------------------------------------------------------

void encode_audio(const std::vector<float>& values, const AudioSegment& s, double step,
                  std::vector<uint8_t>& out, bool& exact) {
  const size_t count = values.size();
  exact = exact || !(step > 0);
  std::vector<int32_t> q(exact ? 0 : count);
  for (size_t i = 0; i < q.size() && !exact; ++i) {
    const double scaled = double(values[i]) / step;
    if (std::fabs(scaled) < double(1 << 30))
      q[i] = int32_t(std::lround(scaled));
    else
      exact = true; // also taken for NaN
  }
  if (exact) {
    encode_exact_planes(values.data(), size_t(s.blocks) * s.channels, s.latents, s.features, 1,
                        out);
    return;
  }
  std::vector<double> energy(s.features, 0.0);
  for (size_t i = 0; i < count; ++i)
    energy[i % s.features] += double(q[i]) * q[i];
  std::vector<uint8_t> feature_class(s.features), classes(count);
  for (int f = 0; f < s.features; ++f)
    feature_class[f] = uint8_t(rms_class(std::sqrt(energy[f] * s.features / double(count))));
  for (size_t i = 0; i < count; ++i)
    classes[i] = feature_class[i % s.features];
  ByteWriter w(out);
  w.f64(step);
  w.bytes(feature_class.data(), feature_class.size());
  encode_integers(q.data(), classes.data(), count, out);
}

std::vector<float> decode_audio(ByteReader& in, const AudioSegment& s) {
  std::vector<float> values(s.values());
  if (s.exact) {
    decode_exact_planes(in, size_t(s.blocks) * s.channels, s.latents, s.features, 1, values.data());
    return values;
  }
  const double step = in.f64();
  require(step > 0 && std::isfinite(step), "invalid audio step");
  const uint8_t* feature_class = in.bytes(size_t(s.features));
  std::vector<uint8_t> classes(values.size());
  for (size_t i = 0; i < classes.size(); ++i) {
    classes[i] = feature_class[i % s.features];
    require(classes[i] < kClasses, "invalid scale class");
  }
  std::vector<int32_t> q(values.size());
  decode_integers(in, classes.data(), q.size(), q.data());
  for (size_t i = 0; i < q.size(); ++i)
    values[i] = float(double(q[i]) * step);
  return values;
}

std::vector<float> decode_video(ByteReader& in, const VideoSegment& s, const Weights& weights) {
  std::vector<float> values(s.shape.values());
  if (s.exact)
    decode_exact_planes(in, size_t(s.shape.units) * s.shape.frames * s.shape.channels,
                        s.shape.height, s.shape.width, s.shape.frames * s.shape.channels,
                        values.data());
  else
    decode_transform_segment(in, s.shape, weights, values.data());
  return values;
}

// --- directory ---------------------------------------------------------------

json::Value number(double v) {
  return json::Value(v);
}

json::Value refs_json(const std::vector<Ref>& refs) {
  json::Array flat;
  for (const Ref& r : refs) {
    flat.push_back(number(r.first));
    flat.push_back(number(r.second));
  }
  return json::Value(std::move(flat));
}

std::string directory_json(const Directory& d) {
  json::Array archives, video, audio;
  for (const Archive& a : d.archives)
    archives.emplace_back(json::Object{{"name", json::Value(a.name)},
                                       {"header", json::Value(a.header)},
                                       {"channels", number(a.channels)},
                                       {"latent_frames", number(a.latent_frames)},
                                       {"latent_height", number(a.latent_height)},
                                       {"latent_width", number(a.latent_width)},
                                       {"patch_height", number(a.patch_height)},
                                       {"patch_width", number(a.patch_width)},
                                       {"unit_frames", number(a.unit_frames)},
                                       {"audio_channels", number(a.audio_channels)},
                                       {"audio_latents", number(a.audio_latents)},
                                       {"audio_features", number(a.audio_features)},
                                       {"width", number(a.width)},
                                       {"height", number(a.height)},
                                       {"frames", number(a.frames)},
                                       {"video", refs_json(a.video)},
                                       {"audio", refs_json(a.audio)}});
  for (const VideoSegment& s : d.video_segments)
    video.emplace_back(
        json::Object{{"coding", json::Value(std::string(s.exact ? "exact" : "transform"))},
                     {"units", number(s.shape.units)},
                     {"frames", number(s.shape.frames)},
                     {"channels", number(s.shape.channels)},
                     {"height", number(s.shape.height)},
                     {"width", number(s.shape.width)},
                     {"offset", number(double(s.offset))},
                     {"bytes", number(double(s.bytes))},
                     {"sha256", json::Value(s.digest)}});
  for (const AudioSegment& s : d.audio_segments)
    audio.emplace_back(
        json::Object{{"coding", json::Value(std::string(s.exact ? "exact" : "quantized"))},
                     {"blocks", number(s.blocks)},
                     {"latents", number(s.latents)},
                     {"channels", number(s.channels)},
                     {"features", number(s.features)},
                     {"offset", number(double(s.offset))},
                     {"bytes", number(double(s.bytes))},
                     {"sha256", json::Value(s.digest)}});
  return json::stringify(json::Value(json::Object{
      {"format", json::Value(std::string("slopfab-latent-pack"))},
      {"version", number(kVersion)},
      {"mode", json::Value(std::string(d.lossless ? "lossless" : "lossy"))},
      {"step", number(d.step)},
      {"audio_step", number(d.audio_step)},
      {"tables", json::Value(class_tables_digest())},
      {"weights", json::Value(json::Object{{"offset", number(double(d.weights_offset))},
                                           {"bytes", number(double(d.weights_bytes))},
                                           {"sha256", json::Value(d.weights_digest)}})},
      {"archives", json::Value(std::move(archives))},
      {"video_segments", json::Value(std::move(video))},
      {"audio_segments", json::Value(std::move(audio))}}));
}

// Bounded integer field of untrusted JSON.
int64_t integer(const json::Value& object, const char* key, int64_t low, int64_t high) {
  const json::Value* v = object.find(key);
  if (!v || !v->is_number())
    fail(std::string("missing field ") + key);
  const double n = v->as_number();
  if (!(n >= double(low) && n <= double(high)) || n != std::floor(n))
    fail(std::string("invalid field ") + key);
  return int64_t(n);
}

const json::Array& array(const json::Value& object, const char* key) {
  const json::Value* v = object.find(key);
  if (!v || !v->is_array())
    fail(std::string("missing field ") + key);
  return v->as_array();
}

const std::string& text(const json::Value& object, const char* key) {
  const json::Value* v = object.find(key);
  if (!v || !v->is_string())
    fail(std::string("missing field ") + key);
  return v->as_string();
}

std::vector<Ref> refs(const json::Value& object, const char* key) {
  const json::Array& flat = array(object, key);
  require(flat.size() % 2 == 0, "invalid unit references");
  std::vector<Ref> out;
  for (size_t i = 0; i < flat.size(); i += 2) {
    require(flat[i].is_number() && flat[i + 1].is_number(), "invalid unit references");
    const double seg = flat[i].as_number(), index = flat[i + 1].as_number();
    require(seg >= 0 && seg < 1e9 && index >= 0 && index < 1e9 && seg == std::floor(seg) &&
                index == std::floor(index),
            "invalid unit references");
    out.emplace_back(int(seg), int(index));
  }
  return out;
}

Directory parse_directory(const std::string& header, uint64_t payload_start, uint64_t file_bytes) {
  const json::Value root = json::parse(header);
  require(root.is_object() && text(root, "format") == "slopfab-latent-pack",
          "not a latent pack directory");
  require(uint32_t(integer(root, "version", 0, 1 << 30)) == kVersion, "unsupported pack version");
  require(text(root, "tables") == class_tables_digest(),
          "pack was written with different entropy tables");
  Directory d;
  d.payload_start = payload_start;
  d.payload_bytes = file_bytes - payload_start;
  const std::string& mode = text(root, "mode");
  require(mode == "lossy" || mode == "lossless", "unknown pack mode");
  d.lossless = mode == "lossless";
  if (const json::Value* v = root.find("step"); v && v->is_number())
    d.step = v->as_number();
  if (const json::Value* v = root.find("audio_step"); v && v->is_number())
    d.audio_step = v->as_number();
  auto span = [&](const json::Value& object, uint64_t& offset, uint64_t& bytes,
                  std::string& digest) {
    offset = uint64_t(integer(object, "offset", 0, int64_t(1) << 52));
    bytes = uint64_t(integer(object, "bytes", 0, int64_t(1) << 52));
    require(offset <= d.payload_bytes && bytes <= d.payload_bytes - offset,
            "segment lies outside the file");
    digest = text(object, "sha256");
  };
  const json::Value* weights = root.find("weights");
  require(weights && weights->is_object(), "missing field weights");
  span(*weights, d.weights_offset, d.weights_bytes, d.weights_digest);
  d.weighted = d.weights_bytes != 0;
  if (!d.weighted)
    d.weights_digest.clear();

  for (const json::Value& item : array(root, "video_segments")) {
    VideoSegment s;
    const std::string& coding = text(item, "coding");
    require(coding == "transform" || coding == "exact", "unknown video coding");
    s.exact = coding == "exact";
    s.shape.units = int(integer(item, "units", 1, 1 << 24));
    s.shape.frames = int(integer(item, "frames", 1, 64));
    s.shape.channels = int(integer(item, "channels", 1, 1024));
    s.shape.height = int(integer(item, "height", 1, 1 << 14));
    s.shape.width = int(integer(item, "width", 1, 1 << 14));
    require(uint64_t(s.shape.units) * s.shape.frames * s.shape.channels <=
                kMaxSegmentValues / s.shape.height / s.shape.width,
            "video segment is too large");
    span(item, s.offset, s.bytes, s.digest);
    d.video_segments.push_back(s);
  }
  for (const json::Value& item : array(root, "audio_segments")) {
    AudioSegment s;
    const std::string& coding = text(item, "coding");
    require(coding == "quantized" || coding == "exact", "unknown audio coding");
    s.exact = coding == "exact";
    s.blocks = int(integer(item, "blocks", 1, 1 << 24));
    s.latents = int(integer(item, "latents", 1, kAudioBlock));
    s.channels = int(integer(item, "channels", 1, 16));
    s.features = int(integer(item, "features", 1, 4096));
    require(uint64_t(s.blocks) * s.channels * s.features <= kMaxSegmentValues / kAudioBlock,
            "audio segment is too large");
    span(item, s.offset, s.bytes, s.digest);
    d.audio_segments.push_back(s);
  }
  std::set<std::string> names;
  for (const json::Value& item : array(root, "archives")) {
    Archive a;
    a.name = text(item, "name");
    require(plain_name(a.name), "archive name is not a plain file name");
    require(names.insert(a.name).second, "duplicate archive name");
    a.header = text(item, "header");
    require(a.header.size() <= kMaxHeaderBytes, "archive header is too large");
    a.channels = int(integer(item, "channels", 1, 1024));
    a.latent_frames = int(integer(item, "latent_frames", 1, 1 << 24));
    a.patch_height = int(integer(item, "patch_height", 1, 16));
    a.patch_width = int(integer(item, "patch_width", 1, 16));
    a.latent_height = int(integer(item, "latent_height", 1, 1 << 14));
    a.latent_width = int(integer(item, "latent_width", 1, 1 << 14));
    require(a.latent_height % a.patch_height == 0 && a.latent_width % a.patch_width == 0,
            "latent size is not a multiple of the patch size");
    a.unit_frames = int(integer(item, "unit_frames", 1, 64));
    a.audio_channels = int(integer(item, "audio_channels", 0, 16));
    a.audio_latents = int(integer(item, "audio_latents", 0, 1 << 28));
    a.audio_features = int(integer(item, "audio_features", 1, 4096));
    a.width = int(integer(item, "width", 0, 1 << 20));
    a.height = int(integer(item, "height", 0, 1 << 20));
    a.frames = int(integer(item, "frames", 0, 1 << 28));
    require(uint64_t(a.latent_frames) * a.channels <=
                kMaxSegmentValues / a.latent_height / a.latent_width,
            "archive is too large");
    a.video = refs(item, "video");
    a.audio = refs(item, "audio");
    // The units must tile the clip exactly, each from a segment of its shape.
    require(a.video.size() == size_t((a.latent_frames + a.unit_frames - 1) / a.unit_frames),
            "video units do not cover the clip");
    for (size_t j = 0; j < a.video.size(); ++j) {
      require(size_t(a.video[j].first) < d.video_segments.size(), "invalid video segment");
      const SegmentShape& s = d.video_segments[a.video[j].first].shape;
      const int expected = std::min(a.unit_frames, a.latent_frames - int(j) * a.unit_frames);
      require(a.video[j].second < s.units && s.frames == expected && s.channels == a.channels &&
                  s.height == a.latent_height && s.width == a.latent_width,
              "video unit does not match the clip");
    }
    const bool has_audio = a.audio_channels && a.audio_latents;
    require(a.audio.size() ==
                size_t(has_audio ? (a.audio_latents + kAudioBlock - 1) / kAudioBlock : 0),
            "audio blocks do not cover the clip");
    for (size_t j = 0; j < a.audio.size(); ++j) {
      require(size_t(a.audio[j].first) < d.audio_segments.size(), "invalid audio segment");
      const AudioSegment& s = d.audio_segments[a.audio[j].first];
      const int expected = std::min(kAudioBlock, a.audio_latents - int(j) * kAudioBlock);
      require(a.audio[j].second < s.blocks && s.latents == expected &&
                  s.channels == a.audio_channels && s.features == a.audio_features,
              "audio block does not match the clip");
    }
    check_archive_header(a.header, a);
    d.archives.push_back(std::move(a));
  }
  return d;
}

struct PackFile {
  std::ifstream in;
  Directory directory;

  explicit PackFile(const std::string& path) : in(fs::u8path(path), std::ios::binary) {
    if (!in)
      fail("cannot open " + path);
    uint8_t prefix[kPrefixBytes];
    if (!in.read(reinterpret_cast<char*>(prefix), kPrefixBytes) ||
        std::memcmp(prefix, kMagic, 4) != 0) {
      if (in.gcount() >= 4 && std::memcmp(prefix, "H3LZ", 4) == 0)
        fail("this is a prototype h3z.py container; unpack it with that tool and pack again");
      fail("not a latent pack: " + path);
    }
    ByteReader r(prefix + 4, 12);
    require(r.u32() == kVersion, "unsupported pack version");
    const uint64_t header_bytes = r.u64();
    in.seekg(0, std::ios::end);
    const uint64_t file_bytes = uint64_t(in.tellg());
    require(header_bytes <= kMaxHeaderBytes && header_bytes <= file_bytes - kPrefixBytes,
            "truncated pack directory");
    std::string header(size_t(header_bytes), '\0');
    in.seekg(kPrefixBytes);
    if (!in.read(header.data(), std::streamsize(header_bytes)))
      fail("truncated pack directory");
    const auto digest = sha256_bytes(header.data(), header.size());
    require(std::memcmp(digest.data(), prefix + 16, digest.size()) == 0,
            "pack directory is damaged");
    directory = parse_directory(header, kPrefixBytes + header_bytes, file_bytes);
  }

  // Every read is checked against the digest recorded in the directory.
  std::vector<uint8_t> read(uint64_t offset, uint64_t bytes, const std::string& digest) {
    std::vector<uint8_t> data(static_cast<size_t>(bytes));
    in.clear();
    in.seekg(std::streamoff(directory.payload_start + offset));
    if (bytes && !in.read(reinterpret_cast<char*>(data.data()), std::streamsize(bytes)))
      fail("truncated pack");
    require(hex_digest(data.data(), data.size()) == digest, "pack data is damaged");
    return data;
  }

  Weights weights() {
    Weights w;
    if (!directory.weighted)
      return w;
    const auto data =
        read(directory.weights_offset, directory.weights_bytes, directory.weights_digest);
    ByteReader r(data.data(), data.size());
    const uint32_t channels = r.u32(), positions = r.u32();
    require(channels >= 1 && channels <= 1024 && positions <= 64 &&
                r.remaining() == (uint64_t(channels) * channels + positions) * 8,
            "invalid weights");
    for (uint32_t i = 0; i < channels * channels; ++i)
      w.channel.push_back(r.f64());
    for (uint32_t i = 0; i < positions; ++i)
      w.position.push_back(r.f64());
    for (double v : w.channel)
      require(std::isfinite(v), "invalid weights");
    return w;
  }
};

// Writes beside the destination, then replaces it.
struct Part {
  const void* data;
  size_t bytes;
};

void write_file(const fs::path& target, const std::vector<Part>& parts) {
  static std::atomic<uint64_t> serial{0};
  fs::path temporary = target;
  temporary += ".pending-" +
               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
               std::to_string(serial.fetch_add(1));

  struct Cleanup {
    fs::path path;

    ~Cleanup() {
      std::error_code ec;
      fs::remove(path, ec);
    }
  } cleanup{temporary};

  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    for (const Part& part : parts)
      out.write(static_cast<const char*>(part.data), std::streamsize(part.bytes));
    out.flush();
    if (!out)
      fail("cannot write " + target.u8string());
  }
  fs::rename(temporary, target);
}

// Tensor data is little-endian float32: the values as they are in memory on a
// little-endian host, converted into `scratch` elsewhere.
Part float_part(const std::vector<float>& values, std::vector<uint8_t>& scratch) {
  const uint16_t probe = 1;
  uint8_t low;
  std::memcpy(&low, &probe, 1);
  if (low == 1)
    return {values.data(), values.size() * 4};
  scratch.resize(values.size() * 4);
  for (size_t i = 0; i < values.size(); ++i) {
    uint32_t bits;
    std::memcpy(&bits, &values[i], 4);
    for (int b = 0; b < 4; ++b)
      scratch[i * 4 + b] = uint8_t(bits >> (8 * b));
  }
  return {scratch.data(), scratch.size()};
}

LatentPackInfo info_of(const Directory& d, uint64_t packed_bytes) {
  LatentPackInfo info;
  info.lossless = d.lossless;
  info.decoder_weighting = d.weighted;
  info.step = d.step;
  info.audio_step = d.audio_step;
  info.packed_bytes = packed_bytes;
  std::set<Ref> seen;
  for (const Archive& a : d.archives) {
    LatentPackArchive out;
    out.name = a.name;
    out.width = a.width;
    out.height = a.height;
    out.frames = a.frames;
    out.latent_frames = a.latent_frames;
    for (const Ref& r : a.video)
      if (seen.insert(r).second)
        out.new_latent_frames += d.video_segments[r.first].shape.frames;
    out.original_bytes = a.original_bytes();
    info.original_bytes += out.original_bytes;
    info.archives.push_back(std::move(out));
  }
  return info;
}

} // namespace

bool is_latent_pack(const std::string& path) {
  std::ifstream in(fs::u8path(path), std::ios::binary);
  char magic[4];
  return in.read(magic, 4) && std::memcmp(magic, kMagic, 4) == 0;
}

LatentPackInfo pack_latents(const std::vector<std::string>& inputs, const std::string& output,
                            const LatentPackOptions& options) {
  if (inputs.empty())
    throw std::invalid_argument("latent pack: no input archives");
  if (output.empty())
    throw std::invalid_argument("latent pack: empty output path");
  Directory d;
  d.lossless = options.lossless;
  if (!d.lossless) {
    d.step = options.step > 0 ? options.step : quality_step(options.quality);
    d.audio_step = options.audio_step;
    if (!(d.step > 0) || !std::isfinite(d.step) || !(d.audio_step > 0) ||
        !std::isfinite(d.audio_step))
      throw std::invalid_argument(
          "latent pack: quality, step and audio step must be finite and positive");
  }
  if (!options.segment_values)
    throw std::invalid_argument("latent pack: segment_values must be positive");
  std::vector<uint8_t> payload;
  Weights weights;
  if (!d.lossless && options.decoder_weighting) {
    weights = h3_video_weights();
    ByteWriter w(payload);
    w.u32(24);
    w.u32(uint32_t(weights.position.size()));
    for (double v : weights.channel)
      w.f64(v);
    for (double v : weights.position)
      w.f64(v);
    d.weights_bytes = payload.size();
    d.weights_digest = hex_digest(payload.data(), payload.size());
    d.weighted = true;
  }

  struct Unit {
    Ref ref;
    double squared_error = 0, max_error = 0;
  };

  std::map<std::string, Unit> video_units;
  std::map<std::string, Ref> audio_units;
  std::set<std::string> names;
  std::vector<LatentPackArchive> report;

  for (const std::string& input : inputs) {
    const auto clip = LatentClip::load(input);
    const auto layout = clip->layout();
    Archive a;
    a.name = fs::u8path(input).filename().u8string();
    if (!plain_name(a.name))
      fail("unsupported archive file name: " + a.name);
    if (!names.insert(a.name).second)
      fail("two inputs are named " + a.name + "; archive names must differ");
    a.channels = clip->geometry.video_channels;
    a.patch_height = clip->geometry.patch_height;
    a.patch_width = clip->geometry.patch_width;
    a.unit_frames = clip->geometry.latents_per_chunk;
    a.latent_frames = layout.num_latent_frames;
    a.latent_height = layout.latent_height;
    a.latent_width = layout.latent_width;
    a.audio_channels = clip->geometry.audio_channels;
    a.audio_latents = layout.num_audio_latents;
    a.audio_features = clip->geometry.audio_features;
    a.width = clip->width;
    a.height = clip->height;
    a.frames = clip->frames;
    a.header = read_archive_header(input);
    check_archive_header(a.header, a);
    const bool weighted =
        d.weighted && a.channels == 24 && a.unit_frames <= int(weights.position.size());
    if (d.weighted && !weighted)
      fail("decoder weighting is only defined for 24-channel H3 latents; disable it for " + a.name);

    // Video: one unit per window of the H3 timeline.
    const std::vector<float> x = unpatch(clip->video_rows, a);
    const size_t frame_values = size_t(a.channels) * a.latent_height * a.latent_width;
    std::map<int, std::vector<std::pair<int, std::string>>> fresh; // length -> (start, key)
    // Hashing every window is a large share of packing, so it runs on all threads.
    const int windows = (a.latent_frames + a.unit_frames - 1) / a.unit_frames;
    std::vector<std::string> keys(windows);
    parallel_for(windows, [&](int n) {
      const int start = n * a.unit_frames;
      const int length = std::min(a.unit_frames, a.latent_frames - start);
      keys[n] = unit_key(&x[size_t(start) * frame_values], size_t(length) * frame_values,
                         {length, a.channels, a.latent_height, a.latent_width});
    });
    for (int n = 0; n < windows; ++n) {
      const int start = n * a.unit_frames;
      if (video_units.emplace(keys[n], Unit{}).second)
        fresh[std::min(a.unit_frames, a.latent_frames - start)].emplace_back(start, keys[n]);
    }
    LatentPackArchive entry;
    // New windows of one length are coded together, in runs small enough to
    // bound memory however long the clip is.
    std::vector<std::pair<int, std::vector<std::pair<int, std::string>>>> runs;
    for (const auto& [length, all] : fresh) {
      const size_t limit =
          std::max<size_t>(1, options.segment_values / (size_t(length) * frame_values));
      for (size_t at = 0; at < all.size(); at += limit)
        runs.emplace_back(length,
                          std::vector<std::pair<int, std::string>>(
                              all.begin() + at, all.begin() + std::min(all.size(), at + limit)));
    }
    for (const auto& [length, units] : runs) {
      VideoSegment s;
      s.shape = {int(units.size()), length, a.channels, a.latent_height, a.latent_width};
      require(s.shape.values() <= kMaxSegmentValues, "archive is too large");
      std::vector<float> values(s.shape.values());
      for (size_t j = 0; j < units.size(); ++j)
        std::copy_n(&x[size_t(units[j].first) * frame_values], s.shape.unit_values(),
                    &values[j * s.shape.unit_values()]);
      s.offset = payload.size();
      s.exact =
          d.lossless || !encode_transform_segment(values.data(), s.shape, d.step, weights, payload);
      if (s.exact)
        encode_exact_planes(values.data(), size_t(s.shape.units) * length * a.channels,
                            a.latent_height, a.latent_width, length * a.channels, payload);
      s.bytes = payload.size() - s.offset;
      s.digest = hex_digest(payload.data() + s.offset, size_t(s.bytes));
      // Decode what was just written: it proves the stream and measures the error.
      ByteReader in(payload.data() + s.offset, size_t(s.bytes));
      const std::vector<float> decoded = decode_video(in, s, weights);
      require(in.remaining() == 0, "internal error: segment did not decode fully");
      if (s.exact)
        require(std::memcmp(decoded.data(), values.data(), values.size() * 4) == 0,
                "internal error: exact segment is not bit-identical");
      for (size_t j = 0; j < units.size(); ++j) {
        Unit& unit = video_units[units[j].second];
        unit.ref = {int(d.video_segments.size()), int(j)};
        for (size_t i = j * s.shape.unit_values(); i < (j + 1) * s.shape.unit_values(); ++i) {
          const double e = double(decoded[i]) - double(values[i]);
          unit.squared_error += e * e;
          unit.max_error = std::max(unit.max_error, std::fabs(e));
        }
      }
      entry.new_latent_frames += int(units.size()) * length;
      d.video_segments.push_back(s);
    }
    double squared = 0;
    for (const std::string& key : keys) {
      const Unit& unit = video_units[key];
      a.video.push_back(unit.ref);
      squared += unit.squared_error;
      entry.video_max_error = std::max(entry.video_max_error, unit.max_error);
    }
    entry.video_rmse = std::sqrt(squared / double(x.size()));

    // Audio: blocks of latents, both channels together, grouped by length like video.
    if (a.audio_channels && a.audio_latents) {
      auto block = [&](int start, int length) {
        std::vector<float> values(size_t(a.audio_channels) * length * a.audio_features);
        for (int ch = 0; ch < a.audio_channels; ++ch)
          std::copy_n(&clip->audio_rows[(size_t(ch) * a.audio_latents + start) * a.audio_features],
                      size_t(length) * a.audio_features,
                      &values[size_t(ch) * length * a.audio_features]);
        return values;
      };
      std::map<int, std::vector<std::pair<int, std::string>>>
          fresh_blocks; // length -> (start, key)
      std::vector<std::string> block_keys;
      for (int start = 0; start < a.audio_latents; start += kAudioBlock) {
        const int length = std::min(kAudioBlock, a.audio_latents - start);
        const std::vector<float> values = block(start, length);
        block_keys.push_back(
            unit_key(values.data(), values.size(), {length, a.audio_channels, a.audio_features}));
        if (audio_units.emplace(block_keys.back(), Ref{}).second)
          fresh_blocks[length].emplace_back(start, block_keys.back());
      }
      for (const auto& [length, blocks] : fresh_blocks) {
        AudioSegment s;
        s.blocks = int(blocks.size());
        s.latents = length;
        s.channels = a.audio_channels;
        s.features = a.audio_features;
        std::vector<float> values;
        for (size_t j = 0; j < blocks.size(); ++j) {
          const std::vector<float> one = block(blocks[j].first, length);
          values.insert(values.end(), one.begin(), one.end());
          audio_units[blocks[j].second] = {int(d.audio_segments.size()), int(j)};
        }
        s.offset = payload.size();
        s.exact = d.lossless;
        encode_audio(values, s, d.audio_step, payload, s.exact);
        s.bytes = payload.size() - s.offset;
        s.digest = hex_digest(payload.data() + s.offset, size_t(s.bytes));
        ByteReader in(payload.data() + s.offset, size_t(s.bytes));
        const std::vector<float> decoded = decode_audio(in, s);
        require(in.remaining() == 0, "internal error: audio segment did not decode fully");
        if (s.exact)
          require(std::memcmp(decoded.data(), values.data(), values.size() * 4) == 0,
                  "internal error: exact audio is not bit-identical");
        d.audio_segments.push_back(s);
      }
      for (const std::string& key : block_keys)
        a.audio.push_back(audio_units[key]);
    }
    entry.name = a.name;
    report.push_back(entry);
    d.archives.push_back(std::move(a));
  }

  const std::string header = directory_json(d);
  std::vector<uint8_t> prefix(kMagic, kMagic + 4);
  ByteWriter w(prefix);
  w.u32(kVersion);
  w.u64(header.size());
  const auto header_digest = sha256_bytes(header.data(), header.size());
  w.bytes(header_digest.data(), header_digest.size());
  w.bytes(header.data(), header.size());
  // The directory must read back before the pack replaces anything.
  parse_directory(header, prefix.size(), prefix.size() + payload.size());
  write_file(fs::u8path(output),
             {{prefix.data(), prefix.size()}, {payload.data(), payload.size()}});

  LatentPackInfo info = info_of(d, prefix.size() + payload.size());
  for (size_t i = 0; i < report.size(); ++i) {
    info.archives[i].new_latent_frames = report[i].new_latent_frames;
    info.archives[i].video_rmse = report[i].video_rmse;
    info.archives[i].video_max_error = report[i].video_max_error;
  }
  return info;
}

LatentPackInfo inspect_latent_pack(const std::string& path) {
  PackFile file(path);
  return info_of(file.directory, file.directory.payload_start + file.directory.payload_bytes);
}

std::vector<std::string> unpack_latents(const std::string& path, const std::string& directory,
                                        const std::vector<std::string>& only, bool overwrite) {
  PackFile file(path);
  const Directory& d = file.directory;
  std::vector<const Archive*> selected;
  for (const std::string& name : only)
    if (std::none_of(d.archives.begin(), d.archives.end(), [&](const Archive& a) {
          return a.name == name;
        }))
      fail("pack has no archive named " + name);
  for (const Archive& a : d.archives)
    if (only.empty() || std::find(only.begin(), only.end(), a.name) != only.end())
      selected.push_back(&a);
  const fs::path root = fs::u8path(directory.empty() ? std::string(".") : directory);
  if (!overwrite)
    for (const Archive* a : selected)
      if (fs::exists(root / fs::u8path(a->name)))
        fail("output already exists: " + (root / fs::u8path(a->name)).u8string());
  fs::create_directories(root);

  // Decoded segments are kept only until the last archive that uses them.
  std::map<int, size_t> video_last, audio_last;
  for (size_t i = 0; i < selected.size(); ++i) {
    for (const Ref& r : selected[i]->video)
      video_last[r.first] = i;
    for (const Ref& r : selected[i]->audio)
      audio_last[r.first] = i;
  }
  const Weights weights = file.weights();
  std::map<int, std::vector<float>> video, audio;
  std::vector<std::string> written;
  for (size_t i = 0; i < selected.size(); ++i) {
    const Archive& a = *selected[i];
    const size_t frame_values = size_t(a.channels) * a.latent_height * a.latent_width;
    for (const Ref& r : a.video)
      if (!video.count(r.first)) {
        const VideoSegment& s = d.video_segments[r.first];
        const auto data = file.read(s.offset, s.bytes, s.digest);
        ByteReader in(data.data(), data.size());
        video[r.first] = decode_video(in, s, weights);
      }
    // Each latent frame goes from its decoded window straight to its rows.
    std::vector<float> video_rows(size_t(a.latent_frames) * frame_values);
    parallel_for(a.latent_frames, [&](int t) {
      const Ref& r = a.video[size_t(t / a.unit_frames)];
      const float* window =
          &video.at(r.first)[size_t(r.second) * d.video_segments[r.first].shape.unit_values()];
      patch_frame(window + size_t(t % a.unit_frames) * frame_values, a,
                  &video_rows[size_t(t) * frame_values]);
    });
    std::vector<float> rows(size_t(a.audio_channels) * a.audio_latents * a.audio_features);
    for (size_t b = 0; b < a.audio.size(); ++b) {
      const auto [segment, index] = a.audio[b];
      const AudioSegment& s = d.audio_segments[segment];
      if (!audio.count(segment)) {
        const auto data = file.read(s.offset, s.bytes, s.digest);
        ByteReader in(data.data(), data.size());
        audio[segment] = decode_audio(in, s);
      }
      const float* block = &audio[segment][size_t(index) * s.block_values()];
      for (int ch = 0; ch < a.audio_channels; ++ch)
        std::copy_n(block + size_t(ch) * s.latents * a.audio_features,
                    size_t(s.latents) * a.audio_features,
                    &rows[(size_t(ch) * a.audio_latents + b * kAudioBlock) * a.audio_features]);
    }
    std::vector<uint8_t> head, video_scratch, audio_scratch;
    ByteWriter w(head);
    w.u64(a.header.size());
    w.bytes(a.header.data(), a.header.size());
    const fs::path target = root / fs::u8path(a.name);
    write_file(target, {{head.data(), head.size()},
                        float_part(video_rows, video_scratch),
                        float_part(rows, audio_scratch)});
    written.push_back(target.u8string());
    for (auto it = video.begin(); it != video.end();)
      it = video_last[it->first] == i ? video.erase(it) : std::next(it);
    for (auto it = audio.begin(); it != audio.end();)
      it = audio_last[it->first] == i ? audio.erase(it) : std::next(it);
  }
  return written;
}

} // namespace slopfab
