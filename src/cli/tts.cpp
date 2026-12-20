#include "commands.h"
#if SLOPFAB_WITH_CUDA && SLOPFAB_WITH_VULKAN
#include "slopfab/cuda/device.h"
#endif
#include "native_media.h"
#include "settings.h"
#include "../drama3/drama3.h"
#include "../whisper/internal.h"
#include "publish_wav.h"
#include "slopfab/safetensors.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <set>

namespace slopfab::cli {
namespace {
namespace fs = std::filesystem;

template <class T> T number(const std::string& value, const std::string& name, T lo, T hi) {
  T n{};
  auto end = value.data() + value.size();
  auto result = std::from_chars(value.data(), end, n);
  if (result.ec != std::errc{} || result.ptr != end || !(n >= lo && n <= hi))
    throw CliError("INVALID_REQUEST", "invalid value for " + name + ": " + value);
  return n;
}

}

int tts_command(const std::vector<std::string>& args) {
  drama3::Options o;
  std::string backend = "auto";
  o.seed = random_seed();
  std::string text, file, output = "speech.wav";
  std::vector<std::string> paths, transcripts;
  std::set<std::string> seen;
  bool dry = false;
  for (size_t i = 0; i < args.size(); ++i) {
    auto a = args[i];
    if (a.rfind("--", 0) != 0) {
      if (!seen.insert("--text").second)
        throw CliError("INVALID_REQUEST", "provide a single quoted text argument");
      text = a;
      continue;
    }
    if (!seen.insert(a).second && a != "--reference" && a != "--reference-text")
      throw CliError("INVALID_REQUEST", "duplicate option: " + a);
    if (a == "--overwrite") {
      agent().overwrite = true;
      continue;
    }
    if (a == "--dry-run") {
      dry = true;
      continue;
    }
    if (++i == args.size() || args[i].empty())
      throw CliError("INVALID_REQUEST", "missing value for " + a);
    const auto& v = args[i];
    if (a == "--text")
      text = v;
    else if (a == "--text-file")
      file = v;
    else if (a == "--out")
      output = v;
    else if (a == "--transformer")
      o.model = v;
    else if (a == "--codec")
      o.codec = v;
    else if (a == "--tokenizer")
      o.tokenizer = v;
    else if (a == "--reference")
      paths.push_back(v);
    else if (a == "--reference-text")
      transcripts.push_back(v);
    else if (a == "--temperature")
      o.temperature = number(v, a, 0.f, 10.f);
    else if (a == "--top-p")
      o.top_p = number(v, a, 0.000001f, 1.f);
    else if (a == "--top-k")
      o.top_k = number(v, a, 1, 4096);
    else if (a == "--max-frames")
      o.max_frames = number(v, a, 1, 8192);
    else if (a == "--seed")
      o.seed = v == "-1" ? random_seed() : number<uint64_t>(v, a, 0, UINT64_MAX);
    else if (a == "--model") {
      if (v != "drama3" && v != "drama-3")
        throw CliError("INVALID_REQUEST", "tts supports --model drama3");
    } else if (a == "--backend") {
      if (v != "cuda" && v != "vulkan" && v != "auto")
        throw CliError("INVALID_REQUEST",
                       "Drama 3 supports CUDA or Vulkan (--backend auto|cuda|vulkan)");
      backend = v;
    } else if (a == "--vram-mib") {
      o.vram_mib = number(v, a, 1, 1048576);
    } else
      throw CliError("INVALID_REQUEST", "unknown tts option: " + a);
  }
  if (seen.count("--text") == seen.count("--text-file"))
    throw CliError("INVALID_REQUEST", "use slopfab tts --text TEXT or --text-file FILE");
  if (paths.size() != transcripts.size() || paths.size() > 16)
    throw CliError("INVALID_REQUEST",
                   "pair each --reference WAV with --reference-text TEXT (up to 16)");
  auto dest = fs::absolute(fs::u8path(output));
  if (dest.extension() != ".wav")
    throw CliError("INVALID_REQUEST", "tts output requires --out FILE.wav");
  auto protect = [&](const std::string& path) {
    if (fs::exists(dest) && fs::exists(fs::u8path(path)) && fs::equivalent(dest, fs::u8path(path)))
      throw CliError("INVALID_REQUEST", "tts output must differ from its inputs");
  };
  if (!file.empty()) {
    protect(file);
    std::ifstream in(fs::u8path(file), std::ios::binary);
    if (!in)
      throw CliError("INPUT_NOT_FOUND", "cannot read " + file, 3);
    text.assign(std::istreambuf_iterator<char>(in), {});
    if (text.compare(0, 3, "\xef\xbb\xbf") == 0)
      text.erase(0, 3);
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
  }
  if (text.size() > 1024 * 1024)
    throw CliError("INVALID_REQUEST", "Drama 3 script exceeds 1 MiB");
  drama3::tagged(text);
  std::vector<drama3::Reference> refs;
  for (size_t i = 0; i < paths.size(); ++i) {
    protect(paths[i]);
    drama3::tagged(transcripts[i], int(i));
    auto wav = read_wav(paths[i]);
    if (wav.interleaved.size() > size_t(30) * wav.sample_rate * wav.channels)
      throw CliError("INVALID_REQUEST", "each reference must be at most 30 seconds");
    auto pcm = whisper::resample_mono(wav.interleaved, wav.sample_rate, wav.channels, drama3::rate);
    if (std::none_of(pcm.begin(), pcm.end(), [](float v) {
          return std::abs(v) > 1e-6f;
        }))
      throw CliError("INVALID_REQUEST", "silent voice reference");
    refs.push_back({transcripts[i], std::move(pcm)});
  }
  auto roots = configured_weight_paths();
  roots.emplace_back("weights");
  auto locate = [&](std::string& path, const char* filename) {
    if (path.empty())
      for (auto& dir : roots)
        if (fs::is_regular_file(dir / filename)) {
          path = (dir / filename).u8string();
          break;
        }
    if (!fs::is_regular_file(fs::u8path(path)))
      throw CliError("INPUT_NOT_FOUND", "missing Drama 3 file: " + (path.empty() ? filename : path),
                     3);
    protect(path);
  };
  locate(o.model, "drama3_fp8experts_bf16.safetensors");
  roots.insert(roots.begin(), fs::u8path(o.model).parent_path());
  locate(o.codec, "drama3_codec.safetensors");
  locate(o.tokenizer, "drama3_tokenizer.json");
  {
    SafeTensors model, codec;
    model.open(o.model);
    codec.open(o.codec);
    auto valid = [](const SafeTensors& f, const char* name, DType dtype,
                    std::vector<int64_t> shape) {
      auto t = f.find(name);
      return t && t->dtype == dtype && t->shape == shape;
    };
    if (!valid(model, "audio_head.weight", DType::kBF16, {4097, 2048}) ||
        !valid(model, "model.embed_tokens.weight", DType::kBF16, {252288, 2048}) ||
        !valid(model, "model.layers.39.mlp.experts.down_weight", DType::kF8E4M3,
               {256, 2048, 512}) ||
        !valid(model, "tower.heads.8.weight", DType::kBF16, {4096, 2048}) ||
        !valid(codec, "decoder.model.0.conv.weight", DType::kF32, {1536, 1024, 7}))
      throw CliError("INVALID_REQUEST",
                     "expected Drama 3 FP8 experts, BF16 dense weights and codec");
  }
  if (backend == "auto") {
#if SLOPFAB_WITH_CUDA && SLOPFAB_WITH_VULKAN
    backend = o.vram_mib || (!dry && cuda::device_count() == 0) ? "vulkan" : "cuda";
#elif SLOPFAB_WITH_CUDA
    backend = "cuda";
#else
    backend = "vulkan";
#endif
  }
  o.vulkan = backend == "vulkan";
  if (o.vram_mib && !o.vulkan)
    throw CliError("INVALID_REQUEST", "--vram-mib requires the Vulkan TTS backend");
#if !SLOPFAB_WITH_VULKAN
  if (o.vulkan)
    throw CliError("INVALID_REQUEST",
                   "Drama 3 requires a Vulkan-enabled build for --backend vulkan");
#endif
#if !SLOPFAB_WITH_CUDA
  if (!o.vulkan)
    throw CliError("INVALID_REQUEST", "Drama 3 requires a CUDA-enabled build for --backend cuda");
#endif
  start_request();
  o.progress = [](const char* stage, int step, int total) {
    if (cancelled())
      throw_cancelled();
    if (!agent().enabled && (step == 0 || step % 128 == 0))
      std::fprintf(stderr, "Drama 3 %s %d/%d\n", stage, step, total);
    if (agent().enabled && step % 8 == 0)
      emit({{"type", str("progress")},
            {"stage", str(stage)},
            {"step", num(step)},
            {"total", num(total)}});
  };
  Object data{{"model", str("drama3")},
              {"backend", str(backend)},
              {"sample_rate", num(drama3::rate)},
              {"seed", str(std::to_string(o.seed))},
              {"max_frames", num(o.max_frames)}};
  if (o.vram_mib)
    data["vram_mib"] = num(o.vram_mib);
  if (dry) {
    auto rows = drama3::prompt(o, text, refs, true);
    data["prompt_rows"] = num(double(rows.size()));
    if (agent().enabled)
      emit({{"type", str("result")}, {"ok", Value(true)}, {"data", Value(data)}}, true);
    else
      std::printf("Drama 3 %s, %zu prompt rows, up to %d frames, mono 44100 Hz WAV\n",
                  backend.c_str(), rows.size(), o.max_frames);
    return 0;
  }
  Delivery delivery(output);
  delivery.reserve(dest.u8string());
  auto rows = drama3::prompt(o, text, refs, false);
  drama3::Speech speech;
  std::vector<float> pcm;
#if SLOPFAB_WITH_VULKAN
  if (o.vulkan) {
    speech = drama3::generate_vulkan(o, rows);
    pcm = drama3::decode_vulkan(o, speech.frames);
  }
#endif
#if SLOPFAB_WITH_CUDA
  if (!o.vulkan) {
    speech = drama3::generate(o, rows);
    pcm = drama3::decode(o, speech.frames);
  }
#endif
  publish_wav(dest, pcm, 1, drama3::rate, audio::SampleFormat::kPcm16);
  data["dense_device_bytes"] = num(double(speech.dense_device_bytes));
  data["expert_device_bytes"] = num(double(speech.expert_device_bytes));
  data["expert_cache_hits"] = num(double(speech.expert_hits));
  data["expert_reads"] = num(double(speech.expert_reads));
  data["frames"] = num(double(speech.frames.size()));
  data["duration_seconds"] = num(double(pcm.size()) / drama3::rate);
  data["truncated"] = Value(speech.truncated);
  if (agent().enabled)
    emit({{"type", str("result")},
          {"ok", Value(true)},
          {"data", Value(data)},
          {"output", str(dest.u8string())}},
         true);
  else
    std::printf("Wrote %s (%.2f s, seed %llu)%s\n", output.c_str(),
                double(pcm.size()) / drama3::rate, (unsigned long long)o.seed,
                speech.truncated ? " - reached --max-frames" : "");
  return 0;
}
} // namespace slopfab::cli
