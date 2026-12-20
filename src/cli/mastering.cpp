#include "mastering.h"
#include "../audio/song_controls.h"
#include "agent.h"
#include "native_media.h"
#include "publish_wav.h"
#include "slopfab/audio/mastering.h"
#include "slopfab/audio/restore.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <set>
#include <sstream>

namespace slopfab::cli {
namespace {
namespace fs = std::filesystem;
using namespace slopfab::audio;
using audio::controls::Controls;
using audio::controls::keys;
using audio::controls::number;
using audio::controls::apply_controls;
using audio::controls::parse_template;
using audio::controls::resolved;
using audio::controls::levels_json;

void print_levels(const char* label, const SongLevels& m) {
  std::printf("%-8s", label);
  if (m.lufs)
    std::printf("%.2f LUFS", *m.lufs);
  else
    std::printf("LUFS unavailable");
  std::printf("   %.2f dBTP   %.2f dBFS sample peak   %.2f dBFS RMS\n", m.true_peak_dbtp,
              m.peak_dbfs, m.rms_dbfs);
}

int list_templates() {
  Array items;
  for (auto& t : mastering_templates()) {
    auto defaults = mastering_settings(t.name, SongLevels{}, 48000);
    if (agent().enabled)
      items.emplace_back(Object{{"name", str(t.name)},
                                {"description", str(t.description)},
                                {"lufs", num(*defaults.target_lufs)}});
    else
      std::printf("%-12s %.0f LUFS   %s\n", t.name, *defaults.target_lufs, t.description);
  }
  if (agent().enabled)
    emit({{"type", str("result")}, {"ok", Value(true)}, {"templates", Value(items)}}, true);
  return 0;
}
} // namespace

int song_command(const std::string& command, const std::vector<std::string>& args) {
  const bool analyze = command == "analyze-song", master = command == "master-song";
  if (master && args.size() == 1 && args[0] == "--list-templates")
    return list_templates();
  std::string input, output, style = master ? "universal" : "none",
                             format = master ? "pcm24" : "float32";
  Controls overrides, custom;
  std::set<std::string> seen;
  bool dry = false;
  double restore = 0;
  for (size_t i = 0; i < args.size(); i++) {
    auto a = args[i];
    if (a.rfind("--", 0) != 0) {
      if (!input.empty())
        throw std::invalid_argument("expected one song WAV");
      input = a;
      continue;
    }
    if (analyze)
      throw std::invalid_argument("audio analyze takes just the song WAV");
    if (a == "--target-lufs")
      a = "--lufs";
    if (!seen.insert(a).second && a != "--eq")
      throw std::invalid_argument("duplicate option: " + a);
    if (a == "--overwrite") {
      agent().overwrite = true;
      continue;
    }
    if (a == "--dry-run") {
      dry = true;
      continue;
    }
    auto key = a.substr(2);
    if (!keys.count(key) && a != "--template" && a != "--out" && a != "--format" &&
        a != "--audio-restore")
      throw std::invalid_argument("unknown song option: " + a);
    if (++i == args.size() || args[i].empty() || args[i].rfind("--", 0) == 0)
      throw std::invalid_argument("missing value for " + a);
    if (a == "--audio-restore") {
      restore = number(args[i], key);
      if (restore < 0 || restore > 1)
        throw std::invalid_argument("--audio-restore expects a mix in [0,1]");
    } else if (a == "--template")
      style = args[i];
    else if (a == "--out")
      output = args[i];
    else if (a == "--format")
      format = args[i];
    else
      overrides[key].push_back(args[i]);
  }
  if (input.empty())
    throw std::invalid_argument("provide a song WAV");
  auto src = fs::absolute(fs::u8path(input));
  if (!fs::is_regular_file(src))
    throw CliError("INPUT_NOT_FOUND", "song WAV not found: " + input, 3);
  auto dest = output.empty() ? src.parent_path() / src.stem() : fs::absolute(fs::u8path(output));
  if (output.empty())
    dest += master ? ".mastered.wav" : ".edited.wav";
  auto file = fs::u8path(style);
  bool from_file = file.extension() == ".json";
  if (!analyze &&
      (dest.extension() != ".wav" ||
       (fs::exists(dest) && (fs::equivalent(src, dest) ||
                             (from_file && fs::exists(file) && fs::equivalent(file, dest))))))
    throw std::invalid_argument("choose a separate .wav output file");
  auto base = from_file ? parse_template(read_json(file), custom) : style;
  SampleFormat encoding;
  if (format == "pcm24")
    encoding = SampleFormat::kPcm24;
  else if (format == "pcm16")
    encoding = SampleFormat::kPcm16;
  else if (format == "float32")
    encoding = SampleFormat::kFloat32;
  else
    throw std::invalid_argument("format must be pcm24, pcm16 or float32");
  start_request();
  Delivery delivery(dest.u8string());
  if (!dry && !analyze)
    delivery.reserve(dest.u8string());
  auto progress = [](const char* stage) {
    if (cancelled())
      throw_cancelled();
    if (agent().enabled)
      emit({{"type", str("progress")}, {"stage", str(stage)}});
  };
  progress("analyze");
  auto wav = read_wav(src.u8string(), false);
  auto& pcm = wav.interleaved;
  auto before = analyze_song(pcm, wav.channels, wav.sample_rate);
  Object data{{"input", levels_json(before)},
              {"sample_rate", num(wav.sample_rate)},
              {"channels", num(wav.channels)},
              {"duration_seconds", num(double(pcm.size()) / wav.sample_rate / wav.channels)}};
  if (!agent().enabled)
    print_levels("Input", before);
  if (!analyze) {
    if (restore > 0) {
      progress("restore");
      restore_audio(pcm, wav.channels, wav.sample_rate, float(restore));
      data["audio_restore"] = num(restore);
    }
    auto settings = mastering_settings(base, before, wav.sample_rate);
    apply_controls(settings, custom);
    apply_controls(settings, overrides);
    auto result = process_song(pcm, wav.channels, wav.sample_rate, settings, progress);
    if (cancelled())
      throw_cancelled();
    auto chain = resolved(settings);
    data["template"] = str(style);
    data["settings"] = chain;
    data["output"] = levels_json(result.output);
    data["format"] = str(format);
    data["dry_run"] = Value(dry);
    data["loudness_gain_db"] = num(result.loudness_gain_db);
    data["limiter_reduction_db"] = num(result.limiter_reduction_db);
    data["target_met"] = settings.target_lufs ? Value(result.target_met) : Value{};
    bool clips = encoding != SampleFormat::kFloat32 && result.output.peak_dbfs > 0;
    data["would_clip"] = Value(clips);
    if (!agent().enabled) {
      print_levels("Output", result.output);
      std::printf("%s   gain %+.2f dB   maximum limiting %.2f dB\n", style.c_str(),
                  result.loudness_gain_db, result.limiter_reduction_db);
      if (dry)
        std::printf("%s\n", json::stringify(chain).c_str());
      if (settings.target_lufs && !result.target_met)
        std::fprintf(
            stderr,
            "Warning: target %.2f LUFS was not reached. Check the peak ceiling and input level.\n",
            *settings.target_lufs);
      if (dry && clips)
        std::fprintf(stderr, "Warning: integer output would clip.\n");
    }
    if (!dry) {
      if (clips)
        throw std::invalid_argument(
            "integer WAV would clip, enable --limiter, lower --gain or use --format float32");
      publish_wav(dest, pcm, wav.channels, wav.sample_rate, encoding);
      if (!agent().enabled)
        std::printf("Wrote %s\n", dest.u8string().c_str());
    }
  }
  if (agent().enabled) {
    Object result{{"type", str("result")}, {"ok", Value(true)}, {"data", Value(data)}};
    if (!analyze && !dry)
      result["output"] = str(dest.u8string());
    emit(std::move(result), true);
  }
  return 0;
}
} // namespace slopfab::cli
