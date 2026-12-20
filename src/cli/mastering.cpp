#include "mastering.h"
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
using Controls = std::map<std::string, std::vector<std::string>>;
const std::set<std::string> keys = {"gain",  "hpf",    "eq",      "comp", "sat",
                                    "width", "reverb", "limiter", "lufs"};

double number(const std::string& s, const std::string& key) {
  double v;
  auto end = s.data() + s.size(), first = s.data();
  if (s.size() > 1 && s[0] == '+' && s[1] != '-')
    ++first;
  auto result = std::from_chars(first, end, v);
  if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(v))
    throw std::invalid_argument("invalid " + key + " value: " + s);
  return v;
}

std::vector<std::string> fields(const std::string& s) {
  std::vector<std::string> result;
  size_t start = 0;
  for (;;) {
    auto end = s.find(':', start);
    result.push_back(s.substr(start, end - start));
    if (end == std::string::npos)
      return result;
    start = end + 1;
  }
}

EqBand band(const std::string& value) {
  auto parts = fields(value);
  if (parts.size() == 3 && (parts[0] == "low" || parts[0] == "high"))
    return {number(parts[1], "eq"), number(parts[2], "eq"), 1,
            parts[0] == "low" ? EqShape::LowShelf : EqShape::HighShelf};
  if (parts.size() != 2 && parts.size() != 3)
    throw std::invalid_argument("use --eq HZ:DB[:Q], low:HZ:DB, high:HZ:DB or off");
  return {number(parts[0], "eq"), number(parts[1], "eq"),
          parts.size() == 3 ? number(parts[2], "eq") : 1};
}

void apply_controls(MasteringSettings& s, const Controls& controls) {
  for (const auto& [key, values] : controls) {
    const auto& v = values.front();
    bool off = v == "off";
    if (key == "eq") {
      s.eq.clear();
      if (off && values.size() == 1)
        continue;
      for (auto& text : values)
        s.eq.push_back(band(text));
    } else if (key == "comp") {
      s.comp.reset();
      if (off)
        continue;
      auto p = fields(v);
      if (p.size() != 2 && p.size() != 4)
        throw std::invalid_argument("use --comp DB:RATIO[:ATTACK_MS:RELEASE_MS] or off");
      Compressor c{number(p[0], key), number(p[1], key)};
      if (p.size() == 4) {
        c.attack_ms = number(p[2], key);
        c.release_ms = number(p[3], key);
      }
      s.comp = c;
    } else if (key == "limiter" || key == "lufs") {
      auto& dest = key == "limiter" ? s.limiter_dbtp : s.target_lufs;
      if (off)
        dest.reset();
      else
        dest = number(v, key);
    } else if (key == "width")
      s.width_percent = off ? 100 : number(v, key);
    else if (key == "gain")
      s.gain_db = off ? 0 : number(v, key);
    else if (key == "reverb")
      s.reverb_percent = off ? 0 : number(v, key);
    else if (key == "sat")
      s.saturation_db = off ? 0 : number(v, key);
    else if (key == "hpf")
      s.hpf_hz = off ? 0 : number(v, key);
    else
      throw std::invalid_argument("unknown mastering control: " + key);
  }
}

// JSON uses the same units and spellings as CLI overrides. Each layer replaces
// a whole control, including the EQ list, so option ordering has no effect.
std::string read_template(const fs::path& file, Controls& controls) {
  auto document = read_json(file);
  if (!document.is_object())
    throw std::invalid_argument("mastering template must be a JSON object");
  std::string base = "universal";
  for (const auto& [key, v] : document.as_object()) {
    if (key == "base" && v.is_string()) {
      base = v.as_string();
      continue;
    }
    if (!keys.count(key))
      throw std::invalid_argument("unknown mastering template key: " + key);
    if (key == "eq" && v.is_array()) {
      if (v.as_array().empty())
        controls[key] = {"off"};
      for (auto& item : v.as_array()) {
        if (!item.is_string())
          throw std::invalid_argument("EQ bands must be strings");
        controls[key].push_back(item.as_string());
      }
    } else if (v.is_string())
      controls[key] = {v.as_string()};
    else if (v.is_number())
      controls[key] = {json::stringify(v)};
    else
      throw std::invalid_argument("invalid template control: " + key);
  }
  return base;
}

Value resolved(const MasteringSettings& s) {
  Array eq;
  for (auto& b : s.eq) {
    std::ostringstream band;
    band << std::setprecision(17);
    if (b.shape != EqShape::Bell)
      band << (b.shape == EqShape::LowShelf ? "low:" : "high:");
    band << b.hz << ":" << b.db;
    if (b.shape == EqShape::Bell)
      band << ":" << b.q;
    eq.push_back(str(band.str()));
  }
  std::ostringstream comp;
  if (s.comp)
    comp << std::setprecision(17) << s.comp->threshold_db << ":" << s.comp->ratio << ":"
         << s.comp->attack_ms << ":" << s.comp->release_ms;
  else
    comp << "off";
  return Value(Object{{"base", str("none")},
                      {"gain", num(s.gain_db)},
                      {"hpf", num(s.hpf_hz)},
                      {"eq", Value(eq)},
                      {"comp", str(comp.str())},
                      {"sat", num(s.saturation_db)},
                      {"width", num(s.width_percent)},
                      {"reverb", num(s.reverb_percent)},
                      {"limiter", s.limiter_dbtp ? num(*s.limiter_dbtp) : str("off")},
                      {"lufs", s.target_lufs ? num(*s.target_lufs) : str("off")}});
}

Value levels_json(const SongLevels& m) {
  auto db = [](double v) {
    return std::isfinite(v) ? num(v) : Value{};
  };
  return Value(Object{{"integrated_lufs", m.lufs ? num(*m.lufs) : Value{}},
                      {"true_peak_dbtp", db(m.true_peak_dbtp)},
                      {"sample_peak_dbfs", db(m.peak_dbfs)},
                      {"rms_dbfs", db(m.rms_dbfs)},
                      {"bass_fraction", num(m.bass_fraction)},
                      {"treble_fraction", num(m.treble_fraction)},
                      {"side_fraction", num(m.side_fraction)}});
}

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
  auto base = from_file ? read_template(file, custom) : style;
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
