#pragma once
#include "slopfab/audio/mastering.h"
#include "slopfab/json.h"
#include <charconv>
#include <cmath>
#include <iomanip>
#include <set>
#include <sstream>

namespace slopfab::audio::controls {
using namespace slopfab::json;
inline Value str(const std::string& value) { return Value(value); }
inline Value num(double value) { return Value(value); }
using Controls = std::map<std::string, std::vector<std::string>>;
inline const std::set<std::string> keys = {"gain",  "hpf",    "eq",      "comp", "sat",
                                    "width", "reverb", "limiter", "lufs"};

inline double number(const std::string& s, const std::string& key) {
  double v;
  auto end = s.data() + s.size(), first = s.data();
  if (s.size() > 1 && s[0] == '+' && s[1] != '-')
    ++first;
  auto result = std::from_chars(first, end, v);
  if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(v))
    throw std::invalid_argument("invalid " + key + " value: " + s);
  return v;
}

inline std::vector<std::string> fields(const std::string& s) {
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

inline EqBand band(const std::string& value) {
  auto parts = fields(value);
  if (parts.size() == 3 && (parts[0] == "low" || parts[0] == "high"))
    return {number(parts[1], "eq"), number(parts[2], "eq"), 1,
            parts[0] == "low" ? EqShape::LowShelf : EqShape::HighShelf};
  if (parts.size() != 2 && parts.size() != 3)
    throw std::invalid_argument("use --eq HZ:DB[:Q], low:HZ:DB, high:HZ:DB or off");
  return {number(parts[0], "eq"), number(parts[1], "eq"),
          parts.size() == 3 ? number(parts[2], "eq") : 1};
}

inline void apply_controls(MasteringSettings& s, const Controls& controls) {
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
inline std::string parse_template(const Value& document, Controls& controls) {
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

inline Value resolved(const MasteringSettings& s) {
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

inline Value levels_json(const SongLevels& m) {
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

} // namespace slopfab::audio::controls
