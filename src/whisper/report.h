#pragma once
#include "slopfab/transcribe.h"
#include "slopfab/json.h"

namespace slopfab::whisper {
inline json::Value result_json(const Result& r) {
  using namespace slopfab::json;
  auto num = [](double v) { return Value(v); };
  auto str = [](const std::string& v) { return Value(v); };
  Array segments;
  for (const auto& s : r.segments) {
    Array words;
    for (const auto& w : s.words)
      words.emplace_back(
          Object{{"start", num(w.start)}, {"end", num(w.end)}, {"text", str(w.text)}});
    Object o{{"start", num(s.start)},
             {"end", num(s.end)},
             {"text", str(s.text)},
             {"average_logprob", num(s.average_logprob)},
             {"no_speech_probability", num(s.no_speech_probability)}};
    if (!s.words.empty())
      o["words"] = Value(words);
    segments.emplace_back(o);
  }
  return Value(Object{{"model", str(r.model)},
                      {"backend", str(r.backend)},
                      {"language", str(r.language)},
                      {"duration", num(r.duration)},
                      {"text", str(r.text)},
                      {"segments", Value(segments)}});
}

} // namespace slopfab::whisper
