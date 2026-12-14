#include "ace.cuh"
#include "slopfab/text/tokenizer.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>

namespace slopfab::music::ace {
namespace {
using Tokens = std::vector<int32_t>;
const std::string instruction = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";

void append(Tokens& ids, const Tokens& more) {
  ids.insert(ids.end(), more.begin(), more.end());
}

std::string trim(const std::string& value) {
  auto start = value.find_first_not_of(" \n\r\t");
  if (start == std::string::npos) return {};
  return value.substr(start, value.find_last_not_of(" \n\r\t") + 1 - start);
}

std::string normalize_lyrics(const std::string& value) {
  std::istringstream input(value);
  std::string line, result;
  bool words = false;
  while (std::getline(input, line)) {
    if (!result.empty()) result += '\n';
    result += trim(line);
    bool tag = false;
    for (char c : trim(line)) {
      if (c == '[') tag = true;
      else if (c == ']') tag = false;
      else if (!tag && c != ' ' && c != '\t') words = true;
    }
  }
  return words ? result : "[Instrumental]";
}

text::Tokenizer tokenizer(Runtime& rt, bool language_model) {
  const auto& t = rt.checkpoint.at(language_model ? "text_encoders.ace_lm_tokenizer_json"
                                                  : "text_encoders.ace_dit_tokenizer_json");
  text::Tokenizer tok;
  tok.load_json(std::string_view(static_cast<const char*>(t.data), t.nbytes));
  if (tok.token_to_id("<|endoftext|>") != eos || tok.token_to_id("<|im_start|>") != eos + 1 ||
      tok.token_to_id("<|im_end|>") != im_end || tok.token_to_id("</think>") != think_end ||
      (language_model && (tok.token_to_id("<|00000|>") != music_start ||
                          tok.token_to_id("<|32767|>") != music_start + codec_size - 1)))
    throw std::invalid_argument("ACE Music tokenizer mismatch");
  return tok;
}

Tokens chat(const text::Tokenizer& tok, const std::string& caption, const std::string& lyrics,
            bool abc) {
  std::string user = "# Caption\n" + trim(caption) + "\n\n# Lyric\n" + lyrics + "\n";
  size_t end = 0;
  for (int i = 0; i < 4096 && end < user.size(); ++i) text::utf8_next(user, end);
  user.resize(end);
  Tokens ids{eos + 1};
  append(ids, tok.encode("system\n" + instruction, false));
  ids.push_back(im_end);
  append(ids, tok.encode("\n", false));
  ids.push_back(eos + 1);
  append(ids, tok.encode("user\n" + user + "\n\n# Reference\nnone\nuse_abc: " +
                         (abc ? "true" : "false"), false));
  ids.push_back(im_end);
  append(ids, tok.encode("\n", false));
  ids.push_back(eos + 1);
  append(ids, tok.encode("assistant\n", false));
  return ids;
}

enum class Stage { Plan, Score, Music };

int sample(std::vector<float> logits, const Tokens& history, const MusicSettings& s,
           Stage stage, std::mt19937_64& rng) {
  bool music = stage == Stage::Music, abc = stage == Stage::Score;
  int offset = music ? eos : 0;
  if (abc) logits.resize(eos);
  const int window = music ? 50 : abc ? 100 : 0;
  const float penalty = music ? s.repetition_penalty : 1.005f;
  for (int i = std::max(0, int(history.size()) - window); i < int(history.size()); ++i) {
    auto& x = logits.at(history[i] - offset);
    x = x < 0 ? x * penalty : x / penalty;
  }
  int top_k = music ? (s.top_k ? s.top_k : 100) : 30;
  float top_p = music ? s.top_p : .9f;
  float temperature = music ? s.temperature : abc ? .7f : 1.f;
  Tokens order;
  order.reserve(logits.size());
  for (int i = 0; i < int(logits.size()); ++i) {
    int id = i + offset;
    if (music && id != eos && id != im_end && id < music_start) continue;
    if (!std::isfinite(logits[i])) throw std::runtime_error("non-finite ACE Music logits");
    order.push_back(i);
  }
  std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
    return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
  });
  if (!temperature) return order[0] + offset;
  double total = 0;
  float maximum = logits[order[0]];
  for (int i : order) {
    logits[i] = std::exp((logits[i] - maximum) / temperature);
    total += logits[i];
  }
  std::vector<double> probabilities;
  double sum = 0;
  for (int i = 0; i < top_k && sum < top_p * total; ++i) {
    probabilities.push_back(logits[order[i]]);
    sum += probabilities.back();
  }
  std::discrete_distribution<int> pick(probabilities.begin(), probabilities.end());
  return order[pick(rng)] + offset;
}

Tokens generate(Runtime& rt, Progress& progress, const GenerateRequest& r, Stage stage,
                const text::Tokenizer& tok, Tokens input, int limit) {
  const bool music = stage == Stage::Music;
  if (input.size() + limit > context)
    throw std::invalid_argument("ACE Music text, score and duration exceed the 24576-token context");
  moss::TemporaryBufferScope buffers;
  LanguageModel model{rt, progress, int(input.size()) + limit};
  std::mt19937_64 rng(uint64_t(r.seed) + int(music));
  Tokens history;
  for (int i = 0; i < limit; ++i) {
    int id = sample(model.logits(input, music), history, r.music, stage, rng);
    progress.advance();
    if (id == eos || id == im_end) break;
    history.push_back(id);
    if (stage == Stage::Plan && id == think_end) break;
    if (stage == Stage::Score && tok.decode(Tokens(history.end() - std::min<size_t>(8, history.size()),
                                                   history.end())).find("</abc>") != std::string::npos)
      break;
    input.assign(1, id);
  }
  return history;
}

struct Metadata {
  std::string bpm = "N/A", key = "N/A", meter = "N/A", language, caption;
};

// Read the flat fields emitted by Flash. Keep the original plan for the LM,
// replacing only duration so that the requested frame ceiling and plan agree.
std::string plan_text(const std::string& generated, double duration, Metadata& meta) {
  if (generated.find("</think>") == std::string::npos)
    throw std::runtime_error("ACE Music did not complete its metadata plan");
  std::ostringstream result;
  result << std::setprecision(15);
  bool wrote_duration = false;
  std::istringstream input(generated);
  std::string line;
  while (std::getline(input, line)) {
    if (line == "</think>" && !wrote_duration) result << "duration: " << duration << "\n";
    if (line.rfind("duration:", 0) == 0) {
      result << "duration: " << duration << "\n";
      wrote_duration = true;
      continue;
    }
    result << line << "\n";
    auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    auto key = line.substr(0, colon), value = trim(line.substr(colon + 1));
    if (value.size() >= 2 && (value.front() == '\'' || value.front() == '"') &&
        value.front() == value.back()) value = value.substr(1, value.size() - 2);
    if (value.empty() || value == "null" || value == "N/A" || value == "none") continue;
    if (key == "bpm") meta.bpm = value;
    if (key == "keyscale") meta.key = value;
    if (key == "caption") meta.caption = value;
    if (key == "language") meta.language = trim(value.substr(0, value.find(',')));
    if (key == "timesignature") meta.meter = trim(value.substr(0, value.find("time signature")));
  }
  return trim(result.str());
}

Tensor encode(Runtime& rt, Progress& progress, const text::Tokenizer& tok, std::string name,
              const std::string& input, size_t limit) {
  auto ids = tok.encode(input, false);
  ids.push_back(eos);
  append(ids, tok.encode("\n", false));
  if (ids.size() > limit) ids.resize(limit);
  auto prefix = "text_encoders." + name + ".";
  moss::TemporaryBufferScope buffers;
  auto result = tower(rt, embedding(rt, prefix + "embed_tokens.weight", ids), prefix, progress);
  rt.release_prefix(prefix);
  return result;
}
} // namespace

Conditioning condition(Runtime& rt, const GenerateRequest& r, int frames, Progress& progress) {
  if (trim(r.prompt).empty()) throw std::invalid_argument("ACE Music requires a caption");
  auto lyrics = normalize_lyrics(r.music.lyrics);
  Metadata meta;
  meta.caption = r.prompt;
  bool abc = r.music.planning == "full";
  int score_budget = abc && r.music.abc.empty() ? r.music.abc_max_tokens : 0;
  progress.begin(RunStage::kConditioning, 1024 + score_budget + frames);
  Conditioning result;
  {
    auto tok = tokenizer(rt, true);
    auto prefix = chat(tok, r.prompt, lyrics, abc);
    auto generated = generate(rt, progress, r, Stage::Plan, tok, prefix, 1024);
    auto plan = tok.encode(plan_text(tok.decode(generated), r.music.duration, meta));
    append(prefix, plan);
    progress.remaining(score_budget + frames);
    if (abc) {
      std::string score = trim(r.music.abc);
      if (score_budget) {
        auto prompt = prefix;
        append(prompt, tok.encode("\n<abc>\n", false));
        score = tok.decode(generate(rt, progress, r, Stage::Score, tok, std::move(prompt), score_budget));
        auto end = score.find("</abc>");
        if (end != std::string::npos) score.resize(end);
        else {
          auto bar = score.rfind('|'), key = score.find("\nK:");
          if (bar == std::string::npos || key == std::string::npos || bar <= key) score.clear();
          else score.resize(bar + 1);
        }
      }
      score = trim(score);
      if (score.empty()) {
        prefix = chat(tok, r.prompt, lyrics, false);
        append(prefix, plan);
      } else append(prefix, tok.encode("\n<abc>\n" + score + "\n</abc>", false));
    }
    progress.remaining(frames);
    append(prefix, tok.encode("\n\n", false));
    result.codes = generate(rt, progress, r, Stage::Music, tok, std::move(prefix), frames);
    if (result.codes.empty()) throw std::runtime_error("ACE Music stopped before producing audio");
    for (auto& code : result.codes) code -= music_start;
    progress.remaining(0);
  }
  rt.release_prefix(lm);
  auto tok = tokenizer(rt, false);
  if (lyrics == "[Instrumental]") meta.language = "zxx";
  else if (meta.language.empty() || meta.language == "unknown" || meta.language == "zxx" ||
           meta.language == "und") meta.language = "en";
  std::string prompt = instruction + "\n\n# Caption\n" + meta.caption + "\n\n# Metas\n- bpm: " +
                       meta.bpm + "\n- timesignature: " + meta.meter + "\n- keyscale: " +
                       meta.key + "\n- duration: " + std::to_string(int(std::ceil(r.music.duration))) +
                       " seconds\n";
  result.prompt = encode(rt, progress, tok, "prompt_encoder", prompt, 512);
  result.lyrics = encode(rt, progress, tok, "lyrics_encoder",
                         "# Languages\n" + meta.language + "\n\n# Lyric\n" + r.music.lyrics, 2048);
  return result;
}
} // namespace slopfab::music::ace
