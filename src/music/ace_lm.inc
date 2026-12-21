#include "ace.cuh"
#include "ace_plan.h"
#include "slopfab/text/tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>
#include <numeric>
#include <random>
#include <sstream>

namespace slopfab::SLOPFAB_MUSIC_NS::ace {
#ifdef SLOPFAB_MUSIC_VULKAN
using slopfab::music::ace::Metadata;
using slopfab::music::ace::plan_text;
using slopfab::music::ace::trim;
#endif
namespace {
using Tokens = std::vector<int32_t>;
const std::string instruction =
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:";

void append(Tokens& ids, const Tokens& more) {
  ids.insert(ids.end(), more.begin(), more.end());
}

std::string normalize_lyrics(const std::string& value) {
  std::istringstream input(value);
  std::string line, result;
  bool words = false;
  while (std::getline(input, line)) {
    if (!result.empty())
      result += '\n';
    result += trim(line);
    bool tag = false;
    for (char c : trim(line)) {
      if (c == '[')
        tag = true;
      else if (c == ']')
        tag = false;
      else if (!tag && c != ' ' && c != '\t')
        words = true;
    }
  }
  return words ? result : "[Instrumental]";
}

text::Tokenizer tokenizer(const Runtime& rt, bool language_model) {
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
  for (int i = 0; i < 4096 && end < user.size(); ++i)
    text::utf8_next(user, end);
  user.resize(end);
  Tokens ids{eos + 1};
  append(ids, tok.encode("system\n" + instruction, false));
  ids.push_back(im_end);
  append(ids, tok.encode("\n", false));
  ids.push_back(eos + 1);
  append(ids,
         tok.encode("user\n" + user + "\n\n# Reference\nnone\nuse_abc: " + (abc ? "true" : "false"),
                    false));
  ids.push_back(im_end);
  append(ids, tok.encode("\n", false));
  ids.push_back(eos + 1);
  append(ids, tok.encode("assistant\n", false));
  return ids;
}

enum class Stage { Plan, Score, Music };

// Keep the full-vocabulary softmax and the original accumulation order.
// Only the small repetition window can contain values wider than BF16.
struct SampleScratch {
  Tokens order;
  std::vector<float> exp_cache = std::vector<float>(65536);
};

int sample(SampleScratch& scratch, std::vector<float> logits, const Tokens& history,
           const MusicSettings& s, Stage stage, std::mt19937_64& rng) {
  bool music = stage == Stage::Music, abc = stage == Stage::Score;
  int offset = music ? eos : 0;
  if (abc)
    logits.resize(eos);
  const int window = music ? 50 : abc ? 100 : 0;
  const float penalty = music ? s.repetition_penalty : 1.005f;
  for (int i = std::max(0, int(history.size()) - window); i < int(history.size()); ++i) {
    auto& x = logits.at(history[i] - offset);
    x = x < 0 ? x * penalty : x / penalty;
  }
  int top_k = music ? (s.top_k ? s.top_k : 100) : 30;
  float top_p = music ? s.top_p : .9f;
  float temperature = music ? s.temperature : abc ? .7f : 1.f;
  auto& order = scratch.order;
  if (music) {
    order.resize(codec_size + 2);
    order[0] = 0;
    order[1] = im_end - eos;
    std::iota(order.begin() + 2, order.end(), music_start - eos);
  } else {
    order.resize(logits.size());
    std::iota(order.begin(), order.end(), 0);
  }
  for (int i : order)
    if (!std::isfinite(logits[i]))
      throw std::runtime_error("non-finite ACE Music logits");
  std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
    return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
  });
  if (!temperature)
    return order[0] + offset;
  double total = 0;
  float maximum = logits[order[0]];
  auto& cache = scratch.exp_cache;
  std::fill(cache.begin(), cache.end(), -1.f);
  for (int i : order) {
    uint32_t bits;
    std::memcpy(&bits, &logits[i], sizeof(bits));
    if (bits & 0xffff) {
      // Repetition penalties are applied at full precision.
      logits[i] = std::exp((logits[i] - maximum) / temperature);
    } else {
      auto& value = cache[bits >> 16];
      if (value < 0)
        value = std::exp((logits[i] - maximum) / temperature);
      logits[i] = value;
    }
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
                const text::Tokenizer& tok, Tokens input, int limit, Tokens history = {}) {
  const bool music = stage == Stage::Music;
  // Prefill the retained codes once. They also count toward repetition penalties.
  append(input, history);
  if (input.size() + limit > context)
    throw std::invalid_argument(
        "ACE Music text, score and duration exceed the 24576-token context");
#ifndef SLOPFAB_MUSIC_VULKAN
  moss::TemporaryBufferScope buffers;
#endif
  LanguageModel model{rt, progress, int(input.size()) + limit};
  std::mt19937_64 rng(uint64_t(r.seed) + int(music));
  SampleScratch scratch;
  for (int i = 0; i < limit; ++i) {
    int id = sample(scratch, model.logits(input, music), history, r.music, stage, rng);
    progress.advance();
    if (id == eos || id == im_end)
      break;
    history.push_back(id);
    if (stage == Stage::Plan && id == think_end)
      break;
    if (stage == Stage::Score &&
        tok.decode(Tokens(history.end() - std::min<size_t>(8, history.size()), history.end()))
                .find("</abc>") != std::string::npos)
      break;
#ifndef SLOPFAB_MUSIC_VULKAN
    if (!i && limit >= 32)
      model.prepare_decode();
#endif
    input.assign(1, id);
  }
  return history;
}

Tokens encoder_tokens(const text::Tokenizer& tok, const std::string& input, size_t limit) {
  auto ids = tok.encode(input, false);
  ids.push_back(eos);
  append(ids, tok.encode("\n", false));
  if (ids.size() > limit)
    ids.resize(limit);
  return ids;
}

struct RenderTokens {
  Tokens prompt, lyrics;
};

RenderTokens render_tokens(const Runtime& rt, Metadata meta, double duration, bool instrumental,
                           const std::string& words) {
  auto tok = tokenizer(rt, false);
  if (instrumental)
    meta.language = "zxx";
  else if (meta.language.empty() || meta.language == "unknown" || meta.language == "zxx" ||
           meta.language == "und")
    meta.language = "en";
  std::string prompt =
      instruction + "\n\n# Caption\n" + meta.caption + "\n\n# Metas\n- bpm: " + meta.bpm +
      "\n- timesignature: " + meta.meter + "\n- keyscale: " + meta.key +
      "\n- duration: " + std::to_string(int(std::ceil(duration))) + " seconds\n";
  return {encoder_tokens(tok, prompt, 512),
          encoder_tokens(tok, "# Languages\n" + meta.language + "\n\n# Lyric\n" + words, 2048)};
}

Tensor encode(Runtime& rt, Progress& progress, const std::string& name, const Tokens& ids) {
  auto prefix = "text_encoders." + name + ".";
#ifndef SLOPFAB_MUSIC_VULKAN
  moss::TemporaryBufferScope buffers;
#endif
  auto result = tower(rt, embedding(rt, prefix + "embed_tokens.weight", ids), prefix, progress);
  rt.release_prefix(prefix);
  return result;
}
} // namespace

Conditioning condition(Runtime& rt, const GenerateRequest& r, const GeneratePlan& plan,
                       Progress& progress) {
  const auto* saved = r.music_composition.get();
  const bool retake = plan.music_retake_frame >= 0;
  const int kept = retake ? plan.music_retake_frame : 0;
  const int frames = plan.music_frames - kept;
  const auto& caption = saved ? saved->prompt : r.prompt;
  const auto& words = saved ? saved->lyrics : r.music.lyrics;
  const double duration = saved ? saved->duration : r.music.duration;
  if (!saved && trim(caption).empty())
    throw std::invalid_argument("ACE Music requires a caption");
  auto lyrics = normalize_lyrics(words);
  Metadata meta;
  meta.caption = caption;
  Conditioning result;
  std::future<RenderTokens> rendering;
  if (saved && !retake) {
    progress.begin(RunStage::kConditioning);
    result.codes = saved->codes;
    // YuE2 does not produce ACE metadata. Keep the caption and unknown defaults.
    if (saved->composer == "ace_music_v1_flash")
      plan_text(saved->plan, duration, meta);
  } else {
    bool abc = saved ? !saved->score.empty() : r.music.planning == "full";
    int score_budget = !saved && abc && r.music.abc.empty() ? r.music.abc_max_tokens : 0;
    progress.begin(RunStage::kConditioning, (saved ? 0 : 1024) + score_budget + frames);
    {
      // Parse the CPU-only vocabulary while staging the tied output head.
      auto loading = std::async(std::launch::async, [&rt] { return tokenizer(rt, true); });
#ifndef SLOPFAB_MUSIC_VULKAN
      rt.weight(lm + "embed_tokens.weight");
      rt.weight(lm + "initial_state.weight");
      rt.prefetch_layers(lm + "layers.", 24, "ACE language model");
#endif
      auto tok = loading.get();
      auto prefix = chat(tok, caption, lyrics, abc);
      if (saved) {
        plan_text(saved->plan, duration, meta);
        result.plan = saved->plan;
      } else {
        auto generated = generate(rt, progress, r, Stage::Plan, tok, prefix, 1024);
        result.plan = plan_text(tok.decode(generated), duration, meta);
      }
      // Score and music tokens never change the renderer's text inputs.
      // This task reads only checkpoint JSON and text, with no GPU calls or callbacks.
      if (!r.music_compose_only)
        rendering = std::async(std::launch::async | std::launch::deferred, render_tokens,
                               std::cref(rt), meta, duration, lyrics == "[Instrumental]",
                               std::cref(words));
      auto plan_ids = tok.encode(result.plan);
      append(prefix, plan_ids);
      progress.remaining(score_budget + frames);
      if (abc) {
        std::string score = saved ? saved->score : trim(r.music.abc);
        if (score_budget) {
          auto prompt = prefix;
          append(prompt, tok.encode("\n<abc>\n", false));
          score = tok.decode(
              generate(rt, progress, r, Stage::Score, tok, std::move(prompt), score_budget));
          auto end = score.find("</abc>");
          if (end != std::string::npos)
            score.resize(end);
          else {
            auto bar = score.rfind('|'), key = score.find("\nK:");
            if (bar == std::string::npos || key == std::string::npos || bar <= key)
              score.clear();
            else
              score.resize(bar + 1);
          }
        }
        score = trim(score);
        result.score = score;
        if (score.empty()) {
          prefix = chat(tok, caption, lyrics, false);
          append(prefix, plan_ids);
        } else
          append(prefix, tok.encode("\n<abc>\n" + score + "\n</abc>", false));
      }
      progress.remaining(frames);
      append(prefix, tok.encode("\n\n", false));
      Tokens history;
      for (int i = 0; i < kept; ++i)
        history.push_back(music_start + saved->codes.at(i));
      result.codes = generate(rt, progress, r, Stage::Music, tok, std::move(prefix), frames,
                              std::move(history));
      if (retake && int(result.codes.size()) == kept)
        throw std::runtime_error("ACE Music stopped at the retake point without generating new codes");
      if (result.codes.empty())
        throw std::runtime_error("ACE Music stopped before producing audio");
      for (auto& code : result.codes)
        code -= music_start;
      progress.remaining(0);
    }
    rt.release_prefix(lm);
    if (r.music_compose_only)
      return result;
  }
#ifndef SLOPFAB_MUSIC_VULKAN
  // The LM is gone. Stage the flow stack during the two text towers.
  rt.prefetch_layers(dit + "layers.", 24, "ACE flow");
#endif
  auto ids = rendering.valid() ? rendering.get()
                               : render_tokens(rt, meta, duration, lyrics == "[Instrumental]", words);
  result.prompt = encode(rt, progress, "prompt_encoder", ids.prompt);
  result.lyrics = encode(rt, progress, "lyrics_encoder", ids.lyrics);
  return result;
}
} // namespace slopfab::SLOPFAB_MUSIC_NS::ace
