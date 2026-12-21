#include "harness.h"
#include "slopfab/music.h"
#include "slopfab/json.h"
#include "slopfab/safetensors.h"
#include "slopfab/text/tokenizer.h"
#include "slopfab/pipeline.h"
#include "slopfab/generate.h"
#include "../src/text/nfc.h"
#include "../src/music/progress.h"
#include "../src/music/ace_plan.h"
#include "../src/music/composition.h"
#include "../src/music/dpmpp_2m.h"
#include <algorithm>
#include <limits>
#include <cmath>

SLOPFAB_TEST(music_yue_tokenizer_repairs_only_split_pattern) {
  using namespace slopfab;
  const std::string pattern =
      R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  auto load = [](const std::string& regex) {
    const std::string source =
        R"({"model":{"vocab":{"a":0,"b":1,"ab":2,"\\\\":3},"merges":["a b"]},)"
        R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
        R"({"type":"Split","behavior":"Isolated","invert":false,"pattern":{"Regex":)" +
        json::stringify(json::Value(regex)) + R"(}},{"type":"ByteLevel"}]}})";
    TensorView blob{"text_encoders.yue2_tokenizer_json", DType::kU8, {int64_t(source.size())},
                    source.data(), source.size()};
    auto file = SafeTensors::borrowed({{blob.name, blob}}, {}, "yue");
    text::Tokenizer tokenizer;
    music::load_yue_tokenizer(tokenizer, file);
    CHECK(tokenizer.encode("ab") == std::vector<int32_t>{2});
    CHECK(tokenizer.token_to_id("\\\\") == 3);
  };
  load(pattern);
  std::string escaped;
  for (char c : pattern) {
    if (c == '\\')
      escaped += c;
    escaped += c;
  }
  load(escaped);
  bool rejected = false;
  try {
    load(escaped + "x");
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  CHECK(rejected);
}

SLOPFAB_TEST(ace_multiline_caption) {
  using namespace slopfab::music::ace;
  Metadata meta;
  const auto plan = plan_text("<think>\nbpm: 120\ncaption: 'Folk guitar with a soft\n"
                              "  female vocal and strings.'\nduration: 200\nlanguage: en, fr\n"
                              "timesignature: 4 time signature\n</think>", 8.5, meta);
  CHECK(meta.bpm == "120" && meta.language == "en" && meta.meter == "4");
  CHECK(meta.caption == "Folk guitar with a soft female vocal and strings.");
  CHECK(plan.find("duration: 8.5\n") != std::string::npos);
  CHECK(plan.find("duration: 200") == std::string::npos);
  CHECK(plan.find("\n  female vocal") != std::string::npos);
}

SLOPFAB_TEST(ace_retake_plan) {
  using namespace slopfab;
  GenerateRequest r;
  auto song = std::make_shared<MusicComposition>();
  song->composer = "ace_music_v1_flash";
  song->codes.resize(150);
  song->plan = "<think>\n</think>";
  song->duration = 9;
  r.music_composition = song;
  CHECK(resolve_plan(r).music_frames == 150);
  r.music = parse_music_settings(R"({"retake_at":5})");
  auto plan = resolve_plan(r);
  CHECK(plan.music_retake_frame == 124);
  CHECK(plan.music_frames == 225);
  r.music.retake_at = 0;
  CHECK(resolve_plan(r).music_retake_frame == 0);
  r.music.retake_at = 4.56;
  CHECK(resolve_plan(r).music_retake_frame == 114);
  r.music.retake_at = 6;
  r.music_compose_only = true;
  CHECK(resolve_plan(r).num_inference_steps == 0);
  r.music_compose_only = false;
  auto rejected = [&] {
    try {
      resolve_plan(r);
      return false;
    } catch (const std::invalid_argument&) {
      return true;
    }
  };
  song->duration = 6;
  CHECK(rejected());
  for (double at : {-1., 6.01, std::numeric_limits<double>::quiet_NaN()}) {
    r.music.retake_at = at;
    CHECK(rejected());
  }
  r.music.retake_at = 1;
  r.model_family = "yue2";
  CHECK(rejected());
  r.model_family = "ace_music_v1_flash";
  song->composer = "yue2";
  CHECK(rejected());
  r.music_composition.reset();
  CHECK(rejected());
}

SLOPFAB_TEST(yue_extend_and_retake_plan) {
  using namespace slopfab;
  GenerateRequest r;
  auto song = std::make_shared<MusicComposition>();
  song->composer = "yue2";
  song->planning = "melody";
  song->codes.resize(25);
  song->duration = 9;
  r.music_composition = song;
  r.music = parse_music_settings(R"({"extend_to":1.2,"flow_sampler":"dpmpp_2m"})");
  auto p = resolve_plan(r);
  CHECK(p.music_retake_frame == 25 && p.music_frames == 30);
  CHECK(p.music_render_source && p.num_model_evaluations() == 64);
  r.music_compose_only = true;
  CHECK(resolve_plan(r).num_model_evaluations() == 0);
  r.music_compose_only = false;
  r.music = parse_music_settings(R"({"retake_at":0.399})");
  p = resolve_plan(r);
  CHECK(p.music_retake_frame == 9 && p.music_frames == 225);
  r.music.extend_to = 1.5;
  p = resolve_plan(r);
  CHECK(p.music_retake_frame == 9 && p.music_frames == 38);
  auto rejected = [&] {
    try {
      resolve_plan(r);
      return false;
    } catch (const std::invalid_argument&) {
      return true;
    }
  };
  r.music.retake_at.reset();
  for (double duration : {0., 1., 301., std::numeric_limits<double>::quiet_NaN()}) {
    r.music.extend_to = duration;
    CHECK(rejected());
  }
  song->codes.resize(7);
  r.music.extend_to = .28;
  CHECK(rejected());
  r.music.extend_to = 2;
  r.model_family = "ace_music_v1_flash";
  CHECK(rejected());
  r.model_family = "yue2";
  r.music_composition.reset();
  CHECK(rejected());
}

SLOPFAB_TEST(yue_extend_pcm_tail_and_replay) {
  using namespace slopfab;
  constexpr int frame = music::stereo_values;
  constexpr int end = 3 * frame - 2 * music::yue_tail_samples;
  std::vector<float> original(end, .25f);
  original.back() = -.25f;
  std::vector<float> decoded(end + frame, .5f);
  auto extended = decoded;
  auto edit = music::apply_music_edit(extended, 3, std::make_shared<MusicRender>(),
                                     [&](int) { return original; });
  CHECK(std::equal(original.begin(), original.end(), extended.begin()));
  CHECK(extended[end] == .25f && extended[end + 1] == -.25f);
  CHECK(extended[end + 480] == .5f);
  auto replay = decoded;
  music::apply_music_edit(replay, -1, edit, {});
  CHECK(replay == extended);
  // Another extension reconstructs the first splice from the prior latents.
  std::vector<float> longer(end + 2 * frame, 0.f);
  music::apply_music_edit(longer, 4, edit, [&](int) { return decoded; });
  CHECK(std::equal(extended.begin(), extended.end(), longer.begin()));
}

SLOPFAB_TEST(music_completed_progress) {
  using namespace slopfab;
  struct Event {
    RunStage stage;
    int step, total;
  };
  std::vector<Event> events;
  RunOptions options;
  options.hook_userdata = &events;
  options.on_progress = [](RunStage stage, int step, int total, void* data) {
    static_cast<std::vector<Event>*>(data)->push_back({stage, step, total});
    return true;
  };
  music::Progress progress(options);
  // ABC stops after two tokens; semantic generation stops after one.
  progress.begin(RunStage::kConditioning, 35);
  progress.poll();
  progress.advance();
  progress.advance();
  progress.remaining(3);
  progress.advance();
  progress.remaining(0);
  CHECK(events[0].step == -1 && events[0].total == 35);
  CHECK(events[1].step == -1 && events[1].total == 35);
  CHECK(events[4].step == 1 && events[4].total == 5);
  CHECK(events.back().step == 2 && events.back().total == 3);
  // Flow has two chunks of three steps, with block heartbeats between steps.
  events.clear();
  progress.begin(RunStage::kDenoising, 6);
  for (int chunk = 0; chunk < 2; ++chunk) {
    for (int step = 0; step < 3; ++step) {
      progress.poll();
      progress.poll();
      progress.advance();
    }
  }
  int last = -1;
  for (const auto& event : events) {
    CHECK(event.stage == RunStage::kDenoising && event.total == 6);
    CHECK(event.step == last || event.step == last + 1);
    last = event.step;
  }
  CHECK(last == 5);
  // A block heartbeat must still cancel before the next unit completes.
  options.on_progress = [](RunStage, int, int, void*) { return false; };
  bool cancelled = false;
  try {
    progress.poll();
  } catch (const music::ProgressCancelled&) {
    cancelled = true;
  }
  CHECK(cancelled);
}

SLOPFAB_TEST(music_plan_and_guards) {
  using namespace slopfab;
  GenerateRequest r;
  r.model_family = "yue2";
  r.music.duration = 1.01;
  auto p = resolve_plan(r);
  CHECK(p.model.family == "yue2");
  CHECK(p.layout.num_audio_rows == 26);
  CHECK(p.layout.num_video_rows == 0);
  CHECK(p.num_inference_steps == 32);
  CHECK(p.geometry.audio_sample_rate == 48000);
  CHECK(p.geometry.audio_channels == 2);
  auto fails = [](const auto& fn) {
    try {
      fn();
      return false;
    } catch (const std::exception&) {
      return true;
    }
  };
  r.reference_image_paths = {"image.png"};
  CHECK(fails([&] {
    resolve_plan(r);
  }));
  r.reference_image_paths.clear();
  r.music.duration = std::numeric_limits<double>::quiet_NaN();
  CHECK(fails([&] {
    resolve_plan(r);
  }));
  r.music.duration = 301;
  CHECK(fails([&] {
    resolve_plan(r);
  }));
  r.music.duration = 30;
  r.music.planning = "off";
  r.music.abc = "X:1";
  CHECK(fails([&] {
    resolve_plan(r);
  }));
  r.music.abc.clear();
  RunOptions o;
  o.inference_backend = DeviceBackend::kVulkan;
  o.attention_mode = AttentionMode::kFlash2;
  o.vulkan_portable_arithmetic = true;
  validate_generation_options(r, p, o);
  o.vulkan_portable_arithmetic = false;
  CHECK(fails([&] {
    validate_generation_options(r, p, o);
  }));
  o.vulkan_portable_arithmetic = true;
  r.model_family = "ace_music_v1_flash";
  r.music.duration = .99;
  auto ace = resolve_plan(r);
  CHECK(ace.music_frames == 25 && ace.layout.num_audio_rows == 25);
  CHECK(ace.geometry.audio_sample_rate == 48000 && ace.geometry.audio_channels == 2);
  CHECK(ace.geometry.audio_features == 128 && ace.num_model_evaluations() == 32);
  CHECK(ace.music_flow_sampler == "midpoint");
  validate_generation_options(r, ace, o);
  o.vulkan_portable_arithmetic = false;
  CHECK(fails([&] { validate_generation_options(r, ace, o); }));
  o.vulkan_portable_arithmetic = true;
  for (const auto* json : {R"({"planning":"melody"})", R"({"semantic_guidance":1.2})",
                           R"({"flow_guidance":1.5})", R"({"flow_sampler":"dpmpp_2m"})"}) {
    r.music = parse_music_settings(json);
    CHECK(fails([&] { resolve_plan(r); }));
  }
  r.music = MusicSettings{};
  r.model_family = "minimax_music3";
  r.music.planning = "full";
  auto mm = resolve_plan(r);
  validate_generation_options(r, mm, o);
  CHECK(fails([] {
    parse_music_settings(R"({"top_k":1.5})");
  }));
  CHECK(fails([] {
    parse_music_settings(R"({"unknown":true})");
  }));
  auto s = parse_music_settings(
      R"({"lyrics":"[verse]\nHello", "planning":"off", "duration":8,"temperature":0})");
  CHECK(s.lyrics == "[verse]\nHello");
  CHECK(s.duration == 8);
  CHECK(s.temperature == 0);
}

SLOPFAB_TEST(music_yue_flow_sampler_plan) {
  using namespace slopfab;
  GenerateRequest r;
  r.model_family = "yue2";
  CHECK(resolve_plan(r).num_model_evaluations() == 64);
  r.music = parse_music_settings(R"({"flow_sampler":"dpmpp_2m"})");
  CHECK(resolve_plan(r).num_model_evaluations() == 32);
  r.num_inference_steps = 6;
  auto p = resolve_plan(r);
  CHECK(p.music_flow_sampler == "dpmpp_2m");
  CHECK(p.num_model_evaluations() == 6);
  CHECK(describe_plan(r, p).find("6 (dpmpp_2m), 6 predictions per chunk") != std::string::npos);
  r.num_inference_steps = 1;
  CHECK(resolve_plan(r).num_model_evaluations() == 1);
  r.music.flow_sampler = "midpoint";
  CHECK(resolve_plan(r).num_model_evaluations() == 2);
  r.model_family = "minimax_music3";
  bool rejected = false;
  try { resolve_plan(r); } catch (const std::exception&) { rejected = true; }
  CHECK(rejected);
  for (const auto* json : {R"({"flow_sampler":"dpm_2"})", R"({"flow_sampler":2})"}) {
    rejected = false;
    try { parse_music_settings(json); } catch (const std::exception&) { rejected = true; }
    CHECK(rejected);
  }
}

SLOPFAB_TEST(music_yue_dpmpp_reference) {
  // Generated by tools/yue_sampler_reference.py from ComfyUI sample_dpmpp_2m, with
  // denoised = x - sigma * (0.2*x + 0.1*sigma^2*(channel+1)).
  // Covers startup, variable log-step ratios, multistep history and terminal zero.
  const std::vector<std::vector<float>> expected = {
      {.95f, -.7583333333f, .1916666667f},
      {.9108955916f, -.7498008878f, .1610947038f},
      {.8773177033f, -.7334020762f, .1439156271f},
      {.8479645343f, -.7116451584f, .1363193759f},
      {.8223961770f, -.6858781364f, .1365180406f},
      {.7945200082f, -.6639414578f, .1305785504f}};
  slopfab::music::Dpmpp2M solver;
  std::vector<float> state{1.f, -.75f, .25f};
  for (int i = 0; i < 6; ++i) {
    const float sigma = 1 - i / 6.f;
    auto velocity = state;
    for (size_t j = 0; j < state.size(); ++j)
      velocity[j] = .2f * state[j] + .1f * sigma * sigma * (j + 1);
    solver.step(state, velocity, sigma, i == 5 ? 0.f : 1 - (i + 1) / 6.f);
    CHECK_CLOSE(expected[i], state, 2e-7, "YuE2 DPM++ 2M reference");
  }
  // A fresh chunk has no previous prediction. A one-step run denoises directly.
  slopfab::music::Dpmpp2M fresh;
  state = {1.f, -.75f, .25f};
  fresh.step(state, {.3f, .05f, .35f}, 1.f, 0.f);
  CHECK_CLOSE((std::vector<float>{.7f, -.8f, -.1f}), state, 1e-7, "one-step denoise");
}

SLOPFAB_TEST(music_unicode_nfc) {
  using slopfab::text::normalize_nfc;
  CHECK(normalize_nfc("Cafe\xcc\x81") == "Caf\xc3\xa9");
  CHECK(normalize_nfc("\xe1\x84\x80\xe1\x85\xa1\xe1\x86\xa8") == "\xea\xb0\x81");
  CHECK(normalize_nfc("a\xcc\x81\xcc\xa7") == "\xc3\xa1\xcc\xa7");
  CHECK(normalize_nfc("\xe2\x84\xab") == "\xc3\x85");
  CHECK(normalize_nfc("\xcc\x81\xcc\xa7") == "\xcc\xa7\xcc\x81");
}

SLOPFAB_TEST(music_minimax_geometry_and_sampling) {
  using namespace slopfab;
  GenerateRequest r;
  r.model_family = "minimax_music3";
  r.music.duration = 8;
  auto p = resolve_plan(r);
  CHECK(p.music_frames == 200);
  CHECK(p.layout.num_audio_latents == 689);
  CHECK(p.layout.num_audio_rows == 689);
  CHECK(p.layout.num_video_rows == 0);
  CHECK(p.geometry.audio_sample_rate == 44100);
  CHECK(p.num_inference_steps == 30);
  CHECK(p.num_model_evaluations() == 60);
  r.music.duration = 8.04;
  p = resolve_plan(r);
  CHECK(p.music_frames == 201);
  CHECK(p.num_model_evaluations() == 120);
  r.music.duration = 12;
  p = resolve_plan(r);
  CHECK(p.num_model_evaluations() == 120);
  r.music.duration = 12.04;
  p = resolve_plan(r);
  CHECK(p.num_model_evaluations() == 180);
  CHECK(music::minimax_latent_length(1) == 3);
  CHECK(music::minimax_latent_length(7500) == 25839);
  r.music.planning = "off";
  bool rejected = false;
  try {
    resolve_plan(r);
  } catch (const std::exception&) {
    rejected = true;
  }
  CHECK(rejected);
}

SLOPFAB_TEST(music_minimax_long_window_positions) {
  std::vector<float> frequencies(16, 1.f);
  const auto table = slopfab::music::minimax_rotary_table(690, frequencies);
  CHECK(table.size() == 690 * 32);
  // Adjacent positions must remain distinct after crossing BF16's integer
  // precision boundaries. The previous phase cast collapsed both pairs.
  CHECK(std::abs(table[256 * 32] - table[257 * 32]) > .1f);
  CHECK(std::abs(table[512 * 32] - table[513 * 32]) > .1f);
  CHECK(std::abs(table[689 * 32] - std::sin(689.f)) < 1e-6f);
}
