#include "audio.h"
#include "../whisper/internal.h"
#include "../whisper/report.h"
#include "slopfab/separate.h"
#include "slopfab/sheetsage.h"
#include <filesystem>

namespace {
// Resample channels independently to retain the stereo image. The network
// expects 44.1 kHz interleaved stereo even for a mono source.
std::vector<float> demucs_input(const slopfab_audio& input) {
  const size_t frames = input.interleaved.size() / input.channels;
  require_media(input.sample_rate >= 1000 &&
                double(frames) * 44100 / input.sample_rate <= (1ull << 27),
                "unsupported Demucs input length or rate");
  std::vector<float> stereo;
  for (int c = 0; c < input.channels; ++c) {
    std::vector<float> channel(frames);
    for (size_t i = 0; i < frames; ++i)
      channel[i] = input.interleaved[i * input.channels + c];
    if (input.sample_rate != 44100)
      channel = slopfab::whisper::resample_mono(channel, input.sample_rate, 1, 44100);
    stereo.resize(2 * channel.size());
    for (size_t i = 0; i < channel.size(); ++i) {
      stereo[2 * i + c] = channel[i];
      if (input.channels == 1) stereo[2 * i + 1] = channel[i];
    }
  }
  return stereo;
}
} // namespace

extern "C" {
int SLOPFAB_CALL slopfab_audio_separate(const slopfab_audio* input, const char* model,
    const char* backend, double segment, double overlap, slopfab_stems* out,
    slopfab_media_progress_fn progress, void* user) {
  if (out) *out = {};
  return media_call(true, [&] {
    require_media(input && model && out, "missing Demucs input, model or output");
    slopfab::demucs::Options options;
    options.model = model;
    options.backend = audio_backend(backend);
    options.segment = segment;
    options.overlap = overlap;
    slopfab::demucs::validate_options(options);
    MediaProgress update{progress, user};
    options.progress = [&](double fraction, const std::string& stage) {
      update(stage.c_str(), fraction);
      return true;
    };
    update("prepare", 0);
    auto result = input->channels == 2 && input->sample_rate == 44100
        ? slopfab::demucs::separate(input->interleaved, options)
        : slopfab::demucs::separate(demucs_input(*input), options);
    if (result.sources != std::vector<std::string>{"drums", "bass", "other", "vocals"} ||
        result.stems.size() != 4)
      throw std::runtime_error("unexpected Demucs stem layout");
    std::unique_ptr<slopfab_audio> stems[4];
    for (size_t i = 0; i < 4; ++i)
      stems[i] = std::make_unique<slopfab_audio>(std::move(result.stems[i]), result.sample_rate,
                                                 result.channels);
    *out = {stems[0].release(), stems[1].release(), stems[2].release(), stems[3].release(),
            result.backend == "cuda" ? "cuda" : result.backend == "vulkan" ? "vulkan" : "cpu"};
  });
}

int SLOPFAB_CALL slopfab_audio_abc(const slopfab_audio* input, const char* model,
    const char* heads, const char* backend, char** out, char** report,
    slopfab_media_progress_fn progress, void* user) {
  if (out) *out = nullptr;
  if (report) *report = nullptr;
  return media_call(true, [&] {
    require_media(input && model && *model && out && out != report, "invalid SheetSage2 arguments");
    slopfab::sheetsage::Options options;
    options.model = model;
    options.backend = audio_backend(backend);
    if (heads && *heads) {
      options.heads = heads;
    } else {
      auto dir = std::filesystem::u8path(model).parent_path();
      auto refined = dir.filename() == "sheetsage2" ? dir.parent_path() : dir / "SheetSage2-Refined";
      options.heads = (refined / "heads").u8string();
    }
    MediaProgress update{progress, user};
    options.progress = [&](const std::string& stage, double fraction) {
      update(stage.c_str(), fraction);
    };
    update("prepare", 0);
    auto result = slopfab::sheetsage::transcribe(input->interleaved, input->sample_rate,
                                                input->channels, options);
    std::unique_ptr<char, decltype(&std::free)> abc(dup_string(result.abc), &std::free);
    if (!abc) throw std::bad_alloc();
    if (report) {
      using namespace slopfab::json;
      return_string(report, stringify(Value(Object{{"backend", Value(result.backend)},
                        {"bpm", Value(double(result.bpm))}, {"notes", Value(double(result.notes))},
                        {"bars", Value(double(result.bars))}})));
    }
    *out = abc.release();
  });
}

int SLOPFAB_CALL slopfab_audio_transcribe(const slopfab_audio* input,
    const slopfab_whisper_options* o, const char* format, char** out,
    slopfab_media_progress_fn progress, void* user) {
  if (out) *out = nullptr;
  return media_call(true, [&] {
    require_media(input && o && o->model && *o->model && out, "invalid Whisper arguments");
    const std::string type = format && *format ? format : "json";
    require_media(type == "json" || type == "txt" || type == "srt" || type == "vtt",
                  "invalid transcript format");
    require_media(o->beam_size >= 0 && o->beam_size <= 10, "Whisper beam size must be 1..10");
    slopfab::whisper::Options options;
    options.model = o->model;
    options.backend = audio_backend(o->backend);
    if (o->variant && *o->variant) options.variant = o->variant;
    if (o->language && *o->language) options.language = o->language;
    if (o->prompt) options.prompt = o->prompt;
    if (o->beam_size) options.beam_size = o->beam_size;
    options.word_timestamps = o->word_timestamps != 0;
    options.condition_on_previous_text = !o->no_previous_text;
    MediaProgress update{progress, user};
    options.progress = [&](double fraction, const std::string& stage) {
      update(stage.c_str(), fraction);
      return true;
    };
    update("prepare", 0);
    auto result = slopfab::whisper::transcribe(input->interleaved, input->sample_rate,
                                               input->channels, options);
    if (type == "json")
      return_string(out, slopfab::json::stringify(slopfab::whisper::result_json(result)));
    else if (type == "txt")
      return_string(out, result.text);
    else
      return_string(out, slopfab::whisper::subtitles(result, type == "vtt"));
  });
}
} // extern "C"
