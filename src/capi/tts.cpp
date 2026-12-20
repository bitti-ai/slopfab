#include "audio.h"
#include "../drama3/drama3.h"

namespace drama = slopfab::drama3;

extern "C" {
int SLOPFAB_CALL slopfab_drama3_defaults(slopfab_drama3_options* out) {
  if (!out) return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "missing Drama 3 options");
  *out = {};
  out->backend = "auto";
  out->max_frames = 2048;
  out->top_k = 30;
  out->temperature = 1.f;
  out->top_p = .9f;
  return SLOPFAB_OK;
}

int SLOPFAB_CALL slopfab_drama3_synthesize(const slopfab_drama3_options* o, const char* text,
    slopfab_audio** out, char** report, slopfab_media_progress_fn progress, void* user) {
  if (out) *out = nullptr;
  if (report) *report = nullptr;
  return media_call(true, [&] {
    using namespace slopfab::json;
    require_media(o && text && (out || report) && o->model && *o->model && o->codec &&
                  *o->codec && o->tokenizer && *o->tokenizer, "missing Drama 3 inputs or output");
    require_media(o->max_frames >= 1 && o->max_frames <= 8192 && o->top_k >= 1 &&
                  o->top_k <= 4096 && o->temperature >= 0 && o->temperature <= 10 &&
                  o->top_p >= .000001f && o->top_p <= 1 && o->vram_mib >= 0 &&
                  o->vram_mib <= 1048576, "invalid Drama 3 sampling or memory settings");
    require_media(o->reference_count <= 16 && (!o->reference_count || o->references),
                  "Drama 3 supports up to 16 paired references");
    require_media(std::strlen(text) <= 1024 * 1024, "Drama 3 script exceeds 1 MiB");
    drama::tagged(text);
    drama::Options options;
    options.model = o->model;
    options.codec = o->codec;
    options.tokenizer = o->tokenizer;
    options.seed = o->seed;
    options.max_frames = o->max_frames;
    options.top_k = o->top_k;
    options.top_p = o->top_p;
    options.temperature = o->temperature;
    options.vram_mib = o->vram_mib;
    MediaProgress update{progress, user};
    options.progress = [&](const char* stage, int step, int total) {
      update(stage, total > 0 ? double(step) / total : -1);
    };
    update("prepare", 0);
    std::vector<drama::Reference> references;
    for (size_t i = 0; i < o->reference_count; ++i) {
      const auto& ref = o->references[i];
      require_media(ref.audio && ref.transcript, "missing voice reference audio or transcript");
      references.push_back(drama::voice_reference(ref.transcript, int(i), ref.audio->interleaved,
                                                   ref.audio->sample_rate, ref.audio->channels));
    }
    const auto backend = drama::prepare(options, audio_backend(o->backend), !out);
    Object data{{"backend", Value(backend)}, {"sample_rate", Value(double(drama::rate))},
                {"seed", Value(std::to_string(options.seed))}, {"max_frames", Value(double(options.max_frames))}};
    if (!out) {
      const auto rows = drama::prompt(options, text, references, true);
      data["prompt_rows"] = Value(double(rows.size()));
      return_string(report, stringify(Value(data)));
      return;
    }
    std::vector<float> pcm;
    const auto speech = drama::synthesize(options, text, references, pcm);
    update("complete", 1);
    auto result = std::make_unique<slopfab_audio>(std::move(pcm), drama::rate, 1);
    if (report) {
      data["frames"] = Value(double(speech.frames.size()));
      data["duration_seconds"] = Value(double(result->interleaved.size()) / drama::rate);
      data["truncated"] = Value(speech.truncated);
      data["dense_device_bytes"] = Value(double(speech.dense_device_bytes));
      data["expert_device_bytes"] = Value(double(speech.expert_device_bytes));
      data["expert_cache_hits"] = Value(double(speech.expert_hits));
      data["expert_reads"] = Value(double(speech.expert_reads));
      return_string(report, stringify(Value(data)));
    }
    *out = result.release();
  });
}
} // extern "C"
