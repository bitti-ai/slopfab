#include "audio.h"
#include "../audio/song_controls.h"
#include "slopfab/audio/restore.h"
#include "../audio/publish_wav.h"
#include <limits>

using namespace slopfab::audio;
using namespace slopfab::audio::controls;

extern "C" {
int SLOPFAB_CALL slopfab_audio_from_pcm(const slopfab_audio_view* input, slopfab_audio** out) {
  if (out) *out = nullptr;
  return media_call(false, [&] {
    require_media(input && out && input->samples && input->frames &&
                  (input->channels == 1 || input->channels == 2) &&
                  input->frames <= std::vector<float>().max_size() / input->channels &&
                  input->sample_rate > 0 && input->sample_rate <= 384000, "invalid PCM input");
    const auto count = input->frames * input->channels;
    std::vector<float> samples(input->samples, input->samples + count);
    for (float sample : samples)
      require_media(std::isfinite(sample), "non-finite PCM input");
    *out = new slopfab_audio(std::move(samples), input->sample_rate, input->channels);
  });
}

int SLOPFAB_CALL slopfab_audio_read_wav(const char* path, slopfab_audio** out) {
  if (out) *out = nullptr;
  return media_call(false, [&] {
    require_media(path && *path && out, "missing WAV path or output");
    *out = new slopfab_audio(read_wav(path, false));
  });
}

int SLOPFAB_CALL slopfab_audio_get_view(const slopfab_audio* input, slopfab_audio_view* out) {
  if (out) *out = {};
  return media_call(false, [&] {
    require_media(input && out, "missing audio or view");
    *out = {input->interleaved.data(), input->interleaved.size() / input->channels,
            input->channels, input->sample_rate};
  });
}

int SLOPFAB_CALL slopfab_audio_write_wav(const slopfab_audio* input, const char* path, int32_t format) {
  return media_call(false, [&] {
    require_media(input && path && *path, "missing audio or WAV path");
    SampleFormat f;
    switch (format) {
    case SLOPFAB_WAV_PCM16: f = SampleFormat::kPcm16; break;
    case SLOPFAB_WAV_PCM24: f = SampleFormat::kPcm24; break;
    case SLOPFAB_WAV_FLOAT32: f = SampleFormat::kFloat32; break;
    default: throw std::invalid_argument("invalid WAV format");
    }
    write_wav_atomic(std::filesystem::u8path(path), input->interleaved, input->channels, input->sample_rate, f);
  });
}

void SLOPFAB_CALL slopfab_audio_destroy(slopfab_audio* audio) { delete audio; }

int SLOPFAB_CALL slopfab_audio_mastering_templates(char** out) {
  if (out) *out = nullptr;
  return media_call(false, [&] {
    require_media(out, "missing template list output");
    Array templates;
    for (const auto& t : mastering_templates()) {
      const auto defaults = mastering_settings(t.name, SongLevels{}, 48000);
      templates.emplace_back(Object{{"name", str(t.name)}, {"description", str(t.description)},
                                    {"lufs", num(*defaults.target_lufs)}});
    }
    return_string(out, stringify(Value(templates)));
  });
}

int SLOPFAB_CALL slopfab_audio_analyze(const slopfab_audio* input, char** out) {
  if (out) *out = nullptr;
  return media_call(false, [&] {
    require_media(input && out, "missing audio or analysis output");
    return_string(out, stringify(levels_json(
        analyze_song(input->interleaved, input->channels, input->sample_rate))));
  });
}

int SLOPFAB_CALL slopfab_audio_process(const slopfab_audio* input, const char* settings,
    float mix, slopfab_audio** out, char** report, slopfab_media_progress_fn progress, void* user) {
  if (out) *out = nullptr;
  if (report) *report = nullptr;
  return media_call(false, [&] {
    require_media(input && (out || report) && mix >= 0 && mix <= 1, "invalid audio process arguments");
    Controls controls;
    const auto base = parse_template(parse(settings && *settings ? settings : "{}"), controls);
    MediaProgress update{progress, user};
    update("analyze", 0);
    const auto before = analyze_song(input->interleaved, input->channels, input->sample_rate);
    auto chain = mastering_settings(base, before, input->sample_rate);
    apply_controls(chain, controls);
    auto result = std::make_unique<slopfab_audio>(*input);
    if (mix > 0) {
      update("restore");
      restore_audio(result->interleaved, result->channels, result->sample_rate, mix);
    }
    const auto stats = process_song(result->interleaved, result->channels, result->sample_rate,
                                    chain, [&](const char* stage) { update(stage); });
    update("complete", 1);
    if (report) {
      Object data{{"input", levels_json(before)}, {"output", levels_json(stats.output)},
                  {"settings", resolved(chain)}, {"audio_restore", num(mix)},
                  {"loudness_gain_db", num(stats.loudness_gain_db)},
                  {"limiter_reduction_db", num(stats.limiter_reduction_db)},
                  {"would_clip", Value(stats.output.peak_dbfs > 0)},
                  {"target_met", chain.target_lufs ? Value(stats.target_met) : Value{}}};
      return_string(report, stringify(Value(data)));
    }
    if (out) *out = result.release();
  });
}
} // extern "C"
