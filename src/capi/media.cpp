#include "media.h"
#include "slopfab/model_profile.h"
#include <cmath>

namespace {
slopfab::UpscaleOptions imagesr_options(const slopfab_imagesr_options* o) {
  require_media(o && o->model_path && *o->model_path, "ImageSR requires a model path");
  require_media(o->streaming == 0 || o->streaming == 1, "invalid ImageSR streaming flag");
  slopfab::UpscaleOptions result;
  result.vae_path = o->vae_path ? o->vae_path : "";
  result.tile_size = o->tile_size;
  result.imagesr_scale = o->scale;
  result.imagesr_creativity = o->creativity;
  result.imagesr_streaming = o->streaming != 0;
  result.device = o->device;
  slopfab::validate_upscale_options(result, slopfab::UpscaleMethod::kImageSr);
  return result;
}
} // namespace

extern "C" {
int SLOPFAB_CALL slopfab_request_set_h3_audio_only(slopfab_request* r, int32_t enabled) {
  if (!r || (enabled != 0 && enabled != 1))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "H3 audio only expects a request and 0 or 1");
  r->request.h3_audio_only = enabled != 0;
  return SLOPFAB_OK;
}

int SLOPFAB_CALL slopfab_request_set_audio_restore(slopfab_request* r, float mix) {
  if (!r || !(mix >= 0 && mix <= 1))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "audio restore expects a request and mix in [0,1]");
  r->options.audio_restore = mix;
  return SLOPFAB_OK;
}

int SLOPFAB_CALL slopfab_request_set_split_steps(slopfab_request* r, int32_t step, int32_t width,
    int32_t height, const char* transformer, const char* upscaler) {
  return media_call(false, [&] {
    require_media(r && step >= 0 && width >= 0 && height >= 0 && ((width == 0) == (height == 0)),
                  "invalid split step or dimensions");
    slopfab::SplitSteps split;
    if (step) {
      split.step = step;
      split.width = width;
      split.height = height;
      if (transformer) split.transformer_path = transformer;
      if (upscaler && *upscaler) split.upscaler_path = upscaler;
    }
    r->request.split = std::move(split);
  });
}

int SLOPFAB_CALL slopfab_request_add_split_lora(slopfab_request* r, const char* path, float strength) {
  return media_call(false, [&] {
    require_media(r && r->request.split.step && path && *path && std::isfinite(strength),
                  "split LoRA requires a split, path and finite strength");
    r->request.split.loras.push_back({path, strength});
  });
}

int SLOPFAB_CALL slopfab_request_set_music_abc_file(slopfab_request* r, const char* path) {
  return media_call(false, [&] {
    require_media(r && path, "missing request or ABC path");
    if (!*path) {
      r->request.music.abc.clear();
      return;
    }
    const auto family = slopfab::request_model_family(r->request);
    require_media((family == "ace_music_v1_flash" || family == "yue2") && !r->request.music_composition,
                  "ABC input requires ACE Music or YuE2 composition");
    r->request.music.abc = slopfab::read_music_abc(path);
  });
}

int SLOPFAB_CALL slopfab_request_set_imagesr_options(slopfab_request* r,
                                                     const slopfab_imagesr_options* o) {
  return media_call(false, [&] {
    require_media(r, "null request");
    auto options = imagesr_options(o);
    r->options.upscale_model_path = o->model_path;
    r->options.upscale_method = slopfab::UpscaleMethod::kImageSr;
    r->options.upscale = std::move(options);
  });
}

int SLOPFAB_CALL slopfab_imagesr_upscale(const slopfab_imagesr_options* o, int32_t backend,
    const float* input, size_t input_count, int32_t frames, int32_t height, int32_t width,
    float* output, size_t output_count, slopfab_media_progress_fn progress, void* user) {
  return media_call(true, [&] {
    using namespace slopfab;
    const auto options = imagesr_options(o);
    require_media(backend == SLOPFAB_INFERENCE_CUDA || backend == SLOPFAB_INFERENCE_VULKAN,
                  "invalid ImageSR backend");
    const auto method = UpscaleMethod::kImageSr;
    const auto size = upscale_output_elements(frames, height, width, method, options);
    require_media(input && output && input_count == size / o->scale / o->scale && output_count >= size,
                  "wrong ImageSR buffer size");
    const auto device = backend == SLOPFAB_INFERENCE_CUDA ? DeviceBackend::kCuda : DeviceBackend::kVulkan;
    MediaProgress update{progress, user};
    update("imagesr", 0);
    auto model = make_upscaler(method, o->model_path, device);
    auto pixels = model->upscale(PixelBuffer(input, input + input_count), frames, height, width,
                                 options, [&](int done, int total) {
      update("imagesr", double(done) / total);
      return true;
    });
    require_media(pixels.size() == size, "unexpected ImageSR output shape");
    std::copy(pixels.begin(), pixels.end(), output);
  });
}
} // extern "C"
