#include "internal.h"
#include "slopfab/model_profile.h"

namespace {
bool valid_bridge_settings(int left, int right, int context) {
  return left >= 0 && right >= 0 && left % 17 == 0 && right % 17 == 0 && context >= 5 &&
         context % 17 == 5;
}

int attach_bridge(slopfab_request* request, slopfab::LatentBridge bridge) {
  try {
    (void)slopfab::plan_bridge(bridge, 12);
  } catch (const std::exception& e) {
    return fail(SLOPFAB_ERR_INVALID_REQUEST, e.what());
  }
  request->request.bridge = std::move(bridge);
  return SLOPFAB_OK;
}

int attach_keystone(slopfab_request* request, std::shared_ptr<const slopfab::LatentClip> clip,
                    int capstone, int delay) {
  slopfab::Keystone k{std::move(clip), capstone != 0, delay};
  try {
    slopfab::validate_keystone(k);
  } catch (const std::exception& e) {
    return fail(SLOPFAB_ERR_INVALID_REQUEST, e.what());
  }
  request->request.keystone = std::move(k);
  return SLOPFAB_OK;
}

int attach_end_anchor(slopfab_request* request, std::shared_ptr<const slopfab::LatentClip> clip,
                       int context) {
  try {
    (void)slopfab::plan_latent_end_anchor(*clip, context, 17);
  } catch (const std::exception& e) {
    return fail(SLOPFAB_ERR_INVALID_REQUEST, e.what());
  }
  request->request.end_anchor_latents = std::move(clip);
  request->request.end_anchor_context_frames = context;
  return SLOPFAB_OK;
}
}
extern "C" {
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_preview(
    slopfab_request* request, const char* path, slopfab_preview_fn callback, void* userdata) {
  if (!request) return fail(SLOPFAB_ERR_INVALID_ARGUMENT,"preview: null request");
  return guarded([&] {
    request->options.preview_vae_path = path ? path : "";
    request->options.on_preview = {};
    if (callback && !request->options.preview_vae_path.empty())
      request->options.on_preview = [callback,userdata](const slopfab::GenerationPreview& value) {
        const slopfab_preview preview{value.rgb.data(),value.rgb.size(),value.frames,
                                      value.width,value.height,value.step,value.fps};
        callback(&preview,userdata);
      };
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_lcs(slopfab_request* request, const char* path,
                                                       const char* json) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "LCS: null request");
  return reference_input_guarded([&] {
    if (!path || !*path) {
      request->options.lcs_data.reset();
      request->options.lcs = {};
      request->options.lcs_mask.clear();
      return;
    }
    const auto settings = slopfab::parse_lcs_settings(json ? json : "{}");
    auto data = slopfab::LcsData::load(path);
    if (settings.sharpness != 0 && data->sharpness.empty())
      throw std::invalid_argument("LCS calibration has no sharpness direction");
    if (settings.drift_strength != 0 && data->drift_direction.empty())
      throw std::invalid_argument("LCS calibration has no drift direction");
    if (settings.color_stability != 0 && data->color_reference.empty())
      throw std::invalid_argument("LCS calibration has no color reference");
    if (settings.edge_stability != 0 && data->edge_reference.empty())
      throw std::invalid_argument("LCS calibration has no edge reference");
    request->options.lcs_data = std::move(data);
    request->options.lcs = settings;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_lcs_mask(slopfab_request* request,
                                                            const float* values, size_t count) {
  if (!request || (!values && count) || count > size_t(1) << 28)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "LCS mask: invalid argument");
  return reference_input_guarded([&] {
    std::vector<float> mask;
    if (count)
      mask.assign(values, values + count);
    for (float value : mask)
      if (!std::isfinite(value) || value < 0 || value > 1)
        throw std::invalid_argument("LCS mask must be finite and in [0,1]");
    request->options.lcs_mask = std::move(mask);
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_sampling_callback(slopfab_request* request,
                                                                     slopfab_sampling_fn callback,
                                                                     void* userdata) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "sampling callback: null request");
  return guarded([&] {
    slopfab::SamplingEffect effect;
    if (callback) {
      effect = [callback, userdata](const slopfab::SamplingStep& step) {
        slopfab_sampling_step info{};
        info.struct_size = sizeof(info);
        info.modality = step.modality;
        info.step = step.step;
        info.total_steps = step.total_steps;
        info.evaluation = step.evaluation;
        info.sigma = step.sigma;
        info.sigma_next = step.sigma_next;
        info.latent_frames = step.frames;
        info.latent_height = step.height;
        info.latent_width = step.width;
        info.row_width = step.row_width;
        info.count = step.count;
        info.latent = step.latent;
        info.denoised = step.denoised;
        const int status = callback(&info, userdata);
        if (status != 0 && status != 1)
          throw std::runtime_error("application sampling callback failed: " +
                                   std::to_string(status));
        return status == 0;
      };
    }
    request->options.sampling_effect = std::move(effect);
    return SLOPFAB_OK;
  });
}
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_model_family(
    slopfab_request* request, const char* family) {
  if (!request || !family)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_model_family: null argument");
  return guarded([&] {
    if (*family && std::string(family) != "ideogram4.6" && std::string(family) != "h3" && std::string(family) != "ph3_image" && std::string(family) != "h3_image" && std::string(family) != "moss" && std::string(family) != "fibo2" && std::string(family) != "krea2" && !slopfab::is_music_family(family))
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_model_family: expected ideogram4.6, h3, h3_image, ph3_image, moss, fibo2, krea2, yue2, minimax_music3, ace_music_v1_flash or empty");
    request->request.model_family = family;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_music_dump(
    slopfab_request* request, const char* path, int32_t compose_only) {
  if (!request || !path || (compose_only != 0 && compose_only != 1) || (compose_only && !*path))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_music_dump: provide a path and compose_only 0 or 1");
  return guarded([&] {
    request->options.dump_latents_path = path;
    request->request.music_compose_only = compose_only != 0;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_music_composition(
    slopfab_request* request, const char* path) {
  if (!request || !path)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_music_composition: null argument");
  return guarded([&] {
    try {
      request->request.music_composition = *path ? slopfab::load_music_composition(path) : nullptr;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& e) {
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, e.what());
    }
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_music_settings(slopfab_request* request, const char* source) {
  if (!request || !source) return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_music_settings: null argument");
  return guarded([&] {
    request->request.music = slopfab::parse_music_settings(source);
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_guidance(
    slopfab_request* request, float scale, const char* negative,
    const int32_t* layers, int32_t count) {
  if (!request || !negative || !std::isfinite(scale) || scale < 0 || count < 0 ||
      count > 42 || (count && !layers))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_image_guidance: invalid argument");
  for (int32_t i = 0; i < count; ++i)
    if (layers[i] < 0 || layers[i] >= 42)
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_image_guidance: layer outside [0,42)");
  return guarded([&] {
    std::string prompt = negative;
    std::vector<int> skip;
    if (count) skip.assign(layers, layers + count);
    request->request.negative_prompt = std::move(prompt);
    request->request.uncond_skip_layers = std::move(skip);
    request->request.guidance_scale = scale;
    request->request.guidance_scale_set = true;
    return SLOPFAB_OK;
  });
}
SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_latent_bridge_files(
    slopfab_request* request, const char* left, const char* right, int32_t left_margin,
    int32_t right_margin, int32_t context) {
  if (!request || !left || !*left || !right || !*right ||
      !valid_bridge_settings(left_margin, right_margin, context))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "bridge requires two paths, 17*k margins and 17*k+5 context");
  return guarded([&] {
    return attach_bridge(request,
                         {slopfab::LatentClip::load(left), slopfab::LatentClip::load(right),
                          left_margin, right_margin, context});
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_latent_bridge_generations(
    slopfab_request* request, const slopfab_generation* left, const slopfab_generation* right,
    int32_t left_margin, int32_t right_margin, int32_t context) {
  if (!request || !left || !right || !valid_bridge_settings(left_margin, right_margin, context))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "bridge requires two generations, 17*k margins and 17*k+5 context");
  const int left_status = report_terminal_status(left);
  if (left_status != SLOPFAB_OK)
    return left_status;
  const int right_status = report_terminal_status(right);
  if (right_status != SLOPFAB_OK)
    return right_status;
  return guarded([&] {
    if (!left->latents || !right->latents)
      return fail(SLOPFAB_ERR_INVALID_REQUEST,
                  "enable latent retention before starting both bridge sources");
    return attach_bridge(request,
                         {left->latents, right->latents, left_margin, right_margin, context});
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_latent_bridge(slopfab_request* request) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "clear bridge: null request");
  request->request.bridge.reset();
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_edit_path(slopfab_request* request,
                                                                   const char* path, int32_t x,
                                                                   int32_t y, int32_t width,
                                                                   int32_t height, float strength,
                                                                   int32_t feather) {
  if (!request || !path || !*path)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "image edit: null request or empty path");
  return reference_input_guarded([&] {
    slopfab::ImageEdit edit{
        std::make_shared<const slopfab::RGBImage>(slopfab::load_reference_image(path)),
        x,
        y,
        width,
        height,
        strength,
        feather};
    edit.validate();
    request->request.image_edit = std::move(edit);
    request->request.still_image = true;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_edit_rgb24(
    slopfab_request* request, const uint8_t* pixels, size_t buffer_bytes, int32_t image_width,
    int32_t image_height, size_t row_stride_bytes, int32_t x, int32_t y, int32_t width,
    int32_t height, float strength, int32_t feather) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "image edit: null request");
  return reference_input_guarded([&] {
    auto media = slopfab::ReferenceMedia::video(2);
    media.append_frame(pixels, buffer_bytes, image_width, image_height, row_stride_bytes, 3, 0);
    slopfab::ImageEdit edit{
        std::make_shared<const slopfab::RGBImage>(media.frames().front()->image),
        x,
        y,
        width,
        height,
        strength,
        feather};
    edit.validate();
    request->request.image_edit = std::move(edit);
    request->request.still_image = true;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_snapback(slopfab_request* request,
                                                               int enable) {
  if (!request || enable < -1 || enable > 1)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "image snapback expects -1, 0 or 1");
  if (enable == -1)
    request->request.image_snapback.reset();
  else
    request->request.image_snapback = enable != 0;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_image_edit(slopfab_request* request) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "image edit: null request");
  request->request.image_edit = {};
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_edit_mask_u8(
    slopfab_request* request, const uint8_t* mask, size_t buffer_bytes,
    int32_t width, int32_t height, size_t row_stride_bytes) {
  if (!request || !mask || !request->request.image_edit.image)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "edit mask requires a source image and pixel buffer");
  return reference_input_guarded([&] {
    auto edit = request->request.image_edit;
    if (width != edit.image->width || height != edit.image->height || edit.invert_mask)
      throw std::invalid_argument("edit mask requires source dimensions and non-inverted editing");
    // Division checks the last-row offset without overflowing size_t. The last
    // row need not include trailing stride padding.
    if (row_stride_bytes < size_t(width) || buffer_bytes < size_t(width) ||
        size_t(height - 1) > (buffer_bytes - size_t(width)) / row_stride_bytes)
      throw std::invalid_argument("edit mask buffer or row stride is too small");
    auto snapshot = std::make_shared<std::vector<uint8_t>>(size_t(width) * height);
    for (int y = 0; y < height; ++y)
      std::copy_n(mask + size_t(y) * row_stride_bytes, width,
                  snapshot->data() + size_t(y) * width);
    edit.mask = std::move(snapshot);
    edit.validate();
    request->request.image_edit = std::move(edit);
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_image_edit_mask(slopfab_request* request) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "clear edit mask: null request");
  request->request.image_edit.mask.reset();
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_image_edit_invert_mask(
    slopfab_request* request, int32_t enable) {
  if (!request || (enable != 0 && enable != 1) || !request->request.image_edit.image)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "outpainting requires an image edit and enable 0 or 1");
  return reference_input_guarded([&] {
    auto edit = request->request.image_edit;
    edit.invert_mask = enable != 0;
    edit.validate();
    request->request.image_edit = std::move(edit);
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_outpaint_blend_overlap(
    slopfab_request* request, int32_t blend_overlap) {
  if (!request || !request->request.image_edit.invert_mask)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "blend overlap requires an outpainting edit");
  return reference_input_guarded([&] {
    auto edit = request->request.image_edit;
    edit.blend_overlap = blend_overlap;
    edit.validate();
    request->request.image_edit = std::move(edit);
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_outpaint_langevin_steps(
    slopfab_request* request, int32_t steps) {
  if (!request || !request->request.image_edit.invert_mask)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "Langevin steps require an outpainting edit");
  return reference_input_guarded([&] {
    auto edit = request->request.image_edit;
    edit.langevin_steps = steps;
    edit.validate();
    request->request.image_edit = std::move(edit);
  });
}

SLOPFAB_C_API slopfab_request* SLOPFAB_CALL slopfab_request_create(void) {
  try {
    auto* request = new slopfab_request();
    // The library default is an MP4 path, which a C-API caller never uses:
    // `on_samples` takes the pixels and nothing is written. Cleared so that a
    // future code path which does consult it cannot quietly write video.mp4
    // into whatever the host's working directory happens to be.
    request->request.out_path.clear();
    request->request.raw_output = true;
    return request;
  } catch (...) {
    g_last_error = "out of memory allocating a request";
    return nullptr;
  }
}

SLOPFAB_C_API void SLOPFAB_CALL slopfab_request_destroy(slopfab_request* request) {
  delete request;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_prompt(slopfab_request* request,
                                                          const char* utf8) {
  if (request == nullptr || utf8 == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_prompt: null argument");
  }
  return guarded([&] {
    request->request.prompt = utf8;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_prompt_file(slopfab_request* request,
                                                               const char* path) {
  if (request == nullptr || path == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_prompt_file: null argument");
  }
  return guarded([&] {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      return fail(SLOPFAB_ERR_NOT_FOUND, std::string("cannot read prompt file '") + path + "'");
    }
    std::ostringstream contents;
    contents << in.rdbuf();
    std::string text = contents.str();
    // The same normalisation `slopfab generate --prompt-file` applies, so a
    // file that works on the CLI conditions identically here: a UTF-8 BOM,
    // CRLF line endings and surrounding blank space are all things an editor
    // adds and no prompt wants in its token stream.
    if (text.rfind("\xEF\xBB\xBF", 0) == 0)
      text.erase(0, 3);
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    const size_t first = text.find_first_not_of(" \t\n");
    if (first == std::string::npos) {
      return fail(SLOPFAB_ERR_INVALID_REQUEST,
                  std::string("prompt file '") + path + "' has no prompt in it");
    }
    const size_t last = text.find_last_not_of(" \t\n");
    request->request.prompt = text.substr(first, last - first + 1);
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_aspect(slopfab_request* request, int32_t width,
                                                          int32_t height) {
  if (request == nullptr || width <= 0 || height <= 0) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_aspect: needs positive extents");
  }
  request->request.aspect_w = width;
  request->request.aspect_h = height;
  request->request.canvas_width = 0;
  request->request.canvas_height = 0;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_resolution(slopfab_request* request,
                                                              int32_t width, int32_t height) {
  if (request == nullptr || width <= 0 || height <= 0) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "slopfab_request_set_resolution: needs positive extents");
  }
  request->request.canvas_width = width;
  request->request.canvas_height = height;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_frames(slopfab_request* request,
                                                          int32_t frames) {
  if (request == nullptr || frames <= 0) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_frames: needs a positive count");
  }
  request->request.num_frames = frames;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_still_image(slopfab_request* request,
                                                               int32_t enable) {
  if (request == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_still_image: null request");
  }
  request->request.still_image = enable != 0;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_audio_steps(slopfab_request* request,
                                                               int32_t steps) {
  if (request == nullptr || (steps != 0 && (steps < 1 || steps > 1000000)))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "slopfab_request_set_audio_steps: expected zero or updates in [1,1000000]");
  if (steps == 0)
    request->request.sampling.audio_steps.reset();
  else
    request->request.sampling.audio_steps = steps;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_steps(slopfab_request* request, int32_t steps) {
  if (request == nullptr || steps < 1) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "slopfab_request_set_steps: expected a positive step count");
  }
  return guarded([&] {
    request->request.num_inference_steps = steps;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_audio_refinement(
    slopfab_request* request, int32_t steps, float strength, int32_t downsample) {
  if (!request || steps < 0 || steps > 64 ||
      (steps && (!(strength > 0 && strength <= 1) || downsample < 1)))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "audio refinement expects zero or 1..64 steps, strength in (0,1] and downsample >= 1");
  auto& options = request->options;
  options.audio_refine_steps = steps;
  options.audio_refine_strength = steps ? strength : 0.08f;
  options.audio_refine_downsample = steps ? downsample : 1;
  if (!steps)
    request->request.audio_refine_transformer_path.clear();
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_seed(slopfab_request* request, uint64_t seed) {
  if (request == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_seed: null request");
  }
  request->request.seed = seed;
  request->seed_explicit = true;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_model_path(slopfab_request* request,
                                                              int32_t which, const char* path) {
  if (request == nullptr || path == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_model_path: null argument");
  }
  return guarded([&] {
    switch (which) {
    case SLOPFAB_MODEL_TRANSFORMER:
      request->request.transformer_path = path;
      break;
    case SLOPFAB_MODEL_TEXT_ENCODER:
      request->request.text_encoder_path = path;
      break;
    case SLOPFAB_MODEL_TOKENIZER:
      request->request.tokenizer_path = path;
      break;
    case SLOPFAB_MODEL_VIDEO_VAE:
      request->request.video_vae_path = path;
      break;
    case SLOPFAB_MODEL_AUDIO_VAE:
      request->request.audio_vae_path = path;
      break;
    case SLOPFAB_MODEL_AUDIO_REFINE_TRANSFORMER:
      request->request.audio_refine_transformer_path = path;
      break;
    case SLOPFAB_MODEL_VIDEO_DECODER:
      request->request.video_decoder_path = path;
      break;
    default:
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                  "slopfab_request_set_model_path: unknown model id " + std::to_string(which));
    }
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_latent_upscaler(slopfab_request* request,
                                                                   const char* path, float scale,
                                                                   int32_t temporal_chunking) {
  if (!request || !path || (temporal_chunking != 0 && temporal_chunking != 1))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_latent_upscaler: invalid arguments");
  return guarded([&] {
    slopfab::LatentUpscaleOptions options{scale, temporal_chunking != 0};
    try {
      slopfab::validate_latent_upscale_options(options);
    } catch (const std::invalid_argument& e) {
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, e.what());
    }
    request->options.latent_upscale_model_path = path;
    request->options.latent_upscale = options;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_upscaler(slopfab_request* request,
                                                            int32_t method, const char* path,
                                                            int32_t tile_size, int32_t tile_pad,
                                                            int32_t pre_pad) {
  if (!request || !path)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_upscaler: null argument");
  return guarded([&] {
    const auto selected = static_cast<slopfab::UpscaleMethod>(method);
    try {
      slopfab::validate_upscale_options({tile_size, tile_pad, pre_pad}, selected);
    } catch (const std::invalid_argument& e) {
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, e.what());
    }
    request->options.upscale_model_path = path;
    request->options.upscale_method = selected;
    request->options.upscale = {tile_size, tile_pad, pre_pad};
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_prompt_embedding_path(slopfab_request* request,
                                                                         const char* path) {
  if (request == nullptr || path == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "slopfab_request_set_prompt_embedding_path: null argument");
  }
  return guarded([&] {
    request->options.prompt_embedding_path = path;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_remake(slopfab_request* request, const char* mode) {
  if (!request || !mode)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_remake: null request or mode");
  return guarded([&] {
    const std::string value(mode);
    if (!value.empty() && value != "swap" && value != "edit")
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_remake: mode must be swap or edit");
    request->request.remake_mode = value;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_remake_pins(
    slopfab_request* request, const int32_t* frames, size_t count, float keyframe_until) {
  if (!request || count > 4 || (count && !frames) || !std::isfinite(keyframe_until) ||
      keyframe_until < 0 || keyframe_until > 1)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_remake_pins: invalid arguments");
  return guarded([&] {
    std::vector<int> pins;
    for (size_t i = 0; i < count; ++i) {
      if (frames[i] < 0)
        return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_remake_pins: negative frame");
      pins.push_back(frames[i]);
    }
    request->request.remake_pins = std::move(pins);
    request->request.remake_keyframe_until = keyframe_until;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_regenerate_2k(
    slopfab_request* request, const char* mode, const char* silence_path, const char* upsampler_path) {
  if (!request || !mode)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_regenerate_2k: null request or mode");
  return guarded([&] {
    slopfab::RegenerateSettings next{mode, silence_path ? silence_path : "", upsampler_path ? upsampler_path : ""};
    if (!next.mode.empty()) {
      (void)slopfab::regenerate_steps(next.mode);
      if (next.silence_path.empty() || (next.mode != "hf8" && next.upsampler_path.empty()))
        return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_regenerate_2k: silence and up3/up4 upsampler paths required");
    } else {
      next = {};
    }
    request->request.regenerate = std::move(next);
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_animate(slopfab_request* request, int32_t enable,
                                                           int32_t preserve_driving_audio) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_animate: null request");
  request->request.animate = enable != 0;
  request->request.preserve_driving_audio = enable != 0 && preserve_driving_audio != 0;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_add_lora(slopfab_request* request, const char* path,
                                                        float strength) {
  if (!request || !path || !*path || !std::isfinite(strength))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "LoRA needs a request, nonempty path and finite strength");
  return guarded([&] {
    request->request.loras.push_back({path, strength});
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_loras(slopfab_request* request) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "clear_loras: null request");
  return guarded([&] {
    request->request.loras.clear();
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_schedule(slopfab_request* request,
                                                            int32_t schedule) {
  if (!request ||
      (schedule != SLOPFAB_SCHEDULE_DEFAULT && schedule != SLOPFAB_SCHEDULE_TAOMATE_3STEP &&
       schedule != SLOPFAB_SCHEDULE_DMAD_4STEP && schedule != SLOPFAB_SCHEDULE_BETA))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "unknown denoising schedule or null request");
  return guarded([&] {
    request->request.schedule =
        schedule == SLOPFAB_SCHEDULE_DEFAULT      ? slopfab::sampler::ScheduleKind::kDefault
        : schedule == SLOPFAB_SCHEDULE_DMAD_4STEP ? slopfab::sampler::ScheduleKind::kDmad4Step
        : schedule == SLOPFAB_SCHEDULE_BETA       ? slopfab::sampler::ScheduleKind::kBeta
                                                  : slopfab::sampler::ScheduleKind::kTaoMate3Step;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_sampling_settings(slopfab_request* request,
                                                                     const char* json) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "sampling settings: null request");
  return guarded([&] {
    try {
      auto settings = json ? slopfab::parse_sampling_settings(json) : slopfab::SamplingSettings{};
      request->request.sampling = std::move(settings);
    } catch (const std::exception& e) {
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, e.what());
    }
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_conditioning_settings(slopfab_request* request,
                                                                         const char* json) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "conditioning settings: null request");
  return guarded([&] {
    try {
      auto settings =
          json ? slopfab::parse_conditioning_settings(json) : slopfab::ConditioningSettings{};
      request->request.conditioning = std::move(settings);
    } catch (const std::exception& e) {
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, e.what());
    }
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_reference_cache(slopfab_request* request,
                                                                   int32_t enabled) {
  if (!request || (enabled != 0 && enabled != 1))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "reference cache requires a request and 0 or 1");
  request->options.reference_cache = enabled != 0;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_motion_cache(
    slopfab_request* request, int32_t enabled, float reuse_threshold, float motion_strength,
    int32_t warmup_steps, int32_t max_consecutive_skips, float start_percent, float end_percent,
    int32_t subsample_factor, int32_t verbose) {
  if (!request || (enabled != 0 && enabled != 1) || (verbose != 0 && verbose != 1))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "MotionCache: null request or invalid boolean");
  return guarded([&] {
    slopfab::dit::MotionCacheConfig config;
    config.enabled = enabled != 0;
    config.reuse_threshold = reuse_threshold;
    config.motion_strength = motion_strength;
    config.warmup_steps = warmup_steps;
    config.max_consecutive_skips = max_consecutive_skips;
    config.start_percent = start_percent;
    config.end_percent = end_percent;
    config.subsample_factor = subsample_factor;
    config.verbose = verbose != 0;
    try {
      config.validate();
    } catch (const std::invalid_argument& e) {
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, e.what());
    }
    request->request.motion_cache = config;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_add_refmod(slopfab_request* request,
                                                          const char* path, float strength,
                                                          int32_t copies) {
  if (!request || !path || !*path || !std::isfinite(strength) || strength < 0 || strength > 1 ||
      copies < 1 || copies > 10)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "refmod needs a request, path, strength 0..1 and copies 1..10");
  return guarded([&] {
    auto refs = request->request.refmods;
    const auto bundle = slopfab::RefModBundle::load(path);
    for (const auto& mod : bundle.members)
      refs.push_back({mod, strength, copies});
    slopfab::validate_refmods(refs);
    request->request.refmods.swap(refs);
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_save_latents(slopfab_request* request,
                                                                const char* path) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "save latents: null request");
  return guarded([&] {
    request->options.save_latents_path = path ? path : "";
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_retain_latents(slopfab_request* request,
                                                                  int32_t enable) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "retain latents: null request");
  return guarded([&] {
    request->options.on_latents = enable ? &latents_hook : nullptr;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_continuation_file(slopfab_request* request,
                                                                     const char* path,
                                                                     int32_t overlap_frames) {
  if (!request || !path || !*path || overlap_frames < 5 || overlap_frames % 17 != 5)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "continuation needs a request, archive path and 17*k+5 overlap >=5");
  return guarded([&] {
    auto clip = slopfab::LatentClip::load(path);
    try {
      (void)slopfab::plan_continuation(*clip, overlap_frames, 17);
    } catch (const std::exception& e) {
      return fail(SLOPFAB_ERR_INVALID_REQUEST, e.what());
    }
    request->request.continuation = std::move(clip);
    request->request.continuation_overlap_frames = overlap_frames;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_continuation_generation(
    slopfab_request* request, const slopfab_generation* source, int32_t overlap_frames) {
  if (!request || !source || overlap_frames < 5 || overlap_frames % 17 != 5)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "continuation needs a request, source generation and 17*k+5 overlap >=5");
  const int terminal = report_terminal_status(source);
  if (terminal != SLOPFAB_OK)
    return terminal;
  return guarded([&] {
    if (!source->latents)
      return fail(SLOPFAB_ERR_INVALID_REQUEST,
                  "enable latent retention before starting the source generation");
    try {
      (void)slopfab::plan_continuation(*source->latents, overlap_frames, 17);
    } catch (const std::exception& e) {
      return fail(SLOPFAB_ERR_INVALID_REQUEST, e.what());
    }
    request->request.continuation = source->latents;
    request->request.continuation_overlap_frames = overlap_frames;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL
slopfab_request_set_continuation_lock_overlap(slopfab_request* request, int32_t enable) {
  if (!request || (enable != 0 && enable != 1))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "lock overlap: expected a request and enable 0 or 1");
  request->request.continuation_lock_overlap = enable != 0;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_continuation_regenerate_frames(
    slopfab_request* request, int32_t frames) {
  if (!request || frames < 0 || frames % 17 != 0)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "regenerated overlap must be a nonnegative multiple of 17");
  request->request.continuation_regenerate_frames = frames;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_keystone_file(
    slopfab_request* request, const char* path, int32_t capstone, int32_t lock_after_steps) {
  if (!request || !path || !*path || (capstone != 0 && capstone != 1) || lock_after_steps < 0)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "keystone needs a request, archive, capstone 0/1 and nonnegative lock delay");
  return guarded([&] {
    return attach_keystone(request, slopfab::LatentClip::load(path), capstone, lock_after_steps);
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_keystone_generation(
    slopfab_request* request, const slopfab_generation* source,
    int32_t capstone, int32_t lock_after_steps) {
  if (!request || !source || (capstone != 0 && capstone != 1) || lock_after_steps < 0)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "keystone needs a request, generation, capstone 0/1 and nonnegative lock delay");
  const int terminal = report_terminal_status(source);
  if (terminal != SLOPFAB_OK)
    return terminal;
  return guarded([&] {
    if (!source->latents)
      return fail(SLOPFAB_ERR_INVALID_REQUEST, "enable latent retention before generating the keystone source");
    return attach_keystone(request, source->latents, capstone, lock_after_steps);
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_keystone(slopfab_request* request) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "clear keystone: null request");
  request->request.keystone = {};
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_context_noise(
    slopfab_request* request, float strength, int32_t ease, int32_t skip_first) {
  if (!request || !std::isfinite(strength) || strength < 0 || strength > 1 ||
      (ease != 0 && ease != 1) || (skip_first != 0 && skip_first != 1))
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "context noise needs strength in [0,1] and flags 0/1");
  request->request.context_noise = {strength, ease != 0, skip_first != 0};
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_start_anchor(slopfab_request* request,
                                                            const char* path) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "opening anchor: null request");
  return guarded([&] {
    request->request.start_anchor_path = path ? path : "";
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_end_anchor(slopfab_request* request,
                                                          const char* path) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "ending anchor: null request");
  return guarded([&] {
    request->request.end_anchor_path = path ? path : "";
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_continuation_source_init(
    slopfab_request* request, int32_t enable, float noise_strength) {
  if (!request || (enable != 0 && enable != 1) || !std::isfinite(noise_strength) ||
      noise_strength <= 0 || noise_strength > 1)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "source init: expected enable 0/1 and noise strength in (0,1]");
  request->request.continuation_source_noise = enable ? noise_strength : 0;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_end_anchor_file(
    slopfab_request* request, const char* path, int32_t context_frames) {
  if (!request || !path || !*path || context_frames < 5 || context_frames % 17 != 5)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "latent ending anchor needs a request, archive path and 17*k+5 context >=5");
  return guarded([&] {
    return attach_end_anchor(request, slopfab::LatentClip::load(path), context_frames);
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_end_anchor_generation(
    slopfab_request* request, const slopfab_generation* source, int32_t context_frames) {
  if (!request || !source || context_frames < 5 || context_frames % 17 != 5)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "latent ending anchor needs a request, source generation and 17*k+5 context >=5");
  const int terminal = report_terminal_status(source);
  if (terminal != SLOPFAB_OK)
    return terminal;
  return guarded([&] {
    if (!source->latents)
      return fail(SLOPFAB_ERR_INVALID_REQUEST,
                  "enable latent retention before starting the ending generation");
    return attach_end_anchor(request, source->latents, context_frames);
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_end_anchor_latents(slopfab_request* request) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "clear latent ending anchor: null request");
  request->request.end_anchor_latents.reset();
  request->request.end_anchor_context_frames = 22;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_continuation(slopfab_request* request) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "clear continuation: null request");
  return guarded([&] {
    request->request.continuation.reset();
    request->request.continuation_lock_overlap = false;
    request->request.continuation_regenerate_frames = 0;
    request->request.continuation_source_noise = 0;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_video_transition(slopfab_request* request,
                                                                    int32_t mode) {
  if (!request || mode < 0 || mode > 2)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "video transition requires a request and mode 0, 1 or 2");
  request->request.video_transition = mode;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_generation_save_latents(const slopfab_generation* generation,
                                                               const char* path) {
  if (!generation || !path || !*path)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "save latents needs a generation and path");
  const int terminal = report_terminal_status(generation);
  if (terminal != SLOPFAB_OK)
    return terminal;
  return guarded([&] {
    if (!generation->latents)
      return fail(SLOPFAB_ERR_INVALID_REQUEST,
                  "enable latent retention before starting the generation");
    generation->latents->save(path);
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_clear_refmods(slopfab_request* request) {
  if (!request)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "clear_refmods: null request");
  return guarded([&] {
    request->request.refmods.clear();
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_add_reference_image(slopfab_request* request,
                                                                   const char* path) {
  if (request == nullptr || path == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_add_reference_image: null argument");
  }
  return guarded([&] {
    const bool image_model = slopfab::request_model_family(request->request) == "h3_image";
    if (request->request.reference_image_paths.size() >= (image_model ? 16u : 9u)) {
      return fail(SLOPFAB_ERR_INVALID_REQUEST, image_model
          ? "MiniMax-H3-Image accepts at most 16 reference images"
          : "MiniMax-H3 Ref2VA accepts at most 9 reference images");
    }
    if (!image_model && request->request.reference_image_paths.size() + request->request.reference_media.size() >=
        12) {
      return fail(SLOPFAB_ERR_INVALID_REQUEST,
                  "MiniMax-H3 Ref2VA accepts at most 12 references in total");
    }
    request->request.reference_image_paths.emplace_back(path);
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_attention(slopfab_request* request,
                                                             const char* mode) {
  if (request == nullptr || mode == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_attention: null argument");
  }
  // Guarded because the failure message quotes the caller's string, so the
  // reporting path allocates.
  return guarded([&] {
    const std::string name = mode;
    if (!slopfab::parse_attention_mode(name, &request->options.attention_mode)) {
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                  "unknown attention mode '" + name +
                      "'; expected none, flash2, sage2, sol, sol-experimental, exact or veda");
    }
    request->attention_explicit = true;
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_inference_backend(slopfab_request* request,
                                                                     int32_t backend) {
  if (request == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "slopfab_request_set_inference_backend: null request");
  }
  switch (backend) {
  case SLOPFAB_INFERENCE_CUDA:
    request->options.inference_backend = slopfab::DeviceBackend::kCuda;
    return SLOPFAB_OK;
  case SLOPFAB_INFERENCE_VULKAN:
    request->options.inference_backend = slopfab::DeviceBackend::kVulkan;
    return SLOPFAB_OK;
  default:
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "slopfab_request_set_inference_backend: unknown backend " +
                    std::to_string(backend));
  }
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_veda(slopfab_request* request,
                                                        const char* predictor_path,
                                                        const char* generated_sparsity) {
  if (!request || !predictor_path)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_veda: null request or predictor path");
  return guarded([&] {
    auto options = request->options.veda;
    options.predictor_path = predictor_path;
    options.generated_sparsity = generated_sparsity ? generated_sparsity : "trained";
    if (options.generated_sparsity != "trained") {
      try {
        (void)slopfab::dit::parse_veda_budget(options.generated_sparsity);
      } catch (const std::exception& e) {
        return fail(SLOPFAB_ERR_INVALID_ARGUMENT, e.what());
      }
    }
    request->options.veda = std::move(options);
    return SLOPFAB_OK;
  });
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_vulkan_arithmetic(slopfab_request* request,
                                                                     int32_t policy) {
  if (request == nullptr)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_vulkan_arithmetic: null request");
  if (policy != SLOPFAB_VULKAN_ARITHMETIC_EXACT && policy != SLOPFAB_VULKAN_ARITHMETIC_PORTABLE)
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "set_vulkan_arithmetic: unknown policy");
  request->options.vulkan_portable_arithmetic = policy == SLOPFAB_VULKAN_ARITHMETIC_PORTABLE;
  g_last_error.clear();
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_synthetic_latents(slopfab_request* request,
                                                                     int32_t enable) {
  if (request == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT,
                "slopfab_request_set_synthetic_latents: null request");
  }
  request->options.source =
      enable != 0 ? slopfab::LatentSource::kSyntheticNoise : slopfab::LatentSource::kDenoise;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_verbose(slopfab_request* request,
                                                           int32_t enable) {
  if (request == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_verbose: null request");
  }
  request->options.verbose = enable != 0;
  return SLOPFAB_OK;
}

SLOPFAB_C_API int SLOPFAB_CALL slopfab_request_set_reuse_models(slopfab_request* request,
                                                                int32_t enable) {
  if (request == nullptr) {
    return fail(SLOPFAB_ERR_INVALID_ARGUMENT, "slopfab_request_set_reuse_models: null request");
  }
  request->options.reuse_models = enable != 0;
  return SLOPFAB_OK;
}
}
