#include "slopfab/pipeline.h"
#include "slopfab/remake.h"
#include "slopfab/model_profile.h"
#include "slopfab/ph3_image.h"
#include "slopfab/h3_image.h"
#include "slopfab/krea.h"
#include "slopfab/ideogram.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sstream>
#include <system_error>

#include "slopfab/sampler/scheduler.h"
#include "slopfab/reference_conditioning.h"
#include "sampling_plan.h"

namespace slopfab {
namespace {

// The video decoder consumes 7-token temporal windows (`tokens_chunk_size` 5 +
// `token_overlap` 2), so a latent shorter than that cannot be decoded at all.
// `F = 5k + 2` for `17k + 5` pixel frames, so `F >= 7` means `k >= 1` means at
// least 22 pixel frames.
constexpr int kMinLatentFrames = 7;
constexpr int kMinFrames = 22;

void append_media_identity(std::string& key, const GenerateRequest& request) {
  key += ":remake:" + request.remake_mode;
  key += ":regenerate:" + request.regenerate.mode;
  key += ":start-anchor:" + std::to_string(!request.start_anchor_path.empty());
  key += ":end-anchor:" + std::to_string(!request.end_anchor_path.empty());
  if (request.has_frame_anchors()) {
    const auto plan = resolve_plan(request);
    key += ":" + std::to_string(plan.canvas_width) + "x" + std::to_string(plan.canvas_height);
  }
  key += ":video-transition:" + std::to_string(request.video_transition);
  if (request.video_transition)
    key += ":" + std::to_string(request.canvas_width) + "x" +
           std::to_string(request.canvas_height) + ":" + std::to_string(request.aspect_w) + ":" +
           std::to_string(request.aspect_h);
  const auto settings = resolve_conditioning_settings(request);
  key += settings.cache_identity();
  if (settings.references_at_target_canvas) {
    LatentGeometry geometry;
    if (!request.transformer_path.empty() && std::filesystem::exists(request.transformer_path)) {
      SafeTensors checkpoint;
      checkpoint.open(request.transformer_path);
      geometry = read_model_geometry(checkpoint);
    }
    key += ":geometry:" + geometry.fingerprint();
    key += ":" + std::to_string(request.canvas_width) + "x" + std::to_string(request.canvas_height);
    key += ":aspect:" + std::to_string(request.aspect_w) + ":" + std::to_string(request.aspect_h);
    if (request.bridge && request.bridge->left && !request.has_explicit_canvas())
      key += ":bridge-canvas:" + std::to_string(request.bridge->left->width) + "x" +
             std::to_string(request.bridge->left->height);
    if (request.continuation && !request.has_explicit_canvas())
      key += ":continuation-canvas:" + std::to_string(request.continuation->width) + "x" +
             std::to_string(request.continuation->height);
    if (request.end_anchor_latents && !request.has_explicit_canvas())
      key += ":latent-ending-canvas:" + std::to_string(request.end_anchor_latents->width) + "x" +
             std::to_string(request.end_anchor_latents->height);
  }
  if (request.reference_media.empty())
    return;
  key.push_back('\0');
  const int frames =
      request.end_anchor_latents
          ? plan_latent_end_anchor(*request.end_anchor_latents, request.end_anchor_context_frames,
                                  request.num_frames, request.continuation.get(),
                                  request.continuation_overlap_frames).window_frames
      : request.bridge ? plan_bridge(*request.bridge, request.num_frames).window_frames
      : request.continuation
          ? plan_continuation(*request.continuation, request.continuation_overlap_frames,
                              request.num_frames, 0, request.continuation_regenerate_frames)
                .window_frames
          : (request.still_image ? 1 : dit::align_num_frames(request.num_frames));
  key += "decoded-media-preprocessing-v2:" + std::to_string(frames);
  key.push_back('\0');
  for (const auto& reference : request.reference_media) {
    if (!reference)
      throw std::invalid_argument("reference media: null reference");
    key += reference_media_identity(*reference);
  }
}

} // namespace

GeneratePlan resolve_plan(const GenerateRequest& request) {
  if ((request.music_compose_only || request.music_composition || request.music.editing()) &&
      !is_music_family(request_model_family(request)))
    throw std::invalid_argument("composition requires a music model");
  const auto& split = request.split;
  if (!split.step && (split.width || split.height || !split.transformer_path.empty() ||
                      !split.loras.empty() || split.upscaler_path != kDefaultLatentUpscaleModel))
    throw std::invalid_argument("split options require --split-step");
  if (split.step && (request_model_family(request) != "h3" || request.still_image ||
                     request.continuation || request.bridge || request.end_anchor_latents ||
                     request.has_frame_anchors() || request.video_transition || request.animate ||
                     !request.regenerate.mode.empty() || !request.remake_mode.empty()))
    throw std::invalid_argument("split steps require H3 video without timeline anchors, continuation, transitions, Animate, Remake or Regenerate");
  validate_remake_request(request);
  validate_regenerate_request(request);
  request.context_noise.validate();
  if (request.context_noise.strength > 0 &&
      (request_model_family(request) != "h3" || request.still_image || request.bridge ||
       request.end_anchor_latents || request.has_frame_anchors() || request.video_transition ||
       request.animate || request.image_edit.image || request.continuation_source_noise > 0 ||
       request.cache_threshold > 0 || request.skip_every > 0 || request.block_cache_span > 0 ||
       request.motion_cache.active()))
    throw std::invalid_argument("context noise requires H3 video without ending anchors, source initialization, edits, transitions or approximate caches");
  if (!request.clip_projection_path.empty()) {
    if (request_model_family(request) != "h3")
      throw std::invalid_argument("ClipProj is supported only for MiniMax H3");
    if (request.remake_mode.empty() && (!request.conditioning_image_paths().empty() || !request.reference_media.empty() || request.image_edit.invert_mask))
      throw std::invalid_argument("ClipProj currently supports text-only H3 conditioning; use the 32B encoder for image/video references");
  }
  if (request.keystone.source) {
    validate_keystone(request.keystone);
    if (request_model_family(request) != "h3" || request.still_image || request.bridge ||
        request.end_anchor_latents || request.has_frame_anchors() || request.video_transition ||
        request.animate || request.image_edit.image || request.continuation_source_noise > 0 ||
        request.cache_threshold > 0 || request.skip_every > 0 || request.block_cache_span > 0 ||
        request.motion_cache.active())
      throw std::invalid_argument("keystone requires H3 video without other ending anchors, source initialization, edits, transitions or approximate caches");
  }
  if (!std::isfinite(request.continuation_source_noise) || request.continuation_source_noise < 0 ||
      request.continuation_source_noise > 1)
    throw std::invalid_argument("continuation source noise must be 0 (off) or in (0,1]");
  if (request.continuation_source_noise > 0 &&
      (!request.continuation || request_model_family(request) != "h3" || request.still_image ||
       request.bridge || request.video_transition || request.animate || request.image_edit.image ||
       request.cache_threshold > 0 || request.skip_every > 0 || request.block_cache_span > 0 ||
       request.motion_cache.active()))
    throw std::invalid_argument("source initialization requires H3 continuation without edits, transitions or approximate caches");
  if (request.end_anchor_latents &&
      (request_model_family(request) != "h3" || request.still_image || request.bridge ||
       request.video_transition || request.animate || request.image_edit.image ||
       request.has_frame_anchors() || request.cache_threshold > 0 || request.skip_every > 0 ||
       request.block_cache_span > 0 || request.motion_cache.active()))
    throw std::invalid_argument(
        "latent ending anchor requires H3 video without image anchors, bridges, transitions, edits or approximate caches");
  if (request.has_frame_anchors() &&
      (request_model_family(request) != "h3" || request.still_image || request.bridge ||
       request.video_transition || request.animate || request.image_edit.image))
    throw std::invalid_argument(
        "frame anchors require H3 video generation or continuation without bridge, transitions or edits");
  if (!request.start_anchor_path.empty() && request.continuation)
    throw std::invalid_argument("opening anchor cannot be combined with a continuation source");
  if (slopfab::is_music_family(request_model_family(request))) return resolve_music_plan(request);
  if (request_model_family(request) == "h3_image")
    return resolve_h3_image_plan(request);
  if (request_model_family(request) == "ph3_image")
    return resolve_ph3_image_plan(request);
  if (request_model_family(request) == "moss")
    return resolve_moss_plan(request);
  if (request_model_family(request) == "ideogram4.6")
    return resolve_ideogram_plan(request);
  if (request_model_family(request) == "krea2")
    return resolve_krea_plan(request);
  if (request_model_family(request) == "fibo2")
    return resolve_fibo_plan(request);
  if (request.bridge &&
      (request.continuation || request.continuation_lock_overlap || request.video_transition ||
       request.still_image || request.animate || request.image_edit.image ||
       request.cache_threshold > 0 || request.skip_every > 0 || request.block_cache_span > 0 ||
       request.motion_cache.active()))
    throw std::invalid_argument(
        "latent bridge requires video generation without continuation, transitions, edits or approximate caches");
  request.image_edit.validate();
  if (request.image_edit.image &&
      (!request.still_image || request.continuation || request.video_transition || request.animate))
    throw std::invalid_argument(
        "image editing requires still-image mode without continuation or animation");
  request.motion_cache.validate();
  if (request.motion_cache.active() &&
      (request.cache_threshold > 0 || request.skip_every > 0 || request.block_cache_span > 0 ||
       request.schedule != sampler::ScheduleKind::kDefault))
    throw std::invalid_argument("MotionCache requires the default schedule without other caches");
  if (request.continuation_lock_overlap && !request.continuation)
    throw std::invalid_argument("lock-overlap requires a continuation source");
  if (request.continuation_regenerate_frames &&
      (!request.continuation || !request.continuation_lock_overlap || request.end_anchor_latents ||
       request.continuation_source_noise > 0 || request.video_transition || request.bridge))
    throw std::invalid_argument("regenerating overlap requires locked continuation without source initialization, bridges or ending anchors");
  if (request.continuation_lock_overlap &&
      (request.cache_threshold > 0 || request.skip_every > 0 || request.block_cache_span > 0 ||
       request.motion_cache.active()))
    throw std::invalid_argument("locked continuation overlap does not support approximate caches");
  if (request.continuation && request.still_image)
    throw std::invalid_argument("continuation is unavailable in still-image mode");
  validate_refmods(request.refmods);
  validate_reference_media(request.reference_image_paths.size(), request.reference_media);
  GeneratePlan plan;
  if (request.bridge)
    plan.bridge = plan_bridge(*request.bridge, request.num_frames);
  if (!request.transformer_path.empty() && std::filesystem::exists(request.transformer_path)) {
    SafeTensors checkpoint;
    checkpoint.open(request.transformer_path);
    plan.checkpoint_available = true;
    plan.model = dit::resolve_model_descriptor(checkpoint);
    plan.geometry = read_model_geometry(checkpoint);
    require_h3_latent_geometry(plan.geometry);
    const bool fl2va = plan.model.compatibility_architecture == dit::TransformerArchitecture::kPrunedTable &&
                       !plan.model.compressed_attention;
    if ((request.has_references() && !plan.model.supports_references && request.remake_mode.empty()) ||
        ((request.continuation || request.bridge || request.end_anchor_latents || request.has_frame_anchors()) &&
         !plan.model.supports_references && !fl2va))
      throw std::invalid_argument("selected model does not support reference conditioning");
    if (plan.model.compressed_attention && plan.model.pdd_steps == 1 &&
        (request.has_references() || request.continuation || request.bridge ||
         request.end_anchor_latents || request.has_frame_anchors() || request.image_edit.invert_mask))
      throw std::invalid_argument(
          "compressed attention currently supports unconditioned media layouts only");
  }
  plan.conditioning = resolve_conditioning_settings(request);
  validate_conditioning_request(request, plan.conditioning);
  if (request.motion_cache.active() &&
      (!plan.conditioning.allow_caches || plan.conditioning.video_first ||
       plan.conditioning.pin_target_audio || plan.model.compressed_attention))
    throw std::invalid_argument(
        "MotionCache is incompatible with the resolved conditioning or attention contract");
  if (!request.reference_media.empty() && request.reference_image_paths.empty()) {
    bool has_video = bool(request.continuation) || bool(request.bridge) ||
                     bool(request.end_anchor_latents) || request.has_frame_anchors();
    for (const auto& media : request.reference_media)
      has_video |= media->is_video();
    for (const auto& ref : request.refmods)
      has_video |= ref.enabled() && ref.mod->geometry().kind != dit::ReferenceKind::kAudio;
    if (!has_video)
      throw std::invalid_argument("reference audio requires an image or video reference");
  }
  if (request.reference_image_paths.size() > 9) {
    throw std::runtime_error("MiniMax-H3 Ref2VA accepts at most 9 reference images, got " +
                             std::to_string(request.reference_image_paths.size()));
  }
  if (request.image_edit.image) {
    const int multiple = plan.geometry.canvas_multiple;
    plan.canvas_width = (request.image_edit.image->width + multiple - 1) / multiple * multiple;
    plan.canvas_height = (request.image_edit.image->height + multiple - 1) / multiple * multiple;
    if ((request.canvas_width && request.canvas_width != plan.canvas_width) ||
        (request.canvas_height && request.canvas_height != plan.canvas_height))
      throw std::invalid_argument(
          "image edit resolution must match the source padded to H3 alignment");
  } else if (request.has_explicit_canvas()) {
    dit::validate_canvas_size(request.canvas_height, request.canvas_width, plan.geometry);
    plan.canvas_height = request.canvas_height;
    plan.canvas_width = request.canvas_width;
  } else if (!request.regenerate.mode.empty()) {
    plan.canvas_height = 1440;
    plan.canvas_width = 2560;
  } else if (request.end_anchor_latents) {
    plan.canvas_height = request.end_anchor_latents->height;
    plan.canvas_width = request.end_anchor_latents->width;
  } else if (request.bridge) {
    plan.canvas_height = request.bridge->left->height;
    plan.canvas_width = request.bridge->left->width;
  } else if (request.continuation) {
    plan.canvas_height = request.continuation->height;
    plan.canvas_width = request.continuation->width;
  } else if (plan.conditioning.canvas_from_reference_video) {
    const auto& frame = request.reference_media.front()->frames().front()->image;
    const int multiple = plan.geometry.canvas_multiple;
    const int short_edge =
        std::max(multiple, std::min(frame.width, frame.height) / multiple * multiple);
    dit::resolve_canvas_size(frame.width, frame.height, &plan.canvas_height, &plan.canvas_width,
                             short_edge, INT32_MAX, plan.geometry);
  } else {
    dit::resolve_canvas_size(static_cast<double>(request.aspect_w),
                             static_cast<double>(request.aspect_h), &plan.canvas_height,
                             &plan.canvas_width, 768, plan.geometry.trained_max_pixels,
                             plan.geometry);
  }

  dit::validate_canvas_size(plan.canvas_height, plan.canvas_width, plan.geometry);

  if (request.end_anchor_latents) {
    if (plan.canvas_width != request.end_anchor_latents->width ||
        plan.canvas_height != request.end_anchor_latents->height)
      throw std::invalid_argument("ending anchor canvas must match the saved latents");
    plan.latent_end_anchor = plan_latent_end_anchor(
        *request.end_anchor_latents, request.end_anchor_context_frames, request.num_frames,
        request.continuation.get(), request.continuation_overlap_frames);
    plan.aligned_frames = plan.latent_end_anchor.output_frames;
    plan.sampling_frames = plan.latent_end_anchor.window_frames;
    plan.duration_seconds = double(plan.aligned_frames) / plan.geometry.fps;
  } else if (request.bridge) {
    if (plan.canvas_width != request.bridge->left->width ||
        plan.canvas_height != request.bridge->left->height)
      throw std::invalid_argument("bridge canvas must match the saved latents");
    plan.aligned_frames = plan.bridge.output_frames;
    plan.sampling_frames = plan.bridge.window_frames;
    plan.duration_seconds = double(plan.aligned_frames) / plan.geometry.fps;
  } else if (request.continuation) {
    if (plan.canvas_width != request.continuation->width ||
        plan.canvas_height != request.continuation->height)
      throw std::invalid_argument("continuation canvas must match the saved latents");
    plan.continuation = plan_continuation(*request.continuation,
        request.continuation_overlap_frames, request.num_frames, 0, request.continuation_regenerate_frames);
    if (request.keystone.source)
      (void)make_keystone_constraint(*request.continuation, plan.continuation, request.keystone);
    plan.aligned_frames = plan.continuation.output_frames;
    plan.sampling_frames = plan.continuation.window_frames;
    plan.duration_seconds = double(plan.aligned_frames) / plan.geometry.fps;
  } else if (request.still_image) {
    plan.aligned_frames = 1;
    plan.duration_seconds = 1.0 / plan.geometry.fps;
  } else {
    plan.aligned_frames = dit::align_num_frames(request.num_frames, plan.geometry);
    plan.duration_seconds = static_cast<double>(plan.aligned_frames) / plan.geometry.fps;

    // Checked here rather than in the decoder so the run fails in milliseconds
    // instead of after uploading 9 GB of VAE weights. The decoder does keep its
    // own guard — this one is about where the user finds out.
    if (dit::video_latent_num_frames(plan.aligned_frames, plan.geometry) < kMinLatentFrames) {
      throw std::runtime_error(
          "num_frames = " + std::to_string(request.num_frames) + " aligns to " +
          std::to_string(plan.aligned_frames) + " frames, which is " +
          std::to_string(dit::video_latent_num_frames(plan.aligned_frames, plan.geometry)) +
          " latent frames; the video decoder needs at least " + std::to_string(kMinLatentFrames) +
          ". Ask for at least 6 frames, which aligns up to " + std::to_string(kMinFrames) + ".");
    }
  }

  if (!request.continuation && !request.bridge && !request.end_anchor_latents)
    plan.sampling_frames = plan.aligned_frames;
  if (plan.conditioning.max_frames > 0 && plan.aligned_frames > plan.conditioning.max_frames)
    throw std::invalid_argument("aligned frame count exceeds conditioning max_frames");
  plan.layout.num_text = 0;            // filled in after tokenisation
  plan.layout.num_condition_video = 0; // t2va has no conditioning rows
  plan.layout.num_latent_frames =
      request.still_image ? 1 : dit::video_latent_num_frames(plan.sampling_frames, plan.geometry);
  plan.layout.latent_height = plan.canvas_height / plan.geometry.spatial_compression;
  plan.layout.latent_width = plan.canvas_width / plan.geometry.spatial_compression;
  plan.layout.num_audio_latents =
      request.end_anchor_latents ? plan.latent_end_anchor.window_audio_latents
      : request.bridge ? plan.bridge.window_audio_latents
      : request.continuation
          ? plan.continuation.window_audio_latents
          : (request.still_image
                 ? 0
                 : dit::audio_latents_for_frames(plan.sampling_frames, plan.geometry));
  plan.layout.num_audio_rows = plan.geometry.audio_channels * plan.layout.num_audio_latents;
  plan.layout.num_video_rows =
      plan.layout.num_latent_frames * plan.layout.rows_per_frame(plan.geometry);
  if (!request.start_anchor_path.empty()) {
    plan.layout.condition_audio_is_explicit = true;
    plan.layout.num_condition_video += start_anchor_geometry(plan.layout).video_rows();
  }
  if (!request.end_anchor_path.empty()) {
    plan.layout.condition_audio_is_explicit = true;
    plan.layout.num_condition_video += end_anchor_geometry(plan.layout).video_rows();
  }
  if (request.image_edit.invert_mask) {
    plan.layout.condition_audio_is_explicit = true;
    plan.layout.num_condition_video += outpaint_keyframe_geometry(request.image_edit).video_rows();
  }
  if (!request.remake_pins.empty()) {
    plan.layout.condition_audio_is_explicit = true;
    plan.layout.num_condition_video += int(request.remake_pins.size()) * plan.layout.rows_per_frame();
  }
  if (!request.reference_media.empty()) {
    plan.layout.condition_audio_is_explicit = true;
    for (size_t index = 0; index < request.reference_media.size(); ++index) {
      const auto& media = request.reference_media[index];
      const auto options =
          request.video_transition
              ? transition_reference_options(plan.canvas_width, plan.canvas_height,
                                             index == 0 ? -1 : 1)
              : plan.conditioning.reference_options(plan.canvas_width, plan.canvas_height);
      const auto geometry = reference_condition_plan(
                                *media, double(plan.sampling_frames) / plan.geometry.fps, options)
                                .geometry;
      plan.layout.num_condition_video += geometry.video_rows();
      plan.layout.num_condition_audio += geometry.audio_rows();
    }
  }

  for (const auto& ref : request.refmods) {
    if (!ref.enabled())
      continue;
    plan.layout.condition_audio_is_explicit = true;
    plan.layout.num_condition_video += ref.mod->geometry().video_rows() * ref.copies;
    plan.layout.num_condition_audio += ref.mod->geometry().audio_rows() * ref.copies;
  }

  if (request.end_anchor_latents) {
    const auto& end = plan.latent_end_anchor;
    plan.layout.condition_audio_is_explicit = true;
    plan.layout.num_condition_video +=
        (end.prefix_video_latents + end.suffix_video_latents) * plan.layout.rows_per_frame(plan.geometry);
    plan.layout.num_condition_audio +=
        plan.geometry.audio_channels * (end.prefix_audio_latents + end.suffix_audio_latents);
  } else if (request.continuation) {
    plan.layout.condition_audio_is_explicit = true;
    plan.layout.num_condition_video +=
        plan.continuation.held_video_latents * plan.layout.rows_per_frame(plan.geometry);
    plan.layout.num_condition_audio +=
        plan.geometry.audio_channels * plan.continuation.held_audio_latents;
  }

  if (request.bridge) {
    plan.layout.condition_audio_is_explicit = true;
    plan.layout.num_condition_video +=
        2 * plan.bridge.context_video_latents * plan.layout.rows_per_frame(plan.geometry);
    plan.layout.num_condition_audio +=
        plan.geometry.audio_channels *
        (plan.bridge.left_context_audio + plan.bridge.right_context_audio);
  }

  resolve_sampling_plan(request, plan);
  if (request.continuation && request.keystone.source && request.keystone.capstone &&
      size_t(request.keystone.capstone_lock_after_steps) >= plan.video_timesteps.size())
    throw std::invalid_argument("capstone lock delay must be smaller than the number of video updates");

  if (plan.video_timesteps.empty() || plan.audio_timesteps.empty()) {
    throw std::runtime_error("schedule collapsed to zero model evaluations");
  }
  if (split.step) {
    plan.split_evaluation = sampler::split_evaluation(
        split.step, plan.video_timesteps.size(), plan.audio_timesteps.size());
    if (split.upscaler_path.empty())
      throw std::invalid_argument("split steps require a latent upscaler checkpoint");
    if (plan.pi_h3_steps || plan.hyperflow || plan.model.compressed_attention ||
        plan.model.family != "h3" || plan.model.pdd_steps != 1)
      throw std::invalid_argument("split steps require an ordinary H3 base transformer");
    if (!split.transformer_path.empty() && std::filesystem::exists(split.transformer_path)) {
      SafeTensors draft;
      draft.open(split.transformer_path);
      const auto model = dit::resolve_model_descriptor(draft);
      require_h3_latent_geometry(read_model_geometry(draft));
      if (model.family != "h3" || model.compressed_attention || model.pdd_steps != 1 ||
          (model.compatibility_architecture != dit::TransformerArchitecture::kPrunedTable &&
           model.compatibility_architecture != dit::TransformerArchitecture::kRef2VAPrunedTable))
        throw std::invalid_argument("split transformer must be an H3 FL2VA or Ref2VA checkpoint");
      if (request.has_references())
        dit::require_ref2va_transformer(draft, 1);
    }
    for (const auto& spec : split.loras)
      if (spec.path.empty() || !std::isfinite(spec.strength))
        throw std::invalid_argument("split LoRA path must be nonempty and strength finite");

    int w = split.width, h = split.height;
    if (!w && !h)
      dit::resolve_canvas_size(plan.canvas_width, plan.canvas_height, &h, &w, 480, INT32_MAX,
                               plan.geometry);
    dit::validate_canvas_size(h, w, plan.geometry);
    LatentUpscaleOptions resize;
    resize.target_width = plan.canvas_width;
    resize.target_height = plan.canvas_height;
    latent_upscale_dimensions(h / 16, w / 16, resize);
    if (w == plan.canvas_width && h == plan.canvas_height)
      throw std::invalid_argument("split resolution must be smaller than the output resolution");
    auto& draft = plan.draft_layout;
    draft = plan.layout;
    draft.latent_height = h / 16;
    draft.latent_width = w / 16;
    draft.num_video_rows = draft.num_latent_frames * draft.rows_per_frame(plan.geometry);
  }

  return plan;
}

void append_file_identity(std::string& key, const std::string& path) {
  key.push_back('\0');
  key += path;
  key.push_back('\0');
  if (path.empty())
    return;

  std::error_code ec;
  const std::uintmax_t bytes = std::filesystem::file_size(path, ec);
  if (ec) {
    // Absent or unreadable. The path is already in the key, so this only has to
    // be distinguishable from any real (size, time) pair — and it must not
    // compare equal to the same path once the file exists.
    key += "missing";
    return;
  }
  key += std::to_string(static_cast<unsigned long long>(bytes));
  key.push_back('@');
  const std::filesystem::file_time_type mtime = std::filesystem::last_write_time(path, ec);
  if (ec) {
    key += "unknown";
    return;
  }
  key += std::to_string(static_cast<long long>(mtime.time_since_epoch().count()));
}

void append_file_content_identity(std::string& key, const std::string& path) {
  key.push_back('\0');
  key += path;
  key.push_back('\0');
  if (path.empty())
    return;

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    key += "unreadable";
    return;
  }
  // FNV-1a, 64-bit. Not a cryptographic hash and does not need to be: the
  // threat is an honest overwrite the filesystem failed to distinguish, not a
  // crafted collision. Read in chunks so a large reference costs no more
  // resident memory than the buffer.
  uint64_t hash = 14695981039346656037ULL;
  uint64_t bytes = 0;
  char buffer[64 * 1024];
  while (in.read(buffer, sizeof(buffer)) || in.gcount() > 0) {
    const std::streamsize got = in.gcount();
    bytes += static_cast<uint64_t>(got);
    for (std::streamsize i = 0; i < got; ++i) {
      hash ^= static_cast<unsigned char>(buffer[i]);
      hash *= 1099511628211ULL;
    }
  }
  // The length goes in alongside the hash so a collision has to match both.
  key += std::to_string(static_cast<unsigned long long>(bytes));
  key.push_back('#');
  key += std::to_string(static_cast<unsigned long long>(hash));
}

std::vector<std::string> reference_image_identities(const GenerateRequest& request) {
  std::vector<std::string> identities;
  identities.reserve(request.conditioning_image_paths().size());
  for (const std::string& path : request.conditioning_image_paths()) {
    std::string entry;
    append_file_content_identity(entry, path);
    identities.push_back(std::move(entry));
  }
  return identities;
}

std::string conditioning_cache_key(const GenerateRequest& request,
                                   const std::vector<std::string>& reference_identities) {
  if (reference_identities.size() != request.conditioning_image_paths().size()) {
    return conditioning_cache_key(request);
  }
  std::string key = "conditioning:h3-special-v1";
  if (request_model_family(request) == "h3_image") key += ":h3-image-refs-v1";
  append_file_identity(key, request.text_encoder_path);
  if (!request.clip_projection_path.empty()) append_file_identity(key, request.clip_projection_path);
  append_file_identity(key, request.tokenizer_path);
  key.push_back('\0');
  key += request.prompt;
  for (const std::string& identity : reference_identities)
    key += identity;
  append_media_identity(key, request);
  return key;
}

namespace {

void append_conditioner_authority(std::string& key, ConditionerAuthority authority) {
  key.push_back('\0');
  key += "conditioner-authority:";
  key.push_back(static_cast<char>(authority));
}

} // namespace

std::string
conditioning_cache_key_for_authority(const GenerateRequest& request,
                                     const std::vector<std::string>& reference_identities,
                                     ConditionerAuthority authority) {
  std::string key = conditioning_cache_key(request, reference_identities);
  append_conditioner_authority(key, authority);
  return key;
}

std::string conditioning_cache_key(const GenerateRequest& request) {
  std::string key = "conditioning:h3-special-v1";
  if (request_model_family(request) == "h3_image") key += ":h3-image-refs-v1";
  append_file_identity(key, request.text_encoder_path);
  if (!request.clip_projection_path.empty()) append_file_identity(key, request.clip_projection_path);
  append_file_identity(key, request.tokenizer_path);
  key.push_back('\0');
  key += request.prompt;
  for (const std::string& path : request.conditioning_image_paths()) {
    append_file_content_identity(key, path);
  }
  append_media_identity(key, request);
  return key;
}

std::string conditioning_cache_key_for_authority(const GenerateRequest& request,
                                                 ConditionerAuthority authority) {
  std::string key = conditioning_cache_key(request);
  append_conditioner_authority(key, authority);
  return key;
}

std::string reference_cache_key(const GenerateRequest& request,
                                const std::vector<std::string>& reference_identities) {
  if (reference_identities.size() != request.conditioning_image_paths().size()) {
    return reference_cache_key(request);
  }
  std::string key = "reference";
  if (request_model_family(request) == "h3_image") key += ":h3-image-refs-v1";
  append_file_identity(key, request.video_vae_path);
  for (const std::string& identity : reference_identities)
    key += identity;
  if (!request.reference_media.empty())
    append_file_identity(key, request.audio_vae_path);
  append_media_identity(key, request);
  return key;
}

std::string reference_cache_key(const GenerateRequest& request) {
  std::string key = "reference";
  if (request_model_family(request) == "h3_image") key += ":h3-image-refs-v1";
  append_file_identity(key, request.video_vae_path);
  for (const std::string& path : request.conditioning_image_paths()) {
    append_file_content_identity(key, path);
  }
  if (!request.reference_media.empty())
    append_file_identity(key, request.audio_vae_path);
  append_media_identity(key, request);
  return key;
}

std::string tokenizer_cache_key(const GenerateRequest& request) {
  std::string key = "tokenizer:h3-special-v1";
  append_file_identity(key, request.tokenizer_path);
  return key;
}

std::string media_encoding_cache_key(const GenerateRequest& request,
                                     ReferenceEncoderAuthority authority) {
  std::string key = "encoded-media-v1";
  key.push_back(static_cast<char>(authority));
  append_file_identity(key, request.video_vae_path);
  append_file_identity(key, request.audio_vae_path);
  append_media_identity(key, request);
  return key;
}

std::string describe_plan(const GenerateRequest& request, const GeneratePlan& plan) {
  if (plan.model.family == "h3_image") {
    std::string description = "model       MiniMax-H3-Image\ncanvas      " +
        std::to_string(plan.canvas_width) + " x " + std::to_string(plan.canvas_height) +
        "\nmode        " + (request.image_edit.invert_mask ? std::string("outpainting (preserve source)") :
          request.image_edit.image ? std::string("masked inpainting") :
          request.reference_image_paths.empty() ? std::string("text-to-image")
          : "image editing (" + std::to_string(request.reference_image_paths.size()) + " references)") +
        "\nsteps       6 Euler updates (fixed PDD grid)"
        "\nguidance    1 (no CFG)\naudio       none\noutput      " + request.out_path + "\n";
    if (request.image_edit.image) {
      const auto& e = request.image_edit;
      description += std::string(e.mask ? "pixel mask  U8 coverage\n" : "source box  " + std::to_string(e.x) + "," + std::to_string(e.y) + "," +
          std::to_string(e.width) + "," + std::to_string(e.height) +
          "\n") + (e.invert_mask ? "blend       " + std::to_string(e.blend_overlap) :
                                  "feather     " + std::to_string(e.feather)) +
          "\npictures    " + std::to_string(request.reference_image_paths.size() + 1) +
          "\ndelivered   " + std::to_string(e.image->width) + " x " + std::to_string(e.image->height) + "\n";
    }
    return description;
  }
  if (plan.model.family == "ph3_image") {
    return "model       P-H3 Image\ncanvas      " +
        std::to_string(plan.canvas_width) + " x " + std::to_string(plan.canvas_height) +
        "\nmode        text-to-image\nsteps       8 Euler updates (fixed grid; shifts 1/1)"
        "\nguidance    1 (no CFG)\naudio       2 latent positions per channel (internal only)"
        "\noutput      " + request.out_path + "\n";
  }
  if (plan.music_retake_frame >= 0) {
    auto cut = plan.music_retake_frame;
    return std::string("  composer            ") + model_profile(plan.model.family).name +
           (request.music.retake_at ? "\n  retake at           " : "\n  extend from         ") +
           std::to_string(cut / 25.0) + " seconds (" + std::to_string(cut) +
           " frames kept)\n  duration ceiling    " + std::to_string(plan.duration_seconds) +
           " seconds\n  output              " +
           (request.music_compose_only ? "composition only (safetensors)\n" :
            "stereo 48000 Hz WAV\n  flow steps          " + std::to_string(plan.num_inference_steps) +
            " (" + plan.music_flow_sampler + (plan.music_render_source ? ", source and edit)\n" : ")\n"));
  }
  if (request.music_compose_only)
    return std::string("  composer            ") + model_profile(plan.model.family).name +
           "\n  output              composition only (safetensors)\n  duration ceiling    " +
           std::to_string(plan.duration_seconds) + " seconds\n";
  if (request.music_composition)
    return std::string("  composer            ") + model_profile(request.music_composition->composer).name +
           "\n  renderer            " + model_profile(plan.model.family).name +
           "\n  output              stereo " + std::to_string(plan.geometry.audio_sample_rate) +
           " Hz WAV\n  composition         " + std::to_string(plan.music_frames) +
           " frames (" + std::to_string(plan.duration_seconds) + " seconds)\n  flow steps          " +
           std::to_string(plan.num_inference_steps) + " (" + plan.music_flow_sampler + ")\n";
  if (plan.model.family == "minimax_music3") {
    return "  model               MiniMax Music3\n  output              stereo 44100 Hz WAV\n  duration ceiling    " +
        std::to_string(plan.duration_seconds) + " seconds\n  flow steps          " +
        std::to_string(plan.num_inference_steps) + " (Euler, overlapping windows)\n";
  }
  if (plan.model.family == "yue2" || plan.model.family == "ace_music_v1_flash") {
    return std::string("  model               ") + model_profile(plan.model.family).name + " music\n  output              stereo 48000 Hz WAV\n  duration ceiling    " +
        std::to_string(plan.duration_seconds) + " seconds\n  flow steps          " +
        std::to_string(plan.num_inference_steps) + " (" + plan.music_flow_sampler +
        "), " + std::to_string(plan.num_model_evaluations()) +
        " predictions per chunk\n  planning            " + request.music.planning + "\n";
  }
  if (plan.model.family == "ideogram4.6") {
    std::ostringstream out;
    out << "model       Ideogram 4.6 (experimental V4 compatibility)\ncanvas      "
        << plan.canvas_width << " x " << plan.canvas_height
        << "\nsteps       " << plan.num_inference_steps
        << " Euler updates\nschedule    inherited V4 Turbo logit-normal\nguidance    1\noutput      "
        << request.out_path << '\n';
    return out.str();
  }
  if (plan.model.family == "fibo2") {
    std::ostringstream out;
    out << "model       Fibo 2.0 Edit Turbo\ncanvas      " << plan.canvas_width << " x "
        << plan.canvas_height << "\nmode        image editing\nsteps       "
        << plan.video_timesteps.size() << ' '
        << (plan.sampler == sampler::SamplerKind::kEuler ? "Euler"
                                                         : sampler::sampler_name(plan.sampler))
        << " updates (dynamic image-size shift)\nguidance    1\nseed        " << request.seed
        << "\noutput      " << request.out_path << '\n';
    out << "schedule    "
        << (request.sampling.scheduler.value_or(request.schedule == sampler::ScheduleKind::kBeta
                                                    ? sampler::SigmaSchedule::kBeta
                                                    : sampler::SigmaSchedule::kUniform) ==
                    sampler::SigmaSchedule::kBeta
                ? "beta"
                : "default")
        << '\n';
    return out.str();
  }
  if (model_profile(plan.model.family).image_only) {
    char info[1024];
    std::snprintf(
        info, sizeof(info),
        "model       %s\ncanvas      %d x %d\nmode        text-to-image\n"
        "steps       %zu %s updates (shift %.3g)\nguidance    %.3g\nseed        %llu\noutput      %s\nschedule    %s\n",
        model_profile(plan.model.family).name, plan.canvas_width, plan.canvas_height,
        plan.video_timesteps.size(),
        plan.sampler == sampler::SamplerKind::kEuler ? "Euler"
                                                     : sampler::sampler_name(plan.sampler),
        double(plan.video_sigma_shift),
        double(plan.model.family == "krea2" ? krea_guidance(request) : request.guidance_scale),
        static_cast<unsigned long long>(request.seed), request.out_path.c_str(),
        request.sampling.scheduler.value_or(request.schedule == sampler::ScheduleKind::kBeta
                                                ? sampler::SigmaSchedule::kBeta
                                                : sampler::SigmaSchedule::kUniform) ==
                sampler::SigmaSchedule::kBeta
            ? "beta"
            : "default");
    return info;
  }
  const dit::SequenceLayout& l = plan.layout;
  // The canvas line says where the number came from, because "1344 x 768" from
  // an explicit --resolution and the same figure derived from 16:9 are the same
  // canvas reached two ways, and only one of them was capped to the trained
  // area on the way.
  char provenance[64];
  if (request.image_edit.image) {
    std::snprintf(provenance, sizeof(provenance), "padded image edit source");
  } else if (request.has_explicit_canvas()) {
    std::snprintf(
        provenance, sizeof(provenance), "as given%s",
        dit::canvas_exceeds_trained_area(plan.canvas_height, plan.canvas_width, plan.geometry)
            ? ", above the trained area"
            : "");
  } else if (plan.conditioning.canvas_from_reference_video) {
    std::snprintf(provenance, sizeof(provenance), "from driving video, aligned to 32");
  } else {
    std::snprintf(provenance, sizeof(provenance), "from %d:%d", request.aspect_w, request.aspect_h);
  }
  char buf[2048];
  std::snprintf(
      buf, sizeof(buf),
      "request\n"
      "  prompt              %zu characters\n"
      "  reference images    %zu%s\n"
      "  canvas              %d x %d  (%s)\n"
      "  mode                %s\n"
      "  frames              %d requested -> %d %s (%.2f s at %d fps)\n"
      "  latent grid         %d frames of %d x %d  -> %d rows per frame\n"
      "  audio latents       %d per channel -> %d rows\n"
      "  packed sequence     %d rows + prompt length\n"
      "  steps               %d updates -> %d model evaluations\n"
      "  sigma range         video %.6f .. %.6f (shift %.6g)\n"
      "                      audio %.6f .. %.6f (shift %.6g)\n"
      "  seed                %llu\n"
      "  output              %s\n",
      request.prompt.size(), request.conditioning_image_paths().size(),
      request.has_frame_anchors() && !request.has_references() ? " (frame-to-video)" :
      !request.has_references() ? (request.still_image ? " (text-to-image)" : " (text-to-video)")
                                : " (Ref2VA, ordered)",
      plan.canvas_height, plan.canvas_width, provenance,
      request.still_image ? "still image (one video latent, no target audio)" : "video",
      request.num_frames, plan.aligned_frames, request.still_image ? "output" : "aligned",
      plan.duration_seconds, plan.geometry.fps, l.num_latent_frames, l.latent_height,
      l.latent_width, l.rows_per_frame(), l.num_audio_latents, l.num_audio_rows, l.total_rows(),
      plan.num_inference_steps, plan.num_model_evaluations(),
      static_cast<double>(plan.video_sigmas.front()),
      static_cast<double>(plan.video_sigmas[plan.video_sigmas.size() - 2]),
      static_cast<double>(plan.video_sigma_shift), static_cast<double>(plan.audio_sigmas.front()),
      static_cast<double>(plan.audio_sigmas[plan.audio_sigmas.size() - 2]),
      static_cast<double>(plan.audio_sigma_shift), static_cast<unsigned long long>(request.seed),
      request.out_path.c_str());
  std::string description = buf;
  description += "  modality updates    video " + std::to_string(plan.video_timesteps.size()) +
                 ", audio " + std::to_string(plan.audio_timesteps.size()) + "\n";
  description += std::string("  sampler             ") + sampler::sampler_name(plan.sampler) + "\n";
  if (plan.split_evaluation) {
    const auto& s = request.split;
    description += "  split steps         " + std::to_string(s.step) + " at " +
        std::to_string(plan.draft_layout.latent_width * 16) + "x" +
        std::to_string(plan.draft_layout.latent_height * 16) + ", then " +
        std::to_string(plan.video_timesteps.size() - s.step) + " at " +
        std::to_string(plan.canvas_width) + "x" + std::to_string(plan.canvas_height) +
        " (video sigma " + std::to_string(plan.video_sigmas[s.step]) + ")\n";
    description += "  draft transformer   " +
        (s.transformer_path.empty() ? request.transformer_path : s.transformer_path) + "\n";
    for (const auto& spec : s.loras)
      description += "  draft LoRA          " + spec.path + " x " + std::to_string(spec.strength) + "\n";
    description += "  split upscaler      " + s.upscaler_path + "\n";
  }
  if (request.image_edit.image) {
    const auto& e = request.image_edit;
    description += "  image edit          " +
                   (e.mask ? std::string("pixel mask (U8 coverage)") :
                    "box " + std::to_string(e.x) + "," + std::to_string(e.y) + "," +
                    std::to_string(e.width) + "," + std::to_string(e.height) +
                    "; feather " + std::to_string(e.feather)) +
                   "; strength " + std::to_string(e.strength) +
                   (e.invert_mask ? "; outpaint (preserve box); blend overlap " +
                                        std::to_string(e.blend_overlap) + "; Langevin steps " +
                                        std::to_string(e.langevin_steps) : "") +
                   "\n  delivered image     " + std::to_string(e.image->width) + " x " +
                   std::to_string(e.image->height) + "\n";
  }
  description += "  conditioning        " + plan.conditioning.cache_identity() + "\n";
  description += "  model contract      " + plan.model.family + " (" + plan.model.origin + ")\n";
  if (plan.conditioning.fixed_prompt_tokens > 0)
    description += "  prompt              fixed " +
                   std::to_string(plan.conditioning.fixed_prompt_tokens) + "-token embedding\n";
  if (plan.conditioning.pin_target_audio)
    description += request.regenerate.mode.empty()
        ? "  target audio        pinned driving soundtrack (clean t=1)\n"
        : "  target audio        published silence latent (clean t=1)\n";
  if (!request.remake_pins.empty()) {
    description += "  timeline pins       frames";
    for (int frame : request.remake_pins) description += " " + std::to_string(frame);
    description += "; release below video sigma " + std::to_string(request.remake_keyframe_until) + "\n";
  }
  if (request.video_transition)
    description += std::string("  video transition    ") +
                   (request.video_transition == 1 ? "extend" : "bridge") +
                   " (22-frame encoded boundary guides; output is new segment only)\n";
  if (request.bridge) {
    description += "  latent bridge       " + std::to_string(plan.bridge.gap_frames) +
                   " gap frames; editable margins " +
                   std::to_string(request.bridge->left_margin_frames) + "/" +
                   std::to_string(request.bridge->right_margin_frames) + " frames\n";
    description +=
        "  sampling window     " + std::to_string(plan.sampling_frames) +
        " frames; locked video/audio context on both sides; output is full joined clip\n";
  }
  if (request.end_anchor_latents) {
    const auto& end = plan.latent_end_anchor;
    description += "  latent ending       " + std::to_string(request.end_anchor_latents->frames) +
                   " retained frames; " + std::to_string(end.new_frames) +
                   (request.continuation ? " new gap frames\n" : " new lead-in frames\n");
    description += "  sampling window     " + std::to_string(end.window_frames) +
                   " frames; locked ending video/audio context " + std::to_string(end.context_frames) + "\n";
    if (request.continuation)
      description += "  beginning           " + std::to_string(request.continuation->frames) +
                     " retained frames; locked context " + std::to_string(end.overlap_frames) + "\n";
    description += "  output              full joined clip; source latents preserved\n";
  } else if (request.continuation) {
    description += "  continuation        " + std::to_string(request.continuation->frames) +
                   " source + " + std::to_string(plan.continuation.extension_frames) +
                   " new frames\n" + "  sampling window     " +
                   std::to_string(plan.sampling_frames) + " frames (" +
                   std::to_string(plan.continuation.overlap_frames) +
                   " hidden overlap); output is full joined clip\n";
    description +=
        std::string("  overlap constraint  ") +
        ((request.continuation_lock_overlap || request.continuation_source_noise > 0 || request.keystone.source || request.context_noise.strength > 0)
             ? "locked video and audio" : "conditioning only") + "\n";
  }
  if (request.continuation_regenerate_frames)
    description += "  overlap replacement " + std::to_string(plan.continuation.overlap_frames) +
        " frames; hold " + std::to_string(plan.continuation.overlap_frames - plan.continuation.regenerate_frames) +
        ", regenerate " + std::to_string(plan.continuation.regenerate_frames) +
        "; join replaces full overlap in video and audio\n";
  if (request.keystone.source) {
    description += "  keystone            persistent original-clip front anchor";
    if (!request.continuation)
      description += "; inactive until continuation is attached\n";
    else if (request.keystone.capstone)
      description += "; capstone locks after " + std::to_string(request.keystone.capstone_lock_after_steps) +
                     " video updates; one call-only video latent; front restored before output\n";
    else
      description += "; front only\n";
  }
  if (request.context_noise.strength > 0)
    description += "  context noise       strength " + std::to_string(request.context_noise.strength) +
        (request.context_noise.ease ? "; ease fade" : "; linear fade") +
        (request.context_noise.skip_first ? "; skip first" : "; include first (Keystone stays clean)") +
        (request.continuation ? "; held video restored before output\n" : "; inactive until continuation is attached\n");
  if (request.continuation_source_noise > 0)
    description += "  middle initialization held final source latent slice; video noise " +
                   std::to_string(plan.video_sigmas.front()) + "; audio uses full schedule\n";
  if (!request.start_anchor_path.empty())
    description += "  opening anchor      " + request.start_anchor_path +
                   " (target canvas; fixed opening conditioning)\n";
  if (!request.end_anchor_path.empty())
    description += "  ending anchor       " + request.end_anchor_path +
                   " (target canvas; fixed ending conditioning)\n";
  for (const auto& ref : request.refmods) {
    description += "  refmod              " + ref.mod->path() + " (strength " +
                   std::to_string(ref.strength) + ", copies " + std::to_string(ref.copies) +
                   ", tokens " +
                   std::to_string(ref.enabled() ? ref.mod->token_count() * ref.copies : 0) + ")\n";
  }
  if (plan.fixed_sampling_grid)
    description += "  schedule            fixed base grid (no approximate caches)\n";
  for (const auto& source : plan.sampling_sources)
    description += "  sampling source     " + source + "\n";
  if (plan.fasth3_v2)
    description += "  attention           VSA-H3 (64-token tiles, 80% sparsity, learned gates)\n";
  if (plan.model.pdd_steps > 1)
    description += "  attention           OmniRef VSA-H3 (128-token tiles, 90% sparsity per video region)\n";
  for (const auto& lora : request.loras) {
    char strength[64];
    std::snprintf(strength, sizeof(strength), "%.6g", static_cast<double>(lora.strength));
    description += "  LoRA                " + lora.path + " (strength " + strength + ")\n";
  }
  if (!request.reference_media.empty()) {
    size_t videos = 0, audios = 0, soundtracks = 0;
    for (const auto& media : request.reference_media) {
      if (media->is_video()) {
        ++videos;
        soundtracks += bool(media->soundtrack());
      } else
        ++audios;
    }
    description +=
        "  reference videos    " + std::to_string(videos) + " (" + std::to_string(soundtracks) +
        " with audio)\n  reference audios    " + std::to_string(audios) +
        "\n  media conditioning  CUDA/Vulkan (packed row count includes video/audio references)\n";
  }
  if (request.motion_cache.active()) {
    const auto& m = request.motion_cache;
    char detail[256];
    std::snprintf(
        detail, sizeof(detail),
        "  MotionCache         threshold %.3f, strength %.2f, warmup %d, max skips %d, range %.2f..%.2f, subsample %d\n",
        m.reuse_threshold, m.motion_strength, m.warmup_steps, m.max_consecutive_skips,
        m.start_percent, m.end_percent, m.subsample_factor);
    description += detail;
  }
  return description;
}

} // namespace slopfab
