#include "encoder_internal.cuh"
#include "encoder_checkpoint_upload.h"
#include "slopfab/text/backend_capabilities.h"

namespace slopfab::text {
using namespace encoder_detail;

// --- Encoder ------------------------------------------------------------------

struct Encoder::Impl {
  EncoderConfig cfg;
  EncoderStats stats;
  Residency mode = Residency::kResident;
  bool loaded = false;

  const SafeTensors* checkpoint = nullptr;
  const TensorView* embed = nullptr;
  // Non-null only for the nvfp4 build, whose embedding table is I8 with a
  // per-row F32 scale rather than BF16.
  const TensorView* embed_scale = nullptr;
  LayerLayout layout;
  // One set of seven `weight_scale_2` values per layer. Host floats, read once
  // at load: 350 scalars is not worth a device allocation or a re-read per
  // encode.
  std::vector<LayerGlobalScales> globals;

  std::vector<DeviceBuffer<uint8_t>> resident;
  std::unique_ptr<dit::DirectStorageArena> storage;
  std::unique_ptr<cuda::RegisteredMapping> lock;
  std::unique_ptr<dit::LayerStream> layers;

  cublasHandle_t cublas = nullptr;
  cudaStream_t compute = nullptr;

  Workspace ws;
  slopfab::cuda::LinearRunner linear;
  QwenVisionEncoder vision;
  const std::vector<QwenPixelValues>* pending_images = nullptr;

  void open_device() {
    if (cublas != nullptr)
      return;
    SLOPFAB_CUBLAS_CHECK(slopfab::cuda::cublas_create(&cublas));
    // Non-blocking rather than the legacy default stream: the streaming path
    // needs the upload stream to run concurrently with compute, and the legacy
    // default stream serialises against every other blocking stream.
    SLOPFAB_CUDA_CHECK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    linear.init(cublas, compute);
  }

  void close_device() {
    if (compute != nullptr)
      cudaStreamDestroy(compute);
    if (cublas != nullptr)
      slopfab::cuda::cublas_destroy(cublas);
    compute = nullptr;
    cublas = nullptr;
  }

  bool load_resident_direct(size_t bytes) {
    auto arena = dit::DirectStorageArena::create(*checkpoint, bytes);
    if (!arena)
      return false;
    for (int i = 0; i < cfg.num_layers; ++i)
      for (const auto& r : layer_ranges(*checkpoint, cfg, i, layout))
        arena->defer(arena->data() + i * layout.total_bytes + r.offset, r.source, r.bytes);
    if (!arena->finish())
      return false;
    storage = std::move(arena);
    return true;
  }

  void free_weights() {
    layers.reset();
    lock.reset();
    resident.clear();
    storage.reset();
  }

  // Returns the encoder to a reusable unloaded state even after an asynchronous
  // upload or a partially-created CUDA object failed. Cleanup is deliberately
  // best-effort/noexcept: the original load error is the useful one to report.
  void reset_runtime_state(bool close_handles) noexcept {
    if (compute != nullptr)
      (void)cudaStreamSynchronize(compute);
    vision.unload();
    free_weights();
    ws = Workspace();
    loaded = false;
    checkpoint = nullptr;
    embed = nullptr;
    embed_scale = nullptr;
    globals.clear();
    pending_images = nullptr;
    stats = EncoderStats();
    if (close_handles)
      close_device();
    // cudaStreamSynchronize and resource destruction may each report the same
    // deferred upload failure. Consume it only after all owned work is gone so
    // a subsequent encoder does not misattribute the old error to cublasCreate.
    (void)cudaGetLastError();
  }
};

Encoder::Encoder() : impl_(new Impl()) {
}

Encoder::~Encoder() {
  unload();
  impl_->close_device();
}

const EncoderConfig& Encoder::config() const {
  return impl_->cfg;
}

size_t Encoder::weight_bytes() const {
  return impl_->stats.weight_bytes;
}

Residency Encoder::residency() const {
  return impl_->mode;
}

WeightFormat Encoder::format() const {
  return impl_->cfg.format;
}

const EncoderStats& Encoder::stats() const {
  return impl_->stats;
}

void Encoder::unload() {
  impl_->reset_runtime_state(false);
}

void Encoder::load(const SafeTensors& checkpoint, const EncoderConfig& config) {
  unload();
  const auto t0 = std::chrono::steady_clock::now();

  Impl& s = *impl_;
  try {
    s.cfg = config;
    if (config.arithmetic == EncoderArithmetic::kExact &&
        !supports_exact_text_layer({config.max_prompt_tokens, config.hidden_size,
                                    config.num_attention_heads, config.num_key_value_heads,
                                    config.head_dim, config.intermediate_size,
                                    config.rms_norm_eps}))
      throw std::invalid_argument("CUDA text encoder: unsupported exact layer capability");
    // Detection is per file and there is no flag: the two builds differ in tensor
    // count, dtype and shape, so validation catches a mismatch rather than
    // letting it become wrong numbers. An explicitly set format is checked
    // against the file rather than trusted.
    s.cfg.format = detect_weight_format(checkpoint);
    if (config.format != WeightFormat::kAuto && config.format != s.cfg.format) {
      throw std::runtime_error(
          "text encoder: the checkpoint declares the other weight format; detection is per file");
    }
    validate_checkpoint(checkpoint, s.cfg);
    s.checkpoint = &checkpoint;
    s.embed = &checkpoint.at("model.embed_tokens.weight");
    s.embed_scale = checkpoint.find("model.embed_tokens.weight_scale");
    s.layout = make_layer_layout(s.cfg);
    s.globals.resize(static_cast<size_t>(s.cfg.num_layers));
    for (int i = 0; i < s.cfg.num_layers; ++i) {
      s.globals[static_cast<size_t>(i)] = read_global_scales(checkpoint, s.cfg, i);
    }
    const size_t layer_bytes = s.layout.total_bytes;
    const size_t weight_bytes = layer_bytes * static_cast<size_t>(s.cfg.num_layers);

    Residency mode = config.residency;
    if (mode == Residency::kAuto || mode == Residency::kResident) {
      size_t free_bytes = 0;
      size_t total_bytes = 0;
      SLOPFAB_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
      const size_t required = resident_request_bytes(s.cfg, weight_bytes, total_bytes);
      if (free_bytes < required) {
        if (mode == Residency::kResident) {
          throw std::runtime_error(
              "text encoder: resident mode requires " +
              std::to_string(required / (size_t(1) << 20)) +
              " MiB free for weights, the maximum request, and the driver reserve; only " +
              std::to_string(free_bytes / (size_t(1) << 20)) + " MiB is free");
        }
        mode = Residency::kStreaming;
      } else {
        mode = Residency::kResident;
      }
    }
    s.open_device();

    const bool direct = mode == Residency::kResident && s.load_resident_direct(weight_bytes);
    if (!direct && mode == Residency::kResident) {
      try {
        s.resident.resize(static_cast<size_t>(config.num_layers));
        for (int i = 0; i < config.num_layers; ++i)
          s.resident[static_cast<size_t>(i)].allocate(layer_bytes);
      } catch (const std::exception&) {
        s.resident.clear();
        if (config.residency != Residency::kAuto)
          throw;
        // Only kAuto is allowed to change its mind: an explicit kResident that
        // does not fit is a sizing error the caller wants to hear about.
        std::printf(
            "  text encoder: %.2f GB of layer weights did not fit; falling back to streaming\n",
            static_cast<double>(weight_bytes) / (1 << 30));
        mode = Residency::kStreaming;
      }
    }

    if (!direct && checkpoint.mapping_base() && dit::prefer_layer_ram(checkpoint.file_size())) {
      s.lock = std::make_unique<cuda::RegisteredMapping>(checkpoint.mapping_base(),
                                                         checkpoint.file_size());
      if (!s.lock->registered())
        s.lock.reset();
    }
    if (mode == Residency::kStreaming) {
      s.layers = std::make_unique<dit::LayerStream>(s.compute, checkpoint, config.num_layers,
                                                     layer_bytes, bool(s.lock), "Qwen");
      for (int i = 0; i < config.num_layers; ++i)
        s.layers->ranges[i] = layer_ranges(checkpoint, s.cfg, i, s.layout);
      s.stats.host_pinned_bytes = s.lock ? checkpoint.file_size() : 0;
    } else if (!direct) {
      dit::Uploader uploader(s.compute, s.lock.get(), 8u << 20);
      for (int i = 0; i < config.num_layers; ++i)
        for (const auto& r : layer_ranges(checkpoint, s.cfg, i, s.layout))
          uploader.copy(s.resident[i].get() + r.offset, r.source, r.bytes, true);
      SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(s.compute));
    }
    s.stats.weight_bytes = s.layers ? s.layers->device_bytes() : weight_bytes;
    s.mode = mode;
    s.stats.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s.loaded = true;
  } catch (...) {
    // A resident load queues many uploads before the final synchronization.
    // Roll every allocation, registration, event, stream and handle back now;
    // waiting for the Encoder destructor leaves the CUDA thread in a failed
    // state and can make an unrelated streaming encoder's cublasCreate fail.
    s.reset_runtime_state(true);
    throw;
  }
}

PromptEmbedding Encoder::encode(const std::vector<int32_t>& token_ids, EncoderTrace* trace) {
  Impl& s = *impl_;
  require(s.loaded, "encode: load() has not been called");
  require(!token_ids.empty(),
          "encode: the prompt tokenised to zero tokens. The reference does not handle an empty "
          "prompt and neither does this port");
  require(static_cast<int>(token_ids.size()) <= s.cfg.max_prompt_tokens,
          "encode: " + std::to_string(token_ids.size()) + " tokens exceeds max_prompt_tokens " +
              std::to_string(s.cfg.max_prompt_tokens) +
              ". Truncating would be silently observable to the user, so this is an error");

  const auto t0 = std::chrono::steady_clock::now();
  const int L = static_cast<int>(token_ids.size());
  const int hidden = s.cfg.hidden_size;
  const size_t stream_elems = static_cast<size_t>(L) * hidden;

  // hidden_states[0] is the embedding lookup, unscaled and with no positional
  // add. Gathered on the host: only L of 151936 rows are ever read.
  std::vector<uint16_t> host_embed;
  gather_embedding_rows(*s.embed, s.embed_scale, token_ids, host_embed);
  QwenVisionEmbedding visual;
  QwenMultimodalPlan mm_plan;
  if (s.pending_images && !s.pending_images->empty()) {
    s.vision.load(*s.checkpoint);
    visual = s.cfg.arithmetic == EncoderArithmetic::kExact
                 ? s.vision.encode_exact(*s.pending_images)
                 : s.vision.encode(*s.pending_images);
    std::vector<QwenImageGrid> grids;
    grids.reserve(s.pending_images->size());
    for (const auto& im : *s.pending_images)
      grids.push_back(im.grid);
    mm_plan = qwen3vl_multimodal_plan(token_ids, grids);
    require(static_cast<int>(mm_plan.image_rows.size()) == visual.tokens,
            "encode: visual output count disagrees with image-pad tokens");
    for (int i = 0; i < visual.tokens; ++i)
      std::memcpy(host_embed.data() + static_cast<size_t>(mm_plan.image_rows[i]) * hidden,
                  visual.main.data() + static_cast<size_t>(i) * hidden,
                  static_cast<size_t>(hidden) * sizeof(uint16_t));
    s.vision.unload();
  }
  DeviceBuffer<uint16_t> x(stream_elems);
  DeviceBuffer<uint16_t> trace_device;
  if (trace != nullptr) {
    require(s.cfg.arithmetic == EncoderArithmetic::kExact,
            "encode: boundary trace requires exact conditioner arithmetic");
    trace_device.allocate(static_cast<size_t>(s.cfg.num_layers) * stream_elems);
  }
  x.copy_from_host(host_embed.data(), host_embed.size(), s.compute);
  __nv_bfloat16* xp = reinterpret_cast<__nv_bfloat16*>(x.get());

  // One cos/sin pair for the whole request, shared by all 50 layers and by both
  // q and k.
  const std::vector<float> inv_freq = rope_inv_freq(s.cfg.head_dim, s.cfg.rope_theta);
  std::vector<float> cos_host;
  std::vector<float> sin_host;
  if (visual.tokens)
    qwen3vl_decoder_rope_tables(mm_plan, L, cos_host, sin_host, s.cfg.head_dim, s.cfg.rope_theta);
  else
    build_rope_tables(L, inv_freq, cos_host, sin_host);
  DeviceBuffer<float> cos(cos_host.size());
  DeviceBuffer<float> sin(sin_host.size());
  cos.copy_from_host(cos_host.data(), cos_host.size(), s.compute);
  sin.copy_from_host(sin_host.data(), sin_host.size(), s.compute);
  DeviceBuffer<int32_t> image_rows;
  DeviceBuffer<uint16_t> deep[3];
  if (visual.tokens) {
    image_rows.allocate(mm_plan.image_rows.size());
    image_rows.copy_from_host(mm_plan.image_rows.data(), mm_plan.image_rows.size(), s.compute);
    for (int j = 0; j < 3; ++j) {
      deep[j].allocate(visual.deepstack[j].size());
      deep[j].copy_from_host(visual.deepstack[j].data(), visual.deepstack[j].size(), s.compute);
    }
  }
  auto inject = [&](int layer) {
    if (!visual.tokens)
      return;
    const int j = qwen3vl_deepstack_slot(layer);
    if (j >= 0)
      cuda::launch_scatter_add_rows(reinterpret_cast<__nv_bfloat16*>(deep[j].get()),
                                    image_rows.get(), xp, visual.tokens, hidden, s.compute);
  };

  LayerDims dims;
  dims.format = s.cfg.format;
  dims.num_tokens = L;
  dims.hidden = hidden;
  dims.num_heads = s.cfg.num_attention_heads;
  dims.num_kv_heads = s.cfg.num_key_value_heads;
  dims.head_dim = s.cfg.head_dim;
  dims.intermediate = s.cfg.intermediate_size;
  dims.rms_norm_eps = s.cfg.rms_norm_eps;
  if (s.cfg.arithmetic == EncoderArithmetic::kShipped)
    s.ws.reserve(layer_workspace_bytes(dims));

  auto forward_layer = [&](const LayerWeights& weights) {
    if (s.cfg.arithmetic == EncoderArithmetic::kExact) {
      s.ws.reserve(exact_layer_workspace_bytes(weights, dims));
      encoder_layer_forward_exact(s.compute, weights, dims, cos.get(), sin.get(), xp, s.ws);
    } else {
      encoder_layer_forward(s.cublas, s.compute, s.linear, weights, dims, cos.get(), sin.get(), xp,
                            s.ws);
    }
  };

  const int N = s.cfg.num_layers;
  auto capture_layer = [&](int layer) {
    if (trace_device.get() == nullptr)
      return;
    SLOPFAB_CUDA_CHECK(
        cudaMemcpyAsync(trace_device.get() + static_cast<size_t>(layer) * stream_elems, x.get(),
                        stream_elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, s.compute));
  };
  if (s.layers)
    s.layers->begin_pass();
  for (int i = 0; i < N; ++i) {
    const auto* data = s.layers ? s.layers->acquire(i)
                       : s.storage ? s.storage->data() + i * s.layout.total_bytes
                                   : s.resident[i].get();
    const LayerWeights w = layer_weights_from_blob(data, s.layout, s.cfg, s.globals[i]);
    forward_layer(w);
    inject(i);
    capture_layer(i);
    if (s.layers)
      s.layers->predict_next(i);
  }

  // fp32 on the host. NO final norm and NO lm_head: the wanted tensor is the
  // raw output of the last layer present (spec section 1.4).
  DeviceBuffer<float> out(stream_elems);
  slopfab::cuda::launch_widen_bf16(xp, out.get(), stream_elems, s.compute);

  PromptEmbedding result;
  result.num_tokens = L;
  result.hidden_size = hidden;
  result.data.resize(stream_elems);
  result.modality_tags.assign(static_cast<size_t>(L), 1);
  if (visual.tokens) {
    size_t at = 0;
    for (const auto& image : *s.pending_images) {
      const size_t count = image.grid.merged_token_count();
      const int first = mm_plan.image_rows[at];
      for (size_t j = 0; j < count + 2; ++j)
        result.modality_tags[static_cast<size_t>(first - 1) + j] = 0;
      at += count;
    }
  }
  out.copy_to_host(result.data.data(), stream_elems, s.compute);
  std::vector<uint16_t> trace_host;
  if (trace_device.get() != nullptr) {
    trace_host.resize(static_cast<size_t>(N) * stream_elems);
    trace_device.copy_to_host(trace_host.data(), trace_host.size(), s.compute);
  }
  SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(s.compute));
  if (trace != nullptr) {
    trace->num_tokens = L;
    trace->hidden_size = hidden;
    trace->layer_residual_bf16 = std::move(trace_host);
  }

  s.stats.workspace_bytes = s.ws.capacity();
  s.stats.activation_bytes = x.nbytes() + cos.nbytes() + sin.nbytes() + out.nbytes();
  s.stats.peak_device_bytes =
      s.stats.weight_bytes + s.stats.workspace_bytes + s.stats.activation_bytes;
  s.stats.last_num_tokens = L;
  s.stats.last_encode_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return result;
}

PromptEmbedding Encoder::encode(const std::vector<int32_t>& token_ids,
                                const std::vector<QwenPixelValues>& images, EncoderTrace* trace) {
  Impl& s = *impl_;
  require(!images.empty(), "encode: multimodal overload requires at least one image");
  s.pending_images = &images;
  try {
    PromptEmbedding out = encode(token_ids, trace);
    s.pending_images = nullptr;
    return out;
  } catch (...) {
    s.pending_images = nullptr;
    throw;
  }
}

PromptEmbedding Encoder::encode(const Tokenizer& tokenizer, const std::string& prompt) {
  require(!prompt.empty(), "encode: the prompt is empty");
  // add_special_tokens=False: no BOS, no EOS, no chat template. One extra
  // leading token shifts every RoPE position and, because attention is causal,
  // changes every row (spec section 1.2).
  return encode(tokenizer.encode(prompt));
}

} // namespace slopfab::text
