// Shared by the CUDA and Vulkan ACE towers, in the private implementation namespace.
Tensor rows(const Tensor& x, int first, int count) {
  Tensor result(count, x.cols);
  gpu_copy_rows(x, result, first, 0, count);
  return result;
}

Tensor attention(Runtime& rt, const Tensor& x, const std::string& p, const Tensor& rotary,
                 LanguageModel* model, Cache* cache, bool causal, Tensor* query) {
#ifdef SLOPFAB_MUSIC_VULKAN
  const auto& projections = x;
#else
  moss::ProjectionInput projections{x};
#endif
  auto both = rt.project(projections, p + "q_proj");
  auto q = rt.norm(moss::slice(both, 0, 2048, 8), p + "q_norm.weight", 256, true);
  auto gate = moss::slice(both, 256, 2048, 8);
  auto k = rt.norm(rt.project(projections, p + "k_proj"), p + "k_norm.weight", 256, true);
  auto v = rt.project(projections, p + "v_proj");
  if (k.cols != 512 || v.cols != 512)
    throw std::invalid_argument("ACE Music self attention dimensions");
  moss::rotary(q, 8, rotary, 64);
  moss::rotary(k, 2, rotary, 64);
  if (cache) {
    auto append = [&](Tensor& dest, const Tensor& src) {
      if (!model->offset)
        dest = Tensor(model->capacity, 512);
      gpu_copy_rows(src, dest, 0, model->offset, x.rows);
      dest.rows = model->offset + x.rows;
    };
    append(cache->keys, k);
    append(cache->values, v);
  }
  auto out =
      rt.attend(q, cache ? cache->keys : k, cache ? cache->values : v, 8, 2, causal && x.rows > 1);
  if (query)
    *query = std::move(q);
#ifdef SLOPFAB_MUSIC_VULKAN
  return rt.project(sigmoid_gate(out, gate), p + "o_proj");
#else
  return rt.project(moss::activate(out, &gate, false, true), p + "o_proj");
#endif
}

void refine(Runtime& rt, Tensor& update, const Tensor& query, const std::string& p, int first,
            int heads) {
  auto bank = [&](const std::string& key) {
    return moss::from_host(to_f32(rt.checkpoint.at(p + key)), 16, 2048);
  };
  auto q = rows(query, first, query.rows - first);
  auto extra = rt.attend(q, bank("refiner_key"), bank("refiner_value"), heads, heads);
  float scale = to_f32(rt.checkpoint.at(p + "refiner_scale")).at(0);
#ifdef SLOPFAB_MUSIC_VULKAN
  add_refiner(update, extra, scale, first);
#else
  add_refiner<<<q.rows * 8, 256>>>(update.ptr() + first * 2048, extra.ptr(), scale, q.rows * 2048);
#endif
}

void feed_forward(Runtime& rt, Tensor& x, const Tensor& update, const std::string& p) {
#ifdef SLOPFAB_MUSIC_VULKAN
  moss::residual(x, update);
  auto h = rt.norm(x, p + "post_attention_layernorm.weight", 0, true);
  auto gate = rt.project(h, p + "mlp.gate_proj");
  auto up = rt.project(h, p + "mlp.up_proj");
  moss::residual(x, rt.project(moss::activate(up, &gate), p + "mlp.down_proj"));
#else
  const auto stream = rt.capture_stream();
  moss::residual(x, update, nullptr, 0, stream);
  auto h = rt.norm(x, p + "post_attention_layernorm.weight", 0, true);
  moss::ProjectionInput mlp{h};
  auto gate = rt.project(mlp, p + "mlp.gate_proj");
  auto up = rt.project(mlp, p + "mlp.up_proj");
  auto activated = moss::activate(up, &gate, false, false, stream);
  moss::residual(x, rt.project(activated, p + "mlp.down_proj"), nullptr, 0, stream);
#endif
}

int layer_index(int visit) {
  return visit >= 16 ? visit - 8 : visit;
}

Tensor transform(Runtime& rt, Tensor input, const std::string& prefix, Progress& progress,
                 int audio_start, LanguageModel* model) {
#ifdef SLOPFAB_MUSIC_VULKAN
  Tensor& x = input;
#else
  auto* graphs = model ? model->graphs.get() : nullptr;
  Tensor& x = graphs ? graphs->hidden : input;
#endif
  int offset = model ? model->offset : 0;
  auto rotary = rope(x.rows, offset, 64, 10000000.f);
  Tensor write;
#ifndef SLOPFAB_MUSIC_VULKAN
  // Only the prompt and lyric towers run once. Keep the recurrent LM
  // and repeated flow passes eligible for resident, prepared projections.
  const bool single_pass = !model && !audio_start;
  rt.begin_layers(prefix + "layers.", 24, "ACE Music", false, 0, false, single_pass);
#endif
  for (int visit = 0; visit < (model ? 32 : 24); ++visit) {
    progress.poll();
    if (model && (visit == 8 || visit == 16)) {
      if (visit == 8)
        write = rt.project(x, lm + "projection");
      if (write.cols != 2048 || x.cols != 2048)
        throw std::invalid_argument("ACE Music loop projection dimensions");
#ifdef SLOPFAB_MUSIC_VULKAN
      inject(rt, x, write, offset, visit == 8);
#else
      const auto* initial =
          visit == 8 ? weight(rt, lm + "initial_state.weight", context * 2048) + offset * 2048
                     : nullptr;
      inject<<<x.rows, 256>>>(x.ptr(), write.ptr(), initial, weight(rt, lm + "scale", 2048),
                              weight(rt, lm + "decay", 2048));
#endif
    }
#ifndef SLOPFAB_MUSIC_VULKAN
    if (graphs && visit % 4 == 0 && graphs->workspace == rt.scratch.capacity()) {
      SLOPFAB_CUDA_CHECK(cudaGraphLaunch(graphs->groups[visit / 4], nullptr));
      visit += 2;
      continue;
    }
#endif
    int layer = model ? layer_index(visit) : visit;
    auto p = prefix + "layers." + std::to_string(layer) + ".";
#ifndef SLOPFAB_MUSIC_VULKAN
    // The LM visits 0..15, then 8..23. In particular a streamed stack
    // must fetch layer 8 after the first visit to 15, and 16 after the second.
    rt.acquire_layer(layer, model ? layer_index(visit + 1) : layer + 1);
#endif
    Cache* cache = model ? &model->visits[visit] : nullptr;
    auto h = rt.norm(x, p + "input_layernorm.weight", 0, true);
    bool flip = audio_start && layer % 4 == 1;
    bool full = layer % 4 == 3;
    Tensor query;
    Tensor* capture = audio_start && layer >= 18 ? &query : nullptr;
    if (flip)
      reverse(h);
    auto update =
        full ? attention(rt, h, p + "self_attn.", rotary, model, cache, !audio_start, capture)
             : linear_attention(rt, h, p + "linear_attn.", cache, capture);
    if (flip) {
      reverse(update);
      if (capture)
        reverse(query);
    }
    if (capture) {
      if (update.cols != 2048)
        throw std::invalid_argument("ACE Music refiner dimensions");
      refine(rt, update, query, p, audio_start, full ? 8 : 16);
    }
    feed_forward(rt, x, update, p);
#ifndef SLOPFAB_MUSIC_VULKAN
    rt.finish_layer();
#endif
  }
  if (model && x.rows > 1)
    x = rows(x, x.rows - 1, 1);
  if (audio_start)
    x = rows(x, audio_start, x.rows - audio_start);
  return rt.norm(x, prefix + (audio_start ? "final_norm.weight" : "norm.weight"), 0, true);
}
} // namespace

Tensor tower(Runtime& rt, Tensor x, const std::string& prefix, Progress& progress,
             int audio_start) {
  return transform(rt, std::move(x), prefix, progress, audio_start, nullptr);
}
