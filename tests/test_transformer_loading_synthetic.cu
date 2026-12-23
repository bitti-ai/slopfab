#include "detail/transformer_fixture.h"
#include "../src/core/memory_budget.h"
#include "../src/dit/layer_stream.h"
#include "../src/generation/h3_weights.h"
#include "../src/dit/load_retry.h"
#include "../src/dit/reference_cache.h"
#include "slopfab/dit/ref2va.h"
#include "slopfab/dit/offload.h"
#include <chrono>
#include <future>

SLOPFAB_TEST_CATEGORY(debug_memory_planner_and_allocations, "synthetic") {
  using namespace slopfab;
  size_t physical_free = 0, physical_total = 0;
  SLOPFAB_CUDA_CHECK(cudaMemGetInfo(&physical_free, &physical_total));
  size_t free = 0, total = 0;
  cuda::memory_info(free, total);
  const auto vram = memory::vram_limit();
  const auto ram = memory::ram_limit();
  CHECK(total == (vram ? std::min(vram, physical_total) : physical_total));
  CHECK(free <= total);
  auto rejects = [](auto check, size_t limit) {
    try {
      check(limit + 1);
    } catch (const cuda::Error& e) {
      return e.status() == cudaErrorMemoryAllocation;
    }
    return false;
  };
  if (vram)
    CHECK(rejects(cuda::check_device_allocation, vram));
  if (ram) {
    CHECK(cuda::available_host_memory() < ram);
    CHECK(rejects(cuda::check_host_allocation, ram));
  }
}

SLOPFAB_TEST_CATEGORY(transformer_load_recovers_from_allocation_failure, "synthetic") {
  size_t resident = 0;
  int attempts = 0, releases = 0;
  slopfab::dit::load_with_memory_retry(true, 5,
      [&](size_t ceiling, size_t& planned) {
        CHECK(resident == 0); // Failed allocations must be released before replanning.
        const auto plan = slopfab::dit::plan_block_offload({100, 100, 100, 100, 100}, 50, ceiling);
        resident = planned = plan.device_bytes;
        ++attempts;
        if (attempts == 1) {
          CHECK(plan.count == 0);
          SLOPFAB_CUDA_CHECK(cudaErrorMemoryAllocation);
        }
        CHECK(plan.count == 3); // One or two blocks would save no VRAM.
        CHECK(plan.device_bytes == 450);
      }, [&] { resident = 0; ++releases; });
  CHECK(attempts == 2);
  CHECK(releases == 1);
  CHECK(resident == 450);
}

SLOPFAB_TEST_CATEGORY(transformer_load_retry_preserves_errors_and_is_bounded, "synthetic") {
  // Forced residency, non-OOM errors and failure before planning never retry.
  for (int scenario = 0; scenario < 4; ++scenario) {
    int attempts = 0, releases = 0;
    const auto status = scenario == 1 ? cudaErrorInvalidValue : cudaErrorMemoryAllocation;
    try {
      slopfab::dit::load_with_memory_retry(scenario != 0, 2,
          [&](size_t ceiling, size_t& planned) {
            ++attempts;
            if (scenario != 2)
              planned = std::min(size_t(100), ceiling);
            slopfab::cuda::check(status, "injected load", __FILE__, __LINE__);
          }, [&] { ++releases; });
      CHECK(false);
    } catch (const slopfab::cuda::Error& error) {
      CHECK(error.status() == status);
      CHECK(std::string(error.what()).find("injected load") != std::string::npos);
    }
    CHECK(attempts == (scenario == 3 ? 3 : 1));
    CHECK(releases == attempts);
  }
  int releases = 0;
  try {
    slopfab::dit::load_with_memory_retry(true, 5,
        [](size_t, size_t&) { throw std::runtime_error("invalid checkpoint"); },
        [&] { ++releases; });
    CHECK(false);
  } catch (const std::runtime_error& error) {
    CHECK(std::string(error.what()) == "invalid checkpoint");
  }
  CHECK(releases == 1);
}

SLOPFAB_TEST_CATEGORY(transformer_load_stops_when_no_smaller_residency_fits, "synthetic") {
  int attempts = 0, releases = 0;
  try {
    slopfab::dit::load_with_memory_retry(true, 5,
        [&](size_t ceiling, size_t& planned) {
          ++attempts;
          planned = slopfab::dit::plan_block_offload({100, 100, 100, 100, 100}, 50, ceiling).device_bytes;
          SLOPFAB_CUDA_CHECK(cudaErrorMemoryAllocation);
        }, [&] { ++releases; });
    CHECK(false);
  } catch (const std::runtime_error& error) {
    CHECK(std::string(error.what()).find("weights and transfer buffers exceed") != std::string::npos);
  }
  CHECK(attempts == 5);
  CHECK(releases == attempts);
}

SLOPFAB_TEST_CATEGORY(transformer_upload_staging_preserves_reused_sources, "synthetic") {
  // A small staging capacity exercises partial slots, exact boundaries,
  // multi-slot tensors and repeated ring reuse without a large allocation.
  constexpr size_t slot_bytes = 4096;
  const std::vector<size_t> sizes = {0, 3, 13, slot_bytes - 16, 1, slot_bytes,
                                    5 * slot_bytes + 37, 17, 511, 3 * slot_bytes};
  size_t total = 0;
  for (size_t size : sizes)
    total += size;
  slopfab::cuda::DeviceBuffer<uint8_t> device(total);
  slopfab::cuda::Stream stream;
  std::vector<uint8_t> expected, scratch;
  {
    slopfab::dit::Uploader uploader(stream.get(), nullptr, slot_bytes);
    for (size_t index = 0; index < sizes.size(); ++index) {
      scratch.resize(sizes[index]);
      for (size_t i = 0; i < scratch.size(); ++i)
        scratch[i] = uint8_t(index * 47 + i * 13);
      uploader.copy(device.get() + expected.size(), scratch.data(), scratch.size(), false);
      expected.insert(expected.end(), scratch.begin(), scratch.end());
      // Callers reuse conversion scratch immediately, while DMA may be queued.
      std::fill(scratch.begin(), scratch.end(), uint8_t(0xcd));
    }
  }
  std::vector<uint8_t> actual(total);
  SLOPFAB_CUDA_CHECK(cudaMemcpy(actual.data(), device.get(), total, cudaMemcpyDeviceToHost));
  CHECK(actual == expected);
}

SLOPFAB_TEST_CATEGORY(layer_stream_reads_mapped_slices_after_header_close, "synthetic") {
  using namespace slopfab;
  // Cross two staging slots, then seek backwards. The mapping and any file
  // reader must stay valid even when the caller has released its header.
  constexpr int count = (4 << 20) + 37;
  std::vector<float> values(count);
  for (int i = 0; i < count; ++i)
    values[i] = float(i);
  const auto path = write_synthetic({{"data", {"data", {count}, values}}});
  cuda::Stream compute;
  for (bool cache : {false, true}) {
    SafeTensors file;
    file.open(path);
    const auto* src = static_cast<const float*>(file.at("data").data);
    dit::LayerPlan plan;
    plan.use_ram = cache;
    plan.single_pass = !cache;
    dit::LayerStream stream(compute.get(), file, 1, count * sizeof(float), false, "test", plan);
    constexpr size_t split = 19 * sizeof(float);
    stream.ranges[0] = {{src + 19, split, count * sizeof(float) - split, true},
                        {src, 0, split, true}};
    file.close();
    stream.begin_pass();
    std::vector<float> actual(count);
    SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(actual.data(), stream.acquire(0), count * sizeof(float),
                                       cudaMemcpyDeviceToHost, compute.get()));
    stream.predict_next(0);
    compute.synchronize();
    CHECK(actual == values);
  }
}

SLOPFAB_TEST_CATEGORY(layer_stream_prefetches_partial_host_cache_independently, "synthetic") {
  using namespace slopfab;
  constexpr size_t word = sizeof(float);
  const std::vector<float> values{1, 2, 3, 4, 5, 6};
  SafeTensors file;
  file.open(write_synthetic({{"data", {"data", {6}, values}}}));
  const auto* src = static_cast<const float*>(file.at("data").data);
  cuda::Stream compute;
  for (size_t budget : {3 * word, 7 * word}) {
    std::promise<void> later;
    auto prepared = later.get_future();
    std::atomic<int> conversions{0};
    dit::LayerPlan plan;
    plan.ram_budget = budget;
    dit::LayerStream stream(compute.get(), file, values.size(), 2 * word, false, "partial", plan);
    for (size_t i = 0; i < values.size(); ++i)
      stream.ranges[i].push_back({src + i, 0, word, true});
    // The oversized third layer doesn't fit the smaller budget. A later
    // layer does. It must be ready even before the first GPU acquisition.
    stream.ranges[2].push_back({src, word, word, true});
    stream.ranges[3][0] = {nullptr, 0, word, false, [&](void* dst) {
      std::memcpy(dst, src + 3, word);
      if (++conversions == 1)
        later.set_value();
    }};
    stream.begin_pass();
    CHECK(prepared.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    CHECK(stream.uploads() == 1);
    CHECK(stream.device_bytes() == 4 * word);
    for (int pass = 0; pass < 2; ++pass) {
      if (pass)
        stream.begin_pass();
      for (size_t i : {0, 5, 3, 2, 4, 1}) {
        float actual = 0;
        SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(&actual, stream.acquire(i), word, cudaMemcpyDeviceToHost,
                                           compute.get()));
        stream.predict_next(i);
        compute.synchronize();
        CHECK(actual == values[i]);
      }
      CHECK(stream.host_bytes() == budget);
    }
    CHECK(conversions == 1);
  }
}

SLOPFAB_TEST_CATEGORY(layer_stream_recovers_from_failed_ram_prefetch, "synthetic") {
  using namespace slopfab;
  const std::vector<float> values{1, 2, 3, 4};
  SafeTensors file;
  file.open(write_synthetic({{"data", {"data", {4}, values}}}));
  dit::LayerPlan plan;
  plan.ram_budget = 4 * sizeof(float);
  plan.use_ram = true;
  std::atomic<int> attempts{0};
  dit::LayerStream stream(nullptr, file, 4, sizeof(float), false, "fallback", plan);
  const auto* src = static_cast<const float*>(file.at("data").data);
  for (size_t i = 0; i < values.size(); ++i)
    stream.ranges[i].push_back({src + i, 0, sizeof(float), true});
  stream.ranges[1][0] = {nullptr, 0, sizeof(float), false, [&](void* dst) {
    if (++attempts == 1)
      throw std::bad_alloc();
    std::memcpy(dst, src + 1, sizeof(float));
  }};
  file.close();
  stream.begin_pass();
  for (size_t i = 0; i < values.size(); ++i) {
    float actual = 0;
    SLOPFAB_CUDA_CHECK(cudaMemcpy(&actual, stream.acquire(i), sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(actual == values[i]);
    stream.predict_next(i);
  }
  CHECK(attempts == 2);
  CHECK(stream.host_bytes() == sizeof(float));
}

SLOPFAB_TEST_CATEGORY(layer_stream_single_pass_reuses_two_device_slots, "synthetic") {
  using namespace slopfab;
  const std::vector<float> values{1, 2, 3, 4, 5};
  SafeTensors file;
  file.open(write_synthetic({{"data", {"data", {5}, values}}}));
  dit::LayerWeights weights(values.size());
  const auto* src = static_cast<const float*>(file.at("data").data);
  for (size_t i = 0; i < values.size(); ++i)
    weights.add(i, std::to_string(i), src + i, sizeof(float));
  weights.reserve(file, nullptr, "single pass", SIZE_MAX, 0, true);
  CHECK(weights.device_bytes() == 2 * 256); // Each layer is aligned to 256 bytes.
  CHECK(!weights.cache_dense());
  weights.begin_pass(true);
  for (size_t i = 0; i < values.size(); ++i) {
    weights.acquire(i);
    float actual = 0;
    SLOPFAB_CUDA_CHECK(cudaMemcpy(&actual, weights.find(std::to_string(i)), sizeof(actual),
                                  cudaMemcpyDeviceToHost));
    CHECK(actual == values[i]);
    weights.finish();
  }
}

SLOPFAB_TEST_CATEGORY(layer_stream_sequential_overlap_and_restart, "synthetic") {
  using namespace slopfab;
  cuda::Stream compute;
  SafeTensors empty;
  dit::LayerPlan plan;
  plan.single_pass = true;
  std::promise<void> second;
  auto staged = second.get_future();
  std::array<int, 5> values{17, 29, 42, 63, 88};
  dit::LayerStream stream(compute.get(), empty, values.size(), sizeof(int), false, "encoder", plan);
  for (size_t i = 0; i < values.size(); ++i)
    stream.ranges[i].push_back({&values[i], 0, sizeof(int), false});
  stream.ranges[1][0].convert = [&](void* dst) {
    std::memcpy(dst, &values[1], sizeof(int));
    second.set_value();
  };
  stream.begin_sequential_pass();
  // The producer should reach layer 1 even before the first acquisition.
  CHECK(staged.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
  auto* first = stream.acquire(0);
  cuda::DeviceBuffer<int> result(values.size());
  SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(result.get(), first, sizeof(int), cudaMemcpyDeviceToDevice,
                                     compute.get()));
  // Interrupt before retiring layer 0. Restart must stop the blocked worker
  // and protect that last read, even when the new pass starts out of order.
  stream.begin_pass();
  for (int i : {1, 4, 3, 2}) {
    SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(result.get() + i, stream.acquire(i), sizeof(int),
                                       cudaMemcpyDeviceToDevice, compute.get()));
    stream.predict_next(i);
  }
  std::array<int, 5> actual{};
  result.copy_to_host(actual.data(), actual.size(), compute.get());
  compute.synchronize();
  CHECK(actual == values);
}

SLOPFAB_TEST_CATEGORY(layer_stream_sequential_error_and_cancellation, "synthetic") {
  using namespace slopfab;
  SafeTensors empty;
  dit::LayerPlan plan;
  plan.single_pass = true;
  int value = 42;
  for (bool cancel : {true, false}) {
    dit::LayerStream stream(nullptr, empty, 4, sizeof(int), false, "encoder", plan);
    for (auto& ranges : stream.ranges)
      ranges.push_back({&value, 0, sizeof(int), false});
    stream.ranges[2][0].convert = [](void*) { throw std::runtime_error("bad layer"); };
    stream.begin_sequential_pass();
    stream.acquire(0);
    if (cancel)
      continue;
    stream.predict_next(0);
    stream.acquire(1);
    stream.predict_next(1);
    bool rejected = false;
    try {
      stream.acquire(2);
    } catch (const std::runtime_error& error) {
      rejected = std::string(error.what()) == "bad layer";
    }
    CHECK(rejected);
  }
}

SLOPFAB_TEST_CATEGORY(layer_stream_corrects_wrong_predictions, "synthetic") {
  slopfab::cuda::Stream compute;
  slopfab::SafeTensors empty;
  std::array<int, 6> weights{11, 12, 13, 14, 15, 16};
  slopfab::dit::LayerStream stream(compute.get(), empty, weights.size(), sizeof(int), false, "test");
  for (size_t i = 0; i < weights.size(); ++i)
    stream.ranges[i].push_back({&weights[i], 0, sizeof(int), false});
  // Start with a miss, then revisit the older slot before another miss.
  // Delay synchronization until every reader is queued.
  const std::array<size_t, 9> actual{3, 4, 3, 1, 5, 0, 3, 4, 2};
  slopfab::cuda::DeviceBuffer<int> result(actual.size());
  stream.begin_pass();
  for (size_t i = 0; i < actual.size(); ++i) {
    auto* slot = stream.acquire(actual[i]);
    SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(result.get() + i, slot, sizeof(int),
                                       cudaMemcpyDeviceToDevice, compute.get()));
    stream.predict_next(actual[i]);
  }
  std::vector<int> observed(actual.size());
  result.copy_to_host(observed.data(), observed.size(), compute.get());
  compute.synchronize();
  for (size_t i = 0; i < actual.size(); ++i)
    CHECK(observed[i] == weights[actual[i]]);
}

SLOPFAB_TEST_CATEGORY(layer_stream_loads_first_then_retains_resident_slices, "synthetic") {
  slopfab::cuda::Stream compute;
  slopfab::SafeTensors empty;
  std::array<int, 5> weights{1, 2, 3, 4, 5};
  for (size_t keep : {2, 5}) {
    slopfab::dit::LayerPlan plan;
    for (size_t i = 0; i < keep; ++i)
      plan.retained.push_back((i + 1) * sizeof(int));
    plan.use_ram = true;
    slopfab::dit::LayerStream stream(compute.get(), empty, weights.size(), sizeof(int),
                                     false, "test", plan);
    const auto expected_bytes = (keep * (keep + 1) / 2 + (keep == 5 ? 0 : 2)) * sizeof(int);
    CHECK(stream.device_bytes() == expected_bytes);
    CHECK(stream.uploads() == 0);
    CHECK(stream.host_bytes() == 0);
    // Each range becomes available only when its layer can be predicted.
    stream.ranges[0].push_back({weights.data(), 0, sizeof(int), false});
    for (size_t pass = 0; pass < 2; ++pass) {
      stream.begin_pass();
      CHECK(stream.uploads() == (pass ? 5 : 1));
      for (size_t i = 0; i < weights.size(); ++i) {
        auto* slot = stream.acquire(i);
        int value = 0;
        SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(&value, slot, sizeof(value), cudaMemcpyDeviceToHost,
                                           compute.get()));
        compute.synchronize();
        CHECK(value == weights[i]);
        if (!pass && i + 1 < weights.size())
          stream.ranges[i + 1].push_back({&weights[i + 1], 0, sizeof(int), false});
        stream.predict_next(i);
      }
      CHECK(stream.uploads() == weights.size() + pass * (weights.size() - keep));
      CHECK(stream.host_bytes() == (weights.size() - keep) * sizeof(int));
    }
  }
}

SLOPFAB_TEST_CATEGORY(transformer_offloaded_session_weight_identity, "synthetic") {
  using namespace slopfab;
  GeneratePlan plan;
  plan.model.family = "h3";
  RunOptions options;
  std::vector<LoraSpec> adapters{{"a.safetensors", .5f}, {"b.safetensors", 1.f}};
  auto key = [&](const char* path, int device) {
    return generation::h3_weight_key(path, adapters, plan, options, device);
  };
  const auto base = key("model.safetensors", 0);
  plan.layout.num_text = 123;
  plan.layout.latent_width = 84;
  CHECK(key("model.safetensors", 0) == base);
  CHECK(key("other.safetensors", 0) != base);
  CHECK(key("model.safetensors", 1) != base);
  std::swap(adapters[0], adapters[1]);
  CHECK(key("model.safetensors", 0) != base);
  std::swap(adapters[0], adapters[1]);
  adapters[0].strength = .500001f;
  CHECK(key("model.safetensors", 0) != base);
  adapters[0].strength = .5f;
  plan.model.family = "ph3_image";
  CHECK(key("model.safetensors", 0) != base);
}

SLOPFAB_TEST_CATEGORY(transformer_sage2_auto_head_groups, "synthetic") {
  using namespace slopfab;
  auto cfg = tiny_config();
  cfg.num_attention_heads = 8;
  auto tensors = build_synthetic(cfg);
  for (auto& [name, tensor] : tensors)
    if (name.find("token_refiner.") == 0)
      tensor.dtype = DType::kBF16;
  const auto path = write_synthetic(tensors);
  const auto c = make_case(cfg, 8195, .31f);
  const auto adapter = std::filesystem::path(path).parent_path() / "head_group_lora.safetensors";
  const std::string key = "blocks.0.attn.qkv_proj";
  write_safetensors(adapter.string(),
                    {{key + ".lora_A.weight", {4, cfg.hidden_size},
                      make_data(4 * cfg.hidden_size, 134, .05f)},
                     {key + ".lora_B.weight", {3 * cfg.inner_dim(), 4},
                      make_data(12 * cfg.inner_dim(), 135, .05f)}});
  auto run = [&](Transformer& model) {
    model.prepare_text(c.prompt.data(), c.layout.num_text);
    model.prepare_sequence(c.layout, c.idx, c.pos);
    std::vector<float> result(c.video_rows.size() + c.audio_rows.size());
    model.forward(c.video_rows.data(), c.audio_rows.data(), c.rt, result.data(),
                  result.data() + c.video_rows.size());
    CHECK(all_finite(result));
    return result;
  };
  Transformer model;
  model.set_attention_mode(AttentionMode::kSage2);
  model.set_row_chunk(256);
  dit::TransformerLoadOptions load;
  load.headroom_bytes = 0;
  load.layout = &c.layout;
  SafeTensors file;
  file.open(path);
  LoraAdapters loras;
  loras.load({{adapter.string(), 1}}, file);
  model.load(file, cfg, &loras, load);
  const auto expected = run(model);
  const size_t full = model.debug_attention_scratch_bytes(c.layout);
  const size_t workspace = model.workspace_bytes();
  const size_t weights = model.weight_bytes();
  model.release_sequence();
  size_t free = 0, total = 0;
  cuda::memory_info(free, total);
  // The full path needs 88 MiB just for Q/K/V/output and Sage2 scratch.
  // Leave 64 MiB in addition to the already resident weights.
  load.headroom_bytes = free > (64u << 20) ? free - (64u << 20) : 0;
  CHECK(model.resume(file, load));
  CHECK(model.debug_attention_scratch_bytes(c.layout) < full);
  CHECK(run(model) == expected);
  CHECK(model.workspace_bytes() < workspace);
  model.release_sequence();
  load.headroom_bytes = 0;
  CHECK(model.resume(file, load));
  CHECK(model.debug_attention_scratch_bytes(c.layout) == full);
  CHECK(run(model) == expected);
  model.unload();
  Transformer resident;
  resident.set_attention_mode(AttentionMode::kSage2);
  resident.set_row_chunk(256);
  resident.load(file, cfg, &loras);
  CHECK(resident.weight_bytes() > weights);
  CHECK(run(resident) == expected);
  resident.unload();
  file.close();
  // load_file closes its reader before prepare_text. The temporary refiner
  // slot must still be able to fetch both blocks from the retained mapping.
  model.load_file(path, cfg, &loras, load);
  CHECK(run(model) == expected);
  model.unload();
  model.load_file(path, cfg, nullptr, load);
  CHECK(run(model) != expected);
  model.unload();
  std::filesystem::remove(adapter);
  std::filesystem::remove(path);
}

SLOPFAB_TEST_CATEGORY(transformer_offloaded_reuse_between_sequences, "synthetic") {
  auto cfg = tiny_config();
  cfg.num_layers = 5;
  const auto path = write_synthetic(build_synthetic(cfg));
  slopfab::SafeTensors st;
  st.open(path);
  const auto first = make_case(cfg, 259, .31f);
  const auto second = make_case(cfg, 131, .27f);
  auto run = [](Transformer& model, const auto& c) {
    model.prepare_text(c.prompt.data(), c.layout.num_text);
    model.prepare_sequence(c.layout, c.idx, c.pos);
    std::vector<float> video(c.video_rows.size()), audio(c.audio_rows.size());
    model.forward(c.video_rows.data(), c.audio_rows.data(), c.rt, video.data(), audio.data());
    video.insert(video.end(), audio.begin(), audio.end());
    return video;
  };
  slopfab::dit::TransformerLoadOptions load;
  load.headroom_bytes = 0;
  load.layout = &second.layout;
  Transformer fresh;
  fresh.load(st, cfg, nullptr, load);
  const auto expected = run(fresh, second);
  for (int streamed : {0, 2, 5}) {
    Transformer model;
    load.offload_blocks = streamed;
    load.layout = &first.layout;
    model.load(st, cfg, nullptr, load);
    run(model, first);
    const auto host = model.offloaded_host_bytes();
    CHECK(model.layer_uploads() == 5);
    model.release_sequence();
    load.layout = &second.layout;
    CHECK(model.resume(st, load));
    CHECK(model.offloaded_host_bytes() == host);
    CHECK(run(model, second) == expected);
    // Two streamed blocks fit in the FIFO and survive the sequence change.
    CHECK(model.layer_uploads() == (streamed == 5 ? 10 : 5));
    model.release_sequence();
    model.make_room(SIZE_MAX);
    CHECK(model.resume(st, load));
    CHECK(model.offloaded_host_bytes() == host);
    CHECK(run(model, second) == expected);
    CHECK(model.layer_uploads() == (streamed == 5 ? 15 : 10 - streamed));
    model.release_sequence();
    CHECK(model.workspace_bytes() == 0);
    if (streamed == 2 && !std::getenv("SLOPFAB_DIRECTSTORAGE")) {
      // Moving the boundary by one must preserve the first two layers.
      // All three suffix blocks miss when traversing the two-slot FIFO.
      const size_t before = model.layer_uploads();
      load.offload_blocks = 3;
      CHECK(model.resume(st, load));
      CHECK(run(model, second) == expected);
      CHECK(model.layer_uploads() - before == 3);
      model.release_sequence();
    }
    load.offload_blocks = streamed == 0 ? 5 : 0;
    CHECK(model.resume(st, load));
    CHECK(model.offloaded_blocks() == size_t(load.offload_blocks));
    if (!load.offload_blocks)
      CHECK(model.offloaded_host_bytes() == 0);
    CHECK(run(model, second) == expected);
  }
  st.close();
  std::filesystem::remove(path);
}

SLOPFAB_TEST_CATEGORY(transformer_offloaded_blocks_match_resident, "synthetic") {
  auto cfg = tiny_config();
  cfg.num_layers = 6;
  const auto weights = build_synthetic(cfg);
  const std::string path = write_synthetic(weights);
  const auto adapter_path =
      std::filesystem::temp_directory_path() / "slopfab_streamed_lora.safetensors";
  std::vector<slopfab::TensorWrite> adapters;
  for (int block = 0; block < cfg.num_layers; ++block) {
    for (const char* suffix : {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"}) {
      const std::string name = "blocks." + std::to_string(block) + "." + suffix;
      const auto& shape = weights.at(name + ".weight").shape;
      adapters.push_back({name + ".lora_A.weight",
                          {4, shape[1]},
                          make_data(size_t(4 * shape[1]), 7300 + block, .05f)});
      adapters.push_back({name + ".lora_B.weight",
                          {shape[0], 4},
                          make_data(size_t(4 * shape[0]), 7400 + block, .05f)});
    }
  }
  slopfab::write_safetensors(adapter_path.string(), adapters);
  auto run = [&](int offload, bool cache) {
    slopfab::SafeTensors st;
    st.open(path);
    slopfab::LoraAdapters loras;
    loras.load({{adapter_path.string(), 1}}, st);
    Transformer model;
    slopfab::dit::TransformerLoadOptions load;
    load.offload_blocks = offload;
    load.headroom_bytes = 0;
    model.load(st, cfg, &loras, load);
    CHECK(model.offloaded_blocks() == size_t(offload));
    const auto* limit = std::getenv("SLOPFAB_LAYER_RAM_MIB");
    if (!offload || (limit && std::string(limit) == "0"))
      CHECK(model.offloaded_host_bytes() == 0);
    // The streamer owns its bytes after both source objects are released.
    st.close();
    loras = slopfab::LoraAdapters();
    model.set_row_chunk(128);
    if (cache) {
      slopfab::dit::BlockCacheConfig bc;
      bc.span = 3;
      bc.interval = 2;
      bc.warmup = 2;
      model.set_block_cache(bc, 6);
    }
    std::vector<float> result;
    for (int text : {259, 131}) {
      const auto c = make_case(cfg, text, .31f);
      model.prepare_text(c.prompt.data(), c.layout.num_text);
      model.prepare_sequence(c.layout, c.idx, c.pos);
      for (int step = 0; step < 6; ++step) {
        model.set_denoise_step(step);
        std::vector<float> video(c.video_rows.size()), audio(c.audio_rows.size());
        model.forward(c.video_rows.data(), c.audio_rows.data(), c.rt, video.data(), audio.data());
        result.insert(result.end(), video.begin(), video.end());
        result.insert(result.end(), audio.begin(), audio.end());
      }
    }
    CHECK(all_finite(result));
    if (cache)
      CHECK(model.block_cache_reused() > 0);
    const size_t bytes = model.weight_bytes();
    model.unload();
    CHECK(model.weight_bytes() == 0);
    CHECK(model.offloaded_blocks() == 0);
    CHECK(model.offloaded_host_bytes() == 0);
    return std::make_pair(result, bytes);
  };
  for (bool cache : {false, true}) {
    const auto resident = run(0, cache);
    for (int offload : {1, 5, 6}) {
      const auto streamed = run(offload, cache);
      CHECK_CLOSE(resident.first, streamed.first, 0.0,
                  "streamed blocks/LoRA preserve repeated and cached forwards");
      if (offload > 2)
        CHECK(streamed.second < resident.second);
    }
  }
  std::filesystem::remove(path);
  std::filesystem::remove(adapter_path);
}

SLOPFAB_TEST_CATEGORY(transformer_offloaded_overlay_outlives_sources, "synthetic") {
  using namespace slopfab;
  auto cfg = tiny_config();
  cfg.num_layers = 5;
  auto tensors = build_synthetic(cfg);
  for (int i = 0; i < cfg.num_layers; ++i)
    tensors.at("blocks." + std::to_string(i) + ".attn.qkv_proj.weight").dtype =
        i % 2 ? DType::kBF16 : DType::kF16;
  const auto path = write_synthetic(tensors);
  const Case c = make_case(cfg, 5, .31f);
  auto evaluate = [&](int offload, bool use_base) {
    Transformer model;
    {
      SafeTensors base;
      base.open(path);
      auto views = base.tensors();
      auto& replaced = views.at("blocks.2.mlp.fc1.weight");
      const auto values = make_data(size_t(replaced.numel()), 5123, .04f);
      replaced.data = values.data();
      replaced.dtype = DType::kF32;
      replaced.nbytes = values.size() * sizeof(float);
      auto overlay = SafeTensors::borrowed(std::move(views), {}, path);
      dit::TransformerLoadOptions load;
      load.overlay_base = use_base ? &base : nullptr;
      load.offload_blocks = offload;
      model.load(overlay, cfg, nullptr, load);
    }
    model.prepare_text(c.prompt.data(), c.layout.num_text);
    model.prepare_sequence(c.layout, c.idx, c.pos);
    std::vector<float> result(c.video_rows.size() + c.audio_rows.size());
    model.forward(c.video_rows.data(), c.audio_rows.data(), c.rt, result.data(),
                  result.data() + c.video_rows.size());
    CHECK(all_finite(result));
    return result;
  };
  const auto eager = evaluate(0, false);
  CHECK(evaluate(0, true) == eager);
  CHECK(evaluate(cfg.num_layers, true) == eager);
  std::filesystem::remove(path);
}

SLOPFAB_TEST_CATEGORY(transformer_wrapped_checkpoint_matches_unwrapped, "synthetic") {
  const TransformerConfig cfg = tiny_config();
  const Tensors tensors = build_synthetic(cfg);
  const Case c = make_case(cfg, 5, 0.31f);
  auto evaluate = [&](const Tensors& weights, bool interleaved = false) {
    const std::string path = write_synthetic(
        weights, interleaved
                     ? std::map<std::string, std::string>{{"source", "Viggle/Viggle-Animate"},
                                                          {"qkv_layout", "interleaved"}}
                     : std::map<std::string, std::string>{});
    slopfab::SafeTensors st;
    st.open(path);
    Transformer model;
    slopfab::dit::TransformerLoadOptions load;
    if (interleaved)
      load.offload_blocks = cfg.num_layers;
    model.load(st, cfg, nullptr, load);
    st.close();
    model.prepare_text(c.prompt.data(), c.layout.num_text);
    model.prepare_sequence(c.layout, c.idx, c.pos);
    std::vector<float> result(c.video_rows.size() + c.audio_rows.size());
    model.forward(c.video_rows.data(), c.audio_rows.data(), c.rt, result.data(),
                  result.data() + c.video_rows.size());
    CHECK(all_finite(result));
    return result;
  };
  const auto expected = evaluate(tensors);
  Tensors wrapped;
  for (const auto& kv : tensors) {
    auto tensor = kv.second;
    tensor.name = "model.diffusion_model." + tensor.name;
    wrapped.emplace(tensor.name, std::move(tensor));
  }
  CHECK(expected == evaluate(wrapped));
  Tensors viggle = tensors;
  for (auto& kv : viggle) {
    auto& tensor = kv.second;
    if (tensor.name.find(".attn.qkv_proj.weight") == std::string::npos || tensor.shape.size() != 2)
      continue;
    const auto original = tensor.data;
    const int cols = int(tensor.shape[1]);
    size_t dst = 0;
    for (int head = 0; head < cfg.num_attention_heads; ++head)
      for (int part = 0; part < 3; ++part)
        for (int channel = 0; channel < cfg.attention_head_dim; ++channel)
          for (int col = 0; col < cols; ++col)
            tensor.data[dst++] =
                original[size_t(part * cfg.inner_dim() + head * cfg.attention_head_dim + channel) *
                             cols +
                         col];
  }
  CHECK(expected == evaluate(viggle, true));
}

SLOPFAB_TEST_CATEGORY(transformer_viggle_lora_targets_reach_forward, "synthetic") {
  const auto cfg = tiny_config();
  const auto tensors = build_synthetic(cfg);
  const auto c = make_case(cfg, 259, .31f);
  const auto adapter_path =
      std::filesystem::temp_directory_path() / "slopfab_viggle_cuda_lora.safetensors";
  auto evaluate = [&](const Tensors& weights, const std::vector<slopfab::TensorWrite>& adapter,
                      bool compact = true) {
    slopfab::SafeTensors base;
    base.open(write_synthetic(weights));
    slopfab::LoraAdapters loras;
    if (!adapter.empty()) {
      slopfab::write_safetensors(adapter_path.string(), adapter);
      loras.load({{adapter_path.string(), 1}}, base);
    }
    Transformer model;
    model.load(base, cfg, &loras);
    model.set_row_chunk(128);
    model.set_query_chunking(compact);
    model.prepare_text(c.prompt.data(), c.layout.num_text);
    model.prepare_sequence(c.layout, c.idx, c.pos);
    std::vector<float> result(c.video_rows.size() + c.audio_rows.size());
    model.forward(c.video_rows.data(), c.audio_rows.data(), c.rt, result.data(),
                  result.data() + c.video_rows.size());
    CHECK(all_finite(result));
    return result;
  };
  const auto baseline = evaluate(tensors, {});

  struct Target {
    const char* source;
    const char* native;
    int part;
  };

  for (const Target& target : std::vector<Target>{
           {"proj_in", "video_patch_proj", -1},
           {"proj_out", "final_layer.video_out", -1},
           {"transformer_blocks.0.attn.to_q", "blocks.0.attn.qkv_proj", 0},
           {"transformer_blocks.0.attn.to_k", "blocks.0.attn.qkv_proj", 1},
           {"transformer_blocks.0.attn.to_v", "blocks.0.attn.qkv_proj", 2},
           {"transformer_blocks.0.attn.to_out.0", "blocks.0.attn.out_proj", -1},
           {"transformer_blocks.0.ff.net.0.proj", "blocks.0.mlp.fc1", -1},
           {"transformer_blocks.0.ff.net.2", "blocks.0.mlp.fc2", -1},
           {"blocks.0.adaln_proj.linear", "blocks.0.adaln_proj.linear", -1},
           {"final_layer.adaln_proj.linear", "final_layer.adaln_proj.linear", -1}}) {
    const auto& weight = tensors.at(std::string(target.native) + ".weight");
    const int in = int(weight.shape[1]), out = int(weight.shape[0]) / (target.part < 0 ? 1 : 3);
    constexpr int rank = 16;
    const auto a = make_data(size_t(rank) * in, 893, .25f);
    const auto b = make_data(size_t(out) * rank, 981, .25f);
    const auto actual =
        evaluate(tensors, {{std::string(target.source) + ".lora_A.weight", {rank, in}, a},
                           {std::string(target.source) + ".lora_B.weight", {out, rank}, b}});
    CHECK_CLOSE(actual,
                evaluate(tensors,
                         {{std::string(target.source) + ".lora_A.weight", {rank, in}, a},
                          {std::string(target.source) + ".lora_B.weight", {out, rank}, b}},
                         false),
                0.0, "compact attention preserves LoRA contributions");
    CHECK_MSG(actual != baseline, "%s update did not reach forward", target.source);
    if (std::string(target.source).compare(0, 5, "proj_") == 0 ||
        std::string(target.source).find("adaln_proj") != std::string::npos) {
      auto merged = tensors;
      auto& w = merged.at(std::string(target.native) + ".weight").data;
      for (int row = 0; row < out; ++row)
        for (int col = 0; col < in; ++col) {
          double delta = 0;
          for (int r = 0; r < rank; ++r)
            delta += double(b[row * rank + r]) * a[r * in + col];
          w[row * in + col] = float(double(w[row * in + col]) + delta);
        }
      CHECK(actual == evaluate(merged, {}));
    } else {
      auto native_b = b;
      if (target.part >= 0) {
        native_b.assign(size_t(out) * 3 * rank, 0);
        std::copy(b.begin(), b.end(), native_b.begin() + size_t(target.part) * out * rank);
      } else if (std::string(target.native) == "blocks.0.mlp.fc1") {
        std::rotate(native_b.begin(), native_b.begin() + native_b.size() / 2, native_b.end());
      }
      CHECK(actual ==
            evaluate(tensors, {{std::string(target.native) + ".lora_A.weight", {rank, in}, a},
                               {std::string(target.native) + ".lora_B.weight",
                                {weight.shape[0], rank},
                                native_b}}));
    }
  }
  std::filesystem::remove(adapter_path);
}

SLOPFAB_TEST_CATEGORY(transformer_load_pruned_adaln_basis_and_mean, "synthetic") {
  const auto cfg = tiny_config();
  auto tensors = build_synthetic(cfg);
  put(tensors, "adaln_basis", {cfg.adaln_rank, cfg.timestep_embed_dim},
      std::vector<float>(cfg.adaln_rank * cfg.timestep_embed_dim));
  put(tensors, "adaln_mean", {cfg.timestep_embed_dim}, std::vector<float>(cfg.timestep_embed_dim));
  Transformer model;
  const auto path = write_synthetic(tensors);
  model.load_file(path, cfg);
  model.unload();
  auto rejects_basis = [&] {
    write_synthetic(tensors);
    try {
      model.load_file(path, cfg);
      return false;
    } catch (const std::runtime_error& e) {
      return std::string(e.what()).find("adaln_basis") != std::string::npos;
    }
  };
  tensors.at("adaln_basis").shape = {cfg.timestep_embed_dim, cfg.adaln_rank};
  CHECK(rejects_basis());
  tensors.erase("adaln_basis");
  CHECK(rejects_basis());
  std::filesystem::remove(path);
}

SLOPFAB_TEST_CATEGORY(transformer_load_rejects_bad_shapes, "synthetic") {
  const TransformerConfig cfg = tiny_config();
  Tensors tensors = build_synthetic(cfg);
  // A qkv_proj that is 2*inner rows instead of 3*inner is exactly what a port
  // that forgot `v` would produce, and it must not load.
  tensors["blocks.0.attn.qkv_proj.weight"].shape = {2 * cfg.inner_dim(), cfg.hidden_size};
  tensors["blocks.0.attn.qkv_proj.weight"].data.resize(static_cast<size_t>(2 * cfg.inner_dim()) *
                                                       cfg.hidden_size);
  const std::string path = write_synthetic(tensors);

  slopfab::SafeTensors st;
  st.open(path);
  Transformer model;
  bool threw = false;
  std::string message;
  try {
    model.load(st, cfg);
  } catch (const std::exception& e) {
    threw = true;
    message = e.what();
  }
  CHECK(threw);
  CHECK_MSG(message.find("blocks.0.attn.qkv_proj.weight") != std::string::npos,
            "load error does not name the offending tensor: %s", message.c_str());

  st.close();
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

SLOPFAB_TEST_CATEGORY(transformer_reference_cache_mixed_replay, "synthetic") {
  using namespace slopfab;
  auto cfg = tiny_config();
  cfg.hidden_size = 256;
  const auto path = write_synthetic(build_synthetic(cfg));
  // Audio occurs both before and between visual spans. Reference boundaries
  // cut through 128-row chunks and the final target is shorter than one tile.
  const auto packed = dit::build_ref2va_packed_sequence({1, 1, 1, 1, 1},
      {{dit::ReferenceKind::kAudio, 0, 0, 0, 7},
       {dit::ReferenceKind::kImage, 1, 12, 12, 0},
       {dit::ReferenceKind::kVideo, 7, 16, 16, 5}}, 2, 4, 4, 3);
  const auto& l = packed.layout;
  const auto& idx = packed.indices;
  CHECK(dit::ReferenceCache::slot_bytes(l, 256, 2) == 0);
  CHECK(dit::ReferenceCache::slot_bytes(tiny_layout(), 256, 6) == 0);
  CHECK(dit::ReferenceCache::slot_bytes(l, 256, 6) == 18 * 4096);
  auto prompt = make_data(size_t(l.num_text) * cfg.text_dim, 673, 1.f);
  auto video = make_data(idx.video.size() * cfg.video_patch_dim(), 721, 1.f);
  auto audio = make_data(idx.audio.size() * cfg.audio_in_channels, 701, 1.f);
  const auto rt = dit::build_row_timesteps(l, idx, .62f, .37f, .999f, 1.f);
  Transformer model;
  model.set_row_chunk(128);
  model.set_attention_mode(AttentionMode::kFlash2);
  dit::TransformerLoadOptions load;
  load.layout = &l;
  load.reference_cache_steps = 6;
  load.offload_blocks = cfg.num_layers;
  model.load_file(path, cfg, nullptr, load);
  model.prepare_text(prompt.data(), l.num_text);
  auto prepare = [&] { model.prepare_sequence(l, idx, packed.position_ids); };
  auto run = [&](int step) {
    std::vector<float> v(video.size()), a(audio.size());
    model.set_denoise_step(step);
    model.forward(video.data(), audio.data(), rt, v.data(), a.data());
    CHECK(all_finite(v));
    CHECK(all_finite(a));
    std::vector<float> targets(v.end() - size_t(l.num_video_rows) * cfg.video_patch_dim(), v.end());
    targets.insert(targets.end(), a.end() - size_t(l.num_audio_rows) * cfg.audio_in_channels, a.end());
    return targets;
  };
  prepare();
  const auto full = run(0);
  CHECK(run(1) == full);
  const auto replay = run(2);
  CHECK(replay != full);
  std::fill_n(video.begin(), size_t(l.num_condition_video) * cfg.video_patch_dim(), .5f);
  std::fill_n(audio.begin(), size_t(l.num_condition_audio) * cfg.audio_in_channels, -.5f);
  CHECK(run(2) == replay);
  const auto refreshed = run(3);
  CHECK(refreshed != full);
  CHECK(run(4) != replay);
  auto target = run(4);
  video.back() += 10;
  CHECK(run(5) != target);
  video.back() -= 10;
  prepare();
  CHECK(run(2) == refreshed);
  CHECK(run(0) == refreshed);
  model.unload();
  std::filesystem::remove(path);
}
