#include "harness.h"
#include "../src/dit/layer_stream.h"
#include "../src/moss/runtime.cuh"
#include "../src/music/ace.cuh"
#include "slopfab/safetensors_write.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <numeric>
#include <thread>

namespace {
using namespace slopfab;
using namespace slopfab::moss;

bool have_cuda() {
  if (cuda::device_count() > 0)
    return true;
  SKIP_UNSUPPORTED_HARDWARE("CUDA required");
  return false;
}

__global__ void fill_values(uint32_t* p, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    p[i] = uint32_t(i);
}

__global__ void increment_values(uint32_t* p, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    ++p[i];
}
}

SLOPFAB_TEST_CATEGORY(transformer_offloaded_named_audio_layers, "synthetic") {
  if (!have_cuda())
    return;
  const auto path = std::filesystem::temp_directory_path() / "slopfab_named_audio.safetensors";
  // An odd size across the in-place widening boundary exercises both tiles.
  constexpr int n = (1 << 20) + 17;
  std::vector<TensorWrite> tensors;
  for (int i = 0; i < 4; ++i) {
    std::vector<float> values(n);
    for (int j = 0; j < n; ++j)
      values[j] = float((j % 193) - 96 + i) / 8;
    tensors.push_back({"audio." + std::to_string(i) + ".weight", {n}, std::move(values),
                       i == 0 ? DType::kF32 : i == 1 ? DType::kBF16 : DType::kF16});
  }
  auto wrapped = tensors;
  for (auto& t : wrapped)
    t.name = "model.diffusion_model." + t.name;
  write_safetensors(path.string(), wrapped);
  {
    Runtime rt(path.string());
    std::vector<float> got(n);
    for (int pass = 0; pass < 2; ++pass) {
      rt.begin_layers("audio.", 4, "test audio", true, 3, true);
      for (int i : {3, 1, 2, 0}) {
        rt.acquire_layer(i);
        const auto* weight = rt.float_weight(tensors[i].name);
        SLOPFAB_CUDA_CHECK(cudaMemcpy(got.data(), weight, n * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(got == tensors[i].data);
        rt.finish_layer();
      }
    }
    rt.release_prefix("audio.");
    rt.prefetch_layers("audio.", 4, "prefetched audio", true);
    // Repeat the middle of the stack, as ACE does. The staging suite runs
    // this same test with zero retention and two reusable device slots.
    constexpr int visits[] = {0, 1, 2, 1, 2, 3};
    for (int pass = 0; pass < 2; ++pass) {
      rt.begin_layers("audio.", 4, "prefetched audio", true);
      for (size_t j = 0; j < std::size(visits); ++j) {
        int i = visits[j];
        rt.acquire_layer(i, j + 1 < std::size(visits) ? visits[j + 1] : 4);
        const auto* weight = rt.float_weight(tensors[i].name);
        SLOPFAB_CUDA_CHECK(cudaMemcpy(got.data(), weight, n * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(got == tensors[i].data);
        rt.finish_layer();
      }
    }
    rt.release_prefix("audio.");
    // Destruction must join the producer even when no layer was consumed.
    rt.prefetch_layers("audio.", 4, "cancelled audio", true);
    rt.release_prefix("audio.");

    // YuE2 and MiniMax stage blocks starting at 1, after the input convolution.
    rt.prefetch_layers("audio.", 3, "one-based audio", true, 1);
    rt.begin_layers("audio.", 3, "one-based audio", true, 1);
    for (int i = 1; i <= 3; ++i) {
      rt.acquire_layer(i, i + 1);
      auto* weight = rt.float_weight(tensors[i].name);
      SLOPFAB_CUDA_CHECK(cudaMemcpy(got.data(), weight, n * sizeof(float), cudaMemcpyDeviceToHost));
      CHECK(got == tensors[i].data);
      rt.finish_layer();
    }
    rt.release_prefix("audio.");

    // Emulate Music3 with room for the original stack but no dense copy.
    dit::LayerWeights resident(1);
    resident.add_float(0, "weight", rt.checkpoint.at(tensors[0].name));
    if (resident.reserve(rt.checkpoint, nullptr, "compact audio", size_t(-1), size_t(-1), false, true)) {
      CHECK(!resident.cache_dense());
      resident.prefetch_resident();
      for (int pass = 0; pass < 2; ++pass) {
        resident.begin_pass();
        resident.acquire(0, 1);
        SLOPFAB_CUDA_CHECK(cudaMemcpy(got.data(), resident.find("weight"), n * sizeof(float),
                                      cudaMemcpyDeviceToHost));
        CHECK(got == tensors[0].data);
        resident.finish();
      }
    }

    // The second layer cannot finish until the first is accessible. Its
    // conversion failure must reach the consumer, not escape the worker.
    std::promise<void> consumed;
    auto gate = consumed.get_future();
    dit::LayerWeights weights(2);
    weights.add_float(0, "first", rt.checkpoint.at(tensors[0].name));
    weights.add(1, "second", nullptr, sizeof(float), [&](void*) {
      if (gate.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
        throw std::runtime_error("first layer blocked on second");
      throw std::runtime_error("conversion failed");
    });
    if (weights.reserve(rt.checkpoint, nullptr, "failure test", size_t(-1), 0, false, true)) {
      weights.prefetch_resident();
      weights.begin_pass();
      weights.acquire(0);
      CHECK(weights.find("first") != nullptr);
      consumed.set_value();
      bool rejected = false;
      try {
        weights.finish();
        weights.acquire(1);
      } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()) == "conversion failed";
      }
      CHECK(rejected);
    }
  }
  std::filesystem::remove(path);
}

SLOPFAB_TEST_CATEGORY(ace_music_recurrent_graph_matches_eager, "checkpoint") {
  if (!have_cuda())
    return;
  const auto* path = std::getenv("SLOPFAB_ACE_CHECKPOINT");
  if (!path || !*path) {
    SKIP_MISSING_FIXTURE("set SLOPFAB_ACE_CHECKPOINT to the ACE Music v1 Flash bundle");
    return;
  }
  RunOptions options;
  music::Progress progress(options);
  Runtime rt(path);
  rt.cache_dense_weights = true;
  auto decode = [&](bool capture) {
    TemporaryBufferScope buffers;
    music::ace::LanguageModel model{rt, progress, 32};
    model.logits({12, 73, 230, 991, 37}, false);
    if (capture) {
      const bool eligible = rt.can_capture_layers() && !std::getenv("SLOPFAB_ACE_NO_GRAPHS");
      model.prepare_decode();
      CHECK(bool(model.graphs) == eligible);
    }
    // Alternate head ranges while the attention prefix and recurrent state grow.
    std::vector<std::vector<float>> outputs;
    for (int i = 0; i < 10; ++i)
      outputs.push_back(model.logits({i % 2 ? music::ace::music_start + i : i}, i % 2 == 0));
    return outputs;
  };
  const auto expected = decode(false);
  rt.release_prefix(music::ace::lm);
  rt.prefetch_layers(music::ace::lm + "layers.", 24, "ACE language model");
  CHECK(decode(true) == expected);
}

SLOPFAB_TEST_CATEGORY(music_cuda_pool_reuse_and_scope_lifetime, "synthetic") {
  if (!have_cuda())
    return;
  CHECK(!temporary_buffer_pool(TemporaryBufferKind::kActivation));
  TemporaryBuffer<uint32_t> survivor;
  std::weak_ptr<cuda::ReferenceBufferPool> weak;
  constexpr size_t count = 1 << 18;
  {
    TemporaryBufferScope scope;
    weak = scope.activations();
    uint32_t* pointer;
    {
      TemporaryBuffer<uint32_t> first(count);
      pointer = first.get();
      fill_values<<<int((count + 255) / 256), 256>>>(pointer, count);
      SLOPFAB_CUDA_CHECK(cudaGetLastError());
    }
    survivor = TemporaryBuffer<uint32_t>(count);
    CHECK(survivor.get() == pointer);
    CHECK(scope.activations()->allocations() == 1);
    increment_values<<<int((count + 255) / 256), 256>>>(survivor.get(), count);
    SLOPFAB_CUDA_CHECK(cudaGetLastError());
    TemporaryBuffer<uint32_t> concurrent(count);
    CHECK(concurrent.get() != survivor.get());
    CHECK(scope.activations()->allocations() == 2);
    TemporaryBuffer<uint32_t> scratch(count, TemporaryBufferKind::kScratch);
    CHECK(scratch.get() != survivor.get());
    CHECK(scope.temporaries()->allocations() == 1);
    bool other_thread_has_pool = true;
    std::thread thread([&] {
      other_thread_has_pool = bool(temporary_buffer_pool(TemporaryBufferKind::kActivation));
    });
    thread.join();
    CHECK(!other_thread_has_pool);
    try {
      TemporaryBufferScope nested;
      CHECK(temporary_buffer_pool(TemporaryBufferKind::kActivation) != scope.activations());
      throw std::runtime_error("exercise unwind");
    } catch (const std::runtime_error&) {
    }
    CHECK(temporary_buffer_pool(TemporaryBufferKind::kActivation) == scope.activations());
  }
  CHECK(!temporary_buffer_pool(TemporaryBufferKind::kActivation));
  CHECK(!weak.expired());
  std::vector<uint32_t> actual(count);
  SLOPFAB_CUDA_CHECK(
      cudaMemcpy(actual.data(), survivor.get(), survivor.nbytes(), cudaMemcpyDeviceToHost));
  std::vector<uint32_t> expected(count);
  std::iota(expected.begin(), expected.end(), uint32_t(1));
  CHECK(actual == expected);
  TemporaryBuffer<uint32_t> moved(std::move(survivor));
  CHECK(survivor.empty());
  CHECK(moved.size() == count);
  {
    TemporaryBufferScope other;
    TemporaryBuffer<uint32_t> target(count);
    target = std::move(moved);
    CHECK(moved.empty());
    CHECK(!weak.expired());
  }
  CHECK(weak.expired());
  {
    TemporaryBufferScope scope;
    scope.activations()->retain_addresses();
    TemporaryBuffer<uint32_t> small(32);
    auto* address = small.get();
    small = {};
    TemporaryBuffer<uint32_t> large(count);
    TemporaryBuffer<uint32_t> again(32);
    CHECK(again.get() == address);
    CHECK(scope.activations()->allocations() == 2);
  }
}

SLOPFAB_TEST_CATEGORY(music_cuda_pool_preserves_projection_and_attention, "synthetic") {
  if (!have_cuda())
    return;
  auto path = std::filesystem::temp_directory_path() /
              ("slopfab_music_cuda_pool_" +
               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
               ".safetensors");

  struct Cleanup {
    std::filesystem::path path;

    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  } cleanup{path};

  const int heads = 4, kv_heads = 2, dim = 128, rows = 3, keys = 317;
  auto values = [](size_t size, int modulus) {
    std::vector<float> v(size);
    for (size_t i = 0; i < size; ++i)
      v[i] = float(int(i % modulus) - modulus / 2) / 32;
    return v;
  };
  write_safetensors(
      path.string(),
      {{"proj.weight", {heads * dim, heads * dim}, values(size_t(heads * dim) * heads * dim, 13)},
       {"proj.bias", {heads * dim}, values(heads * dim, 7)}});
  Runtime rt(path.string());
  rt.cache_dense_weights = true;
  auto q = from_host(values(rows * heads * dim, 17), rows, heads * dim);
  auto k = from_host(values(keys * kv_heads * dim, 11), keys, kv_heads * dim);
  auto v = from_host(values(keys * kv_heads * dim, 19), keys, kv_heads * dim);
  const auto projection = to_host(rt.project(q, "proj"));
  const auto bf_attention = to_host(rt.attend(q, k, v, heads, kv_heads));
  const auto fp_attention = to_host(rt.attend(q, k, v, heads, kv_heads, false, true));
  Tensor survivor;
  std::weak_ptr<cuda::ReferenceBufferPool> weak;
  {
    TemporaryBufferScope scope;
    weak = scope.activations();
    // Repeat with asynchronous intermediates to expose premature reuse.
    for (int repeat = 0; repeat < 4; ++repeat) {
      CHECK(to_host(rt.project(q, "proj")) == projection);
      CHECK(to_host(rt.attend(q, k, v, heads, kv_heads)) == bf_attention);
      CHECK(to_host(rt.attend(q, k, v, heads, kv_heads, false, true)) == fp_attention);
      survivor = activate(slice(rt.project(q, "proj"), 0, dim));
    }
  }
  CHECK(!weak.expired());
  CHECK(to_host(survivor) == to_host(activate(slice(rt.project(q, "proj"), 0, dim))));
  survivor = Tensor();
  CHECK(weak.expired());
}

SLOPFAB_TEST_CATEGORY(music_cuda_batched_decode_attention, "synthetic") {
  if (!have_cuda())
    return;
  auto path = std::filesystem::temp_directory_path() /
              ("slopfab_music_decode_" +
               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
               ".safetensors");

  struct Cleanup {
    std::filesystem::path path;

    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  } cleanup{path};

  write_safetensors(path.string(), {{"unused", {1}, {0}}});
  Runtime rt(path.string());
  constexpr int dim = 128, kv_heads = 8;
  const auto bf = [](float x) {
    return __bfloat162float(__float2bfloat16(x));
  };
  for (int heads : {16, 32})
    for (int keys : {17, 317, 1025}) {
      auto qvalues = test::make_data(heads * dim, 17, .5f);
      auto kvalues = test::make_data((keys + 7) * kv_heads * dim, 29, .5f);
      auto vvalues = test::make_data((keys + 7) * kv_heads * dim, 43, .5f);
      for (auto* values : {&qvalues, &kvalues, &vvalues})
        for (auto& value : *values)
          value = bf(value);
      // Poison unused capacity: neither path may attend past the live prefix.
      std::fill(kvalues.begin() + size_t(keys) * kv_heads * dim, kvalues.end(), 100.f);
      std::fill(vvalues.begin() + size_t(keys) * kv_heads * dim, vvalues.end(), 100.f);
      auto q = from_host(qvalues, 1, heads * dim);
      auto k = from_host(kvalues, keys + 7, kv_heads * dim);
      auto v = from_host(vvalues, keys + 7, kv_heads * dim);
      k.rows = v.rows = keys;
      const auto original = to_host(rt.attend(q, k, v, heads, kv_heads));
      std::vector<float> expected(heads * dim);
      for (int head = 0; head < heads; ++head) {
        int kh = head / (heads / kv_heads);
        std::vector<double> probabilities(keys);
        double sum = 0;
        for (int row = 0; row < keys; ++row) {
          double score = 0;
          for (int c = 0; c < dim; ++c)
            score +=
                double(qvalues[head * dim + c]) * kvalues[(size_t(row) * kv_heads + kh) * dim + c];
          sum += (probabilities[row] = std::exp(score / std::sqrt(double(dim))));
        }
        for (auto& p : probabilities)
          p = bf(float(p / sum));
        for (int c = 0; c < dim; ++c) {
          double output = 0;
          for (int row = 0; row < keys; ++row)
            output += probabilities[row] * vvalues[(size_t(row) * kv_heads + kh) * dim + c];
          expected[head * dim + c] = bf(float(output));
        }
      }
      TemporaryBufferScope scope;
      std::vector<float> previous;
      for (int repeat = 0; repeat < 4; ++repeat) {
        auto actual = to_host(rt.attend(q, k, v, heads, kv_heads));
        if (repeat)
          CHECK(actual == previous);
        else {
          double error = 0, energy = 0;
          float maximum = 0;
          int different = 0;
          for (size_t i = 0; i < actual.size(); ++i) {
            double delta = double(actual[i]) - original[i];
            error += delta * delta;
            energy += double(original[i]) * original[i];
            maximum = std::max(maximum, float(std::abs(delta)));
            different += actual[i] != original[i];
          }
          std::printf("decode H=%d KV=%d K=%d: different=%d max_abs=%.8g relative_rms=%.8g\n",
                      heads, kv_heads, keys, different, maximum, std::sqrt(error / energy));
          CHECK_CLOSE_REL(original, actual, .001, .01, "batched vs per-head decode");
          CHECK_CLOSE_REL(expected, actual, .001, .01, "batched vs CPU decode");
          CHECK(std::sqrt(error / energy) < .005);
        }
        previous = std::move(actual);
      }
    }
}
