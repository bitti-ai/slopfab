#include "harness.h"
#include "../src/moss/runtime.cuh"
#include "../src/fibo/runtime.cuh"
#include "../src/ideogram/runtime.cuh"
#include "slopfab/safetensors_write.h"
#include <algorithm>
#include <chrono>
#include <filesystem>

SLOPFAB_TEST_CATEGORY(ideogram_cuda_interleaves_text_layers, "synthetic") {
  using namespace slopfab;
  using namespace slopfab::moss;
  if (!cuda::device_count()) {
    SKIP_UNSUPPORTED_HARDWARE("CUDA required");
    return;
  }
  constexpr int tokens = 3, width = 4096, taps = int(ideogram::text_layers.size());
  Tensor context(tokens, ideogram::text_width);
  std::vector<float> expected(size_t(tokens) * ideogram::text_width);
  TemporaryBufferScope buffers;
  for (int tap = 0; tap < taps; ++tap) {
    std::vector<float> hidden(tokens * width);
    for (int i = 0; i < tokens * width; ++i)
      expected[i * taps + tap] = hidden[i] = float((i + 17 * tap) % 251);
    ideogram_cuda::capture_text(context, from_host(hidden, tokens, width), tap);
  }
  CHECK(to_host(context) == expected);
}

SLOPFAB_TEST_CATEGORY(ideogram_cuda_wide_attention, "synthetic") {
  using namespace slopfab;
  using namespace slopfab::moss;
  if (!cuda::device_count()) {
    SKIP_UNSUPPORTED_HARDWARE("CUDA required");
    return;
  }
  const auto path = std::filesystem::temp_directory_path() /
                    ("ideogram_attention_" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                     ".safetensors");

  struct Cleanup {
    std::filesystem::path path;

    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } cleanup{path};

  write_safetensors(path.string(), {{"unused", {1}, {0}}});
  Runtime rt(path.string());
  const auto bf = [](float x) {
    return __bfloat162float(__float2bfloat16(x));
  };
  // Ragged query tiles, unequal Q/K lengths, and the actual 18-head layout.
  const int shapes[][3] = {{17, 17, 18}, {257, 257, 18}, {129, 137, 3}, {257, 19, 3}};
  for (const auto& shape : shapes) {
    const int queries = shape[0], keys = shape[1], heads = shape[2], width = heads * 256;
    auto q = test::make_data(size_t(queries) * width, 71, .7f);
    auto k = test::make_data(size_t(keys) * width, 72, .7f);
    auto v = test::make_data(size_t(keys) * width, 73, .7f);
    for (auto* values : {&q, &k, &v})
      for (auto& value : *values)
        value = bf(value);
    std::vector<float> expected(q.size());
    for (int r = 0; r < queries; ++r)
      for (int head = 0; head < heads; ++head) {
        std::vector<double> scores(keys);
        for (int s = 0; s < keys; ++s) {
          double dot = 0;
          for (int c = 0; c < 256; ++c)
            dot += double(q[size_t(r) * width + head * 256 + c]) *
                   k[size_t(s) * width + head * 256 + c];
          scores[s] = dot / 16;
        }
        const double maximum = *std::max_element(scores.begin(), scores.end());
        double sum = 0;
        for (auto& score : scores)
          sum += (score = std::exp(score - maximum));
        for (auto& score : scores)
          score = bf(float(score / sum));
        for (int c = 0; c < 256; ++c) {
          double value = 0;
          for (int s = 0; s < keys; ++s)
            value += scores[s] * v[size_t(s) * width + head * 256 + c];
          expected[size_t(r) * width + head * 256 + c] = bf(float(value));
        }
      }
    auto dq = from_host(q, queries, width), dk = from_host(k, keys, width),
         dv = from_host(v, keys, width);
    const auto unpooled = to_host(rt.attend(dq, dk, dv, heads, heads));
    CHECK_CLOSE_REL(expected, unpooled, .002, .01, "wide attention vs dense CPU");
    TemporaryBufferScope buffers;
    for (int repeat = 0; repeat < 3; ++repeat)
      CHECK(to_host(rt.attend(dq, dk, dv, heads, heads)) == unpooled);
    CHECK(buffers.temporaries()->allocations() == (queries == keys ? 0 : 2));
  }
}

SLOPFAB_TEST_CATEGORY(ideogram_cuda_group_norm_no_copy, "synthetic") {
  using namespace slopfab;
  using namespace slopfab::moss;
  if (!cuda::device_count()) {
    SKIP_UNSUPPORTED_HARDWARE("CUDA required");
    return;
  }
  const auto path = std::filesystem::temp_directory_path() /
                    ("ideogram_norm_" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                     ".safetensors");

  struct Cleanup {
    std::filesystem::path path;

    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } cleanup{path};

  write_safetensors(path.string(), {{"norm.weight", {256}, test::make_data(256, 91, .8f)}});
  Runtime rt(path.string());
  auto x = from_host(test::make_data(19 * 4608, 92, .9f), 19, 4608);
  auto copied = fibo::rows(x, 0, x.rows);
  copied.rows *= 18;
  copied.cols = 256;
  const auto expected = to_host(fibo::layer_norm(rt, copied, "norm", true, 1e-5f));
  CHECK(to_host(fibo::layer_norm(rt, x, "norm", true, 1e-5f, 256)) == expected);
  auto gate = from_host(test::make_data(19 * 4608, 93, .9f), 19, 4608);
  const auto activated = to_host(activate(x, &gate));
  activate_gated_in_place(x, gate);
  CHECK(to_host(x) == activated);
}
