#include <cmath>
#include <filesystem>
#include "slopfab/vae/keyframe_encoder.h"
#include "slopfab/safetensors.h"
#include <vector>

#include "harness.h"
#include "slopfab/cuda/device.h"
#include "slopfab/cuda/keyframe_encoder.cuh"

using slopfab::cuda::DeviceBuffer;

SLOPFAB_TEST(keyframe_conv3d_single_frame_causal_slice) {
  // Cin=1,Cout=1,K=3. Only the last temporal plane may contribute.
  std::vector<float> x = {1, 2, 3, 4, 5, 6};
  std::vector<__half> w(27, __float2half(100.0f));
  for (int i = 18; i < 27; ++i)
    w[i] = __float2half(1.0f);
  std::vector<__half> bias = {__float2half(0.5f)};
  DeviceBuffer<float> dx(x.size()), dy(x.size());
  DeviceBuffer<__half> dw(w.size()), db(1);
  dx.copy_from_host(x.data(), x.size());
  dw.copy_from_host(w.data(), w.size());
  db.copy_from_host(bias.data(), 1);
  slopfab::cuda::launch_keyframe_conv3d(dx.get(), dw.get(), db.get(), dy.get(), 1, 1, 2, 3, 3, 1,
                                        true, false, nullptr);
  std::vector<float> y(6);
  dy.copy_to_host(y.data(), y.size());
  // Reflect-padded 3x3 neighborhood at top-left:
  // 5,4,5 / 2,1,2 / 5,4,5.
  CHECK_NEAR(y[0], 33.5, 1e-5);
}

SLOPFAB_TEST(keyframe_groupnorm_silu_matches_cpu) {
  std::vector<float> x = {1, 2, 3, 4, 10, 12, 14, 16};
  std::vector<__half> weight(2, __float2half(1.0f)), bias(2, __float2half(0.0f));
  DeviceBuffer<float> dx(8), dy(8);
  DeviceBuffer<__half> dw(2), db(2);
  dx.copy_from_host(x.data(), 8);
  dw.copy_from_host(weight.data(), 2);
  db.copy_from_host(bias.data(), 2);
  slopfab::cuda::launch_keyframe_groupnorm_silu(dx.get(), dw.get(), db.get(), dy.get(), 2, 2, 2, 1,
                                                1e-6f, nullptr);
  std::vector<float> y(8);
  dy.copy_to_host(y.data(), 8);
  float mean = 0.0f;
  for (float v : x)
    mean += v;
  mean /= 8.0f;
  float var = 0.0f;
  for (float v : x)
    var += (v - mean) * (v - mean);
  var /= 8.0f;
  for (int i = 0; i < 8; ++i) {
    const float n = (x[i] - mean) / std::sqrt(var + 1e-6f);
    CHECK_NEAR(y[i], n / (1.0f + std::exp(-n)), 2e-5);
  }
}

// Reuse the CUDA/Vulkan graph fixture on machines without a qualified Vulkan driver.
SLOPFAB_TEST_CATEGORY(keyframe_cuda_streaming_golden, "integration") {
  const std::string path = "weights/vae/minimax_h3_video_vae_fp16.safetensors";
  if (!std::filesystem::exists(path)) {
    SKIP_MISSING_FIXTURE("H3 FP16 video VAE required");
    return;
  }
  slopfab::SafeTensors file;
  file.open(path);
  slopfab::vae::KeyframeEncoder encoder(file);
  file.close();
  constexpr int height = 64, width = 96;
  std::vector<float> pixels(3 * height * width);
  for (size_t i = 0; i < pixels.size(); ++i)
    pixels[i] = float(int((i * 31) % 509) - 254) / 128.0f;
  const auto moments = encoder.encode_moments(pixels.data(), height, width);
  CHECK(moments == encoder.encode_moments(pixels.data(), height, width));
  const auto* bytes = reinterpret_cast<const unsigned char*>(moments.data());
  uint64_t hash = 1469598103934665603ull;
  for (size_t i = 0; i < moments.size() * sizeof(float); ++i) {
    hash ^= bytes[i];
    hash *= 1099511628211ull;
  }
  CHECK(hash == 0xcfd864f091297976ull);
}
