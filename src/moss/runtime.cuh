#pragma once
#ifdef SLOPFAB_IMAGE_VULKAN
#include "vulkan_runtime.h"
#define SLOPFAB_MOSS_NS moss_vulkan
#else
#define SLOPFAB_MOSS_NS moss
#include "../dit/direct_storage.h"
#include "slopfab/cuda/attention.cuh"
#include "slopfab/cuda/linear.cuh"
#include "slopfab/safetensors.h"
#include "buffer.cuh"
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace slopfab::dit {
class LayerWeights;
}

namespace slopfab::moss {
using BFloat = __nv_bfloat16;

struct Tensor {
  int rows = 0, cols = 0;
  TemporaryBuffer<BFloat> data;
  Tensor() = default;

  Tensor(int r, int c) : rows(r), cols(c), data(size_t(r) * c) {
  }

  BFloat* ptr() {
    return data.get();
  }

  const BFloat* ptr() const {
    return data.get();
  }
};

// A group of projections reading the same immutable activation can share
// its ConvRot transform. Scope the cache to that activation's lifetime.
struct ProjectionInput {
  const Tensor& x;
  Tensor rotated;
  int group = 0;
};

// Reusable checkpoint-backed CUDA operations. No model names or dimensions
// occur in weight loading, normalization, activation or attention dispatch.
class Runtime {
public:
  explicit Runtime(const std::string& path);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  SafeTensors checkpoint;
  cublasHandle_t blas = nullptr;
  cuda::Workspace scratch;
  cuda::LinearRunner linear;
  // Autoregressive models reuse each matrix for thousands of single-token calls.
  bool cache_dense_weights = false;
  // Only for recording prepared, bias-free projections and norms. All
  // ordinary execution (including graph replay) stays on the default stream.
  bool can_capture_layers() const;
  void set_capture_stream(cudaStream_t stream);
  cudaStream_t capture_stream() const { return capture_stream_; }
  bool allow_clip_fp8 = false; // Opt-in for ClipProj students only.
  void enable_direct_storage() {
    reader_.enable(checkpoint);
  }
  const BFloat* weight(const std::string& name);
  const float* float_weight(const std::string& name);
  Tensor project(const Tensor& x, const std::string& name, bool fused_bias = true);
  Tensor project(ProjectionInput& input, const std::string& name);
  Tensor norm(const Tensor& x, const std::string& name, int width = 0, bool unit_offset = false,
              const Tensor* modulation = nullptr, int shift = 0, const Tensor* gate = nullptr,
              float epsilon = 1e-6f);
  // float_probabilities keeps softmax/PV in FP32 for the sensitive music flow stack.
  Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v, int heads, int kv_heads,
                bool causal = false, bool float_probabilities = false);
  // Pair each acquisition with release_prefix after the last kernel using
  // this layer. Cached QuantWeight pointers cannot outlive a FIFO slot.
  void prefetch_layers(const std::string& prefix, int count, const char* label, bool fp32 = false,
                       int first = 0, bool reverse = false);
  void begin_layers(const std::string& prefix, int count, const char* label = "Qwen encoder",
                    bool fp32 = false, int first = 0, bool reverse = false, bool single_pass = false);
  // Only for a prompt whose runtime ends after one forward. Encoders shared
  // by positive and negative prompts benefit from the normal retention plan.
  void begin_prompt_layers(const std::string& prefix, int count) {
    begin_layers(prefix, count, "Qwen encoder", false, 0, false, true);
  }
  void finish_layer();
  const void* layer_weight(const std::string& key) const;
  void acquire_layer(int index, int next = -1);
  void release_prefix(const std::string& prefix);

private:
  dit::LayerWeights* reserve_layers(const std::string& prefix, int count, const char* label,
                                    bool fp32, int first, bool reverse, bool single_pass,
                                    bool early = false);
  cudaStream_t capture_stream_ = nullptr;
  bool all_prepared_ = false;
  struct Weight {
    cuda::DeviceBuffer<uint8_t> buffer;
    std::unique_ptr<dit::DirectStorageArena> imported;

    uint8_t* get() {
      return imported ? imported->data() : buffer.get();
    }
  };
  dit::DirectStorageReader reader_;
  std::map<std::string, std::unique_ptr<dit::LayerWeights>> stacks_;
  dit::LayerWeights* layers_ = nullptr;
  std::string layer_prefix_, active_prefix_;
  int layer_first_ = 0;
  int layer_step_ = 1;
  void convert_weight(const std::string& name, BFloat* dst) const;
  std::map<std::string, Weight> storage_;
  std::map<std::string, cuda::QuantWeight> linears_;
  std::map<std::string, cuda::DeviceBuffer<BFloat>> prepared_;
  const void* upload(const std::string& key, const void* data, size_t bytes);
};

std::vector<float> normalized_conv(const SafeTensors& file, const std::string& name);
Tensor from_host(const std::vector<float>& values, int rows, int cols);
std::vector<float> to_host(const Tensor& x);
Tensor slice(const Tensor& x, int offset, int cols, int groups = 1);
Tensor concatenate(const Tensor& a, const Tensor& b);
void residual(Tensor& x, const Tensor& update, const Tensor* modulation = nullptr, int gate = 0,
              cudaStream_t stream = nullptr);
Tensor activate(const Tensor& x, const Tensor* gate = nullptr, bool situ = false,
                bool sigmoid_gate = false, cudaStream_t stream = nullptr);
void activate_gated_in_place(Tensor& x, const Tensor& gate);
void rotary(Tensor& x, int heads, const Tensor& sincos, int rotary_dim);
Tensor image_rope(int height, int width, int text_length, bool text_only = false);
Tensor text_rope(int length);
Tensor delta_attention(Runtime& rt, const Tensor& x, const std::string& prefix);
Tensor encode_text(Runtime& rt, const std::vector<int32_t>& ids);
Tensor image_prediction(Runtime& rt, const Tensor& latent, const Tensor& text, int height,
                        int width, float timestep, const std::vector<int>& skip);
// FLUX.1 uses unquantized 16-channel NHWC posterior means. The caller
// supplies interleaved RGB in [-1,1] and receives planar RGB in [0,1].
std::vector<float> encode_flux1(Runtime&, const std::vector<float>&, int height, int width);
std::vector<float> decode_flux1(Runtime&, const std::vector<float>&, int height, int width);
std::vector<float> decode_image(const std::string& path, const std::vector<float>& latent,
                                int height, int width);
std::vector<float> encode_flux_image(const std::string& path, const std::vector<uint8_t>& pixels,
                                     int height, int width);
} // namespace slopfab::moss

#endif
