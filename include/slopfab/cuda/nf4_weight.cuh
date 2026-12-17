#pragma once

#include <cuda_fp16.h>

#include <string>

#include "slopfab/cuda/device.h"
#include "slopfab/safetensors.h"

namespace slopfab::dit {
class LayerWeights;
}

namespace slopfab::cuda {

// Keeps NF4, W4A8 and Comfy INT8 packed on device and expands only when a
// consumer is about to use the matrix. Ordinary floats use `dense_` directly.
class F16Weight {
public:
  F16Weight() = default;
  F16Weight(F16Weight&&) noexcept = default;
  F16Weight& operator=(F16Weight&&) noexcept = default;
  F16Weight(const F16Weight&) = delete;
  F16Weight& operator=(const F16Weight&) = delete;

  void load(const SafeTensors& checkpoint, const std::string& name, size_t expected_elements,
            cudaStream_t stream, const char* consumer, bool canonicalize_f16_subnormals = false,
            dit::LayerWeights* layers = nullptr, size_t index = 0);
  const __half* materialize(__half* workspace, size_t workspace_elements,
                            cudaStream_t stream) const;
  const int8_t* materialize_w4a8(int8_t* workspace, size_t workspace_elements,
                                 cudaStream_t stream) const;

  size_t elements() const {
    return elements_;
  }

  size_t stored_bytes() const;

  bool packed_nf4() const {
    return codes_.size() != 0;
  }

  bool packed_int8() const {
    return int8_codes_.size() != 0;
  }

  bool packed_w4a8() const {
    return w4_codes_.size() != 0;
  }

  const float* w4a8_channel_scale() const {
    return w4_channel_scale_.get();
  }

private:
  static const void* resolve(const dit::LayerWeights& layers, const std::string& key);
  template <class T> struct Part {
    DeviceBuffer<T> storage;
    const dit::LayerWeights* layers = nullptr;
    std::string key;
    size_t count = 0;
    size_t size() const { return layers ? count : storage.size(); }
    size_t nbytes() const { return size() * sizeof(T); }
    const T* get() const {
      return layers ? static_cast<const T*>(resolve(*layers, key)) : storage.get();
    }
  };

  size_t elements_ = 0;
  int block_size_ = 0;
  int nested_block_size_ = 0;
  float nested_offset_ = 0.0f;
  Part<__half> dense_;
  Part<int8_t> int8_codes_;
  Part<float> int8_scales_;
  int int8_columns_ = 0;
  int int8_rotation_group_ = 1;
  bool int8_canonicalize_ = false;
  Part<uint8_t> codes_, absmax_;
  Part<float> quant_map_, nested_quant_map_, nested_absmax_;
  int w4_out_features_ = 0;
  int w4_in_features_ = 0;
  int w4_group_size_ = 0;
  Part<int8_t> w4_codes_;
  Part<uint8_t> w4_group_scale_;
  Part<float> w4_channel_scale_, w4_codebook_;
};

} // namespace slopfab::cuda
