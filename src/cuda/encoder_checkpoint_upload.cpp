#include "encoder_checkpoint_upload.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace slopfab::text {
std::vector<dit::LayerRange> layer_ranges(const SafeTensors& checkpoint,
                                          const EncoderConfig& config, int layer,
                                          const LayerLayout& layout) {
  std::vector<dit::LayerRange> ranges;
  if (layer < 0 || layer >= config.num_layers) {
    throw std::runtime_error("text encoder: upload layer out of range");
  }
  const std::string prefix = "model.layers." + std::to_string(layer) + ".";
  for (int i = 0; i < kLayerTensorCount; ++i) {
    const TensorSpec spec = layer_tensor_spec(config, static_cast<LayerTensor>(i));
    if (!spec.present())
      continue;
    const std::string name = prefix + spec.suffix;
    const TensorView& view = checkpoint.at(name);
    if (view.nbytes != layout.bytes[i]) {
      throw std::runtime_error("text encoder: " + name + " byte count changed after validation");
    }
    ranges.push_back({view.data, layout.offset[i], view.nbytes, true});
  }
  return ranges;
}

void upload_layer_direct(const SafeTensors& checkpoint, const EncoderConfig& config, int layer,
                         const LayerLayout& layout, uint8_t* dst, void* stream) {
  for (const auto& r : layer_ranges(checkpoint, config, layer, layout))
    SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(dst + r.offset, r.source, r.bytes, cudaMemcpyHostToDevice,
                                       static_cast<cudaStream_t>(stream)));
}

} // namespace slopfab::text
