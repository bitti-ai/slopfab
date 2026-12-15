#include "encoder_checkpoint_upload.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace slopfab::text {
namespace {

template <typename Copy>
void upload_layer(const SafeTensors& checkpoint, const EncoderConfig& config, int layer,
                  const LayerLayout& layout, uint8_t* dst, Copy copy) {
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
    copy(dst + layout.offset[i], view);
  }
}

} // namespace

void upload_layer_direct(const SafeTensors& checkpoint, const EncoderConfig& config, int layer,
                         const LayerLayout& layout, uint8_t* dst, void* stream) {
  upload_layer(checkpoint, config, layer, layout, dst,
               [stream](uint8_t* target, const TensorView& view) {
                 const cudaError_t status =
                     cudaMemcpyAsync(target, view.data, view.nbytes, cudaMemcpyHostToDevice,
                                     static_cast<cudaStream_t>(stream));
                 if (status != cudaSuccess)
                   throw std::runtime_error("text encoder: uploading " + view.name +
                                            " failed: " + cudaGetErrorString(status));
               });
}

void defer_layer_upload(const SafeTensors& checkpoint, const EncoderConfig& config, int layer,
                        const LayerLayout& layout, dit::DirectStorageArena& arena, uint8_t* dst) {
  upload_layer(checkpoint, config, layer, layout, dst,
               [&arena](uint8_t* target, const TensorView& view) {
                 arena.defer(target, view.data, view.nbytes);
               });
}

} // namespace slopfab::text
