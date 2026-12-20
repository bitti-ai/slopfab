#pragma once
#include "model.h"
#include "slopfab/upscale.h"

namespace slopfab::imagesr {
using Values = std::vector<float>;

// Run all tiles through each stage before loading the next set of weights.
struct Backend {
  virtual ~Backend() = default;
  virtual Values encode(const Values& input) = 0;
  virtual void begin_transformer(Schedule step, bool streaming) = 0;
  virtual Values predict(const Values& patches, const std::function<void()>& poll) = 0;
  virtual void end_transformer() = 0;
  virtual Values decode(const Values& latent) = 0;
};

std::unique_ptr<Backend> make_cuda(const std::string& model, const std::string& vae, int side, int device);
std::unique_ptr<Backend> make_vulkan(const std::string& model, const std::string& vae, int side, int device);
std::unique_ptr<Upscaler> make_upscaler(const std::string& path, DeviceBackend backend);
} // namespace slopfab::imagesr
