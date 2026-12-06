#pragma once
#include "../fibo/runtime.cuh"
#include "slopfab/ideogram.h"
#ifdef SLOPFAB_IMAGE_VULKAN
#define SLOPFAB_IDEOGRAM_NS ideogram_vulkan
#else
#define SLOPFAB_IDEOGRAM_NS ideogram_cuda
#endif

namespace slopfab::SLOPFAB_IDEOGRAM_NS {
using SLOPFAB_MOSS_NS::Runtime;
using SLOPFAB_MOSS_NS::Tensor;
using SLOPFAB_MOSS_NS::from_host;
using SLOPFAB_MOSS_NS::to_host;
using SLOPFAB_FIBO_NS::ImageLatent;
Tensor encode_prompt(const std::string&, const std::string&, const std::string&,
                     bool has_references, const std::function<void()>&);

struct Conditioning {
  Tensor prefix, rope;
  int height = 0, width = 0;
};

Conditioning prepare_conditioning(Runtime&, const Tensor&, int height, int width,
                                  const std::vector<ImageLatent>&);
Tensor predict(Runtime&, const Tensor&, const Conditioning&, float time, bool streaming,
               const std::function<void()>&);
}
