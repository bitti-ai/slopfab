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
using TextTrace = std::function<void(int, const std::string&, const Tensor&)>;
void configure_precision(Runtime&);
Tensor text_rotary(int tokens);
#ifndef SLOPFAB_IMAGE_VULKAN
void capture_text(Tensor& result, const Tensor& hidden, int tap);
#endif
Tensor text_block(Runtime&, Tensor, const Tensor& rope, const std::string& prefix, int layer,
                  const TextTrace& trace = {});
Tensor encode_prompt(const std::string&, const std::string&, const std::string&,
                     bool has_references, const std::function<void()>&, const TextTrace& trace = {});

struct Conditioning {
  Tensor prefix, rope;
  int height = 0, width = 0;
};

Conditioning prepare_conditioning(Runtime&, const Tensor&, int height, int width,
                                  const std::vector<ImageLatent>&);
Tensor predict(Runtime&, const Tensor&, const Conditioning&, float time, bool streaming,
               const std::function<void()>&);
}
