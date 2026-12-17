#pragma once

#include "slopfab/safetensors.h"
#include <stdexcept>

namespace slopfab::dit {

// Use the same logical names as SafeTensors::at. A uniformly wrapped
// checkpoint may accept unprefixed lookups while exposing physical map keys.
template <class Visit>
void for_each_layer_tensor(const SafeTensors& file, const std::string& prefix, Visit visit) {
  const auto& tensors = file.tensors();
  auto physical = prefix;
  auto it = tensors.lower_bound(physical);
  if (it == tensors.end() || it->first.rfind(physical, 0) != 0) {
    physical = "model.diffusion_model." + prefix;
    it = tensors.lower_bound(physical);
    if (it == tensors.end() || it->first.rfind(physical, 0) != 0 ||
        file.find(it->first.substr(physical.size() - prefix.size())) != &it->second)
      throw std::invalid_argument("missing layer tensors: " + prefix);
  }
  for (; it != tensors.end() && it->first.rfind(physical, 0) == 0; ++it)
    visit(it->first.substr(physical.size() - prefix.size()), it->second);
}

} // namespace slopfab::dit
