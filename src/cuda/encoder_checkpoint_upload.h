#pragma once

#include "../dit/layer_stream.h"
#include "slopfab/text/encoder.h"

namespace slopfab::text {

std::vector<dit::LayerRange> layer_ranges(const SafeTensors& checkpoint,
                                          const EncoderConfig& config, int layer,
                                          const LayerLayout& layout);

} // namespace slopfab::text
