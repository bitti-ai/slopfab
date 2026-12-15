#pragma once

#include "../dit/direct_storage.h"
#include "slopfab/text/encoder.h"

namespace slopfab::text {

void defer_layer_upload(const SafeTensors& checkpoint, const EncoderConfig& config, int layer,
                        const LayerLayout& layout, dit::DirectStorageArena& arena, uint8_t* dst);

} // namespace slopfab::text
