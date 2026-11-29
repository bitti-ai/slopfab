// Bit-exact coding of float32 planes for packed latent archives.
//
// Sampled latents carry about twenty bits of noise per value, so exact coding
// gains little: a value is split into a coarse part at a resolution of 2^-12,
// predicted from its left and upper neighbours and entropy coded, and the
// mantissa bits below that resolution, stored raw. Everything is integer
// arithmetic on the float's bit pattern, so every value, including signed
// zeros, infinities and NaN payloads, survives exactly on any platform.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "latent_pack_coder.h"

namespace slopfab::latent_pack {

// values: [planes][rows][cols]. Plane p uses statistics group p % groups, so
// planes that repeat with a period (frame in unit, channel) share a model.
void encode_exact_planes(const float* values, size_t planes, int rows, int cols, int groups,
                         std::vector<uint8_t>& out);
// Throws std::runtime_error on malformed input.
void decode_exact_planes(ByteReader& in, size_t planes, int rows, int cols, int groups,
                         float* values);

} // namespace slopfab::latent_pack
