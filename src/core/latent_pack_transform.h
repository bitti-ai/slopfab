// Transform coding of H3 video latents for packed archives.
//
// A segment holds `units` runs of `frames` consecutive latent frames, each
// [channels, height, width]. Encoding applies a channel weighting, a block DCT
// in space, a DCT across the frames of a unit and a per-band channel rotation
// fitted to the segment, then quantises uniformly and entropy codes the result.
// Every unit is transformed on its own, so a segment may mix unrelated clips.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "latent_pack_coder.h"

namespace slopfab::latent_pack {

struct SegmentShape {
  int units = 0, frames = 0, channels = 0, height = 0, width = 0;

  size_t unit_values() const {
    return size_t(frames) * channels * height * width;
  }

  size_t values() const {
    return size_t(units) * unit_values();
  }
};

// Shapes quantisation error to where the video decoder is least sensitive:
// the error is white in the weighted domain. Empty members mean no weighting.
struct Weights {
  std::vector<double> channel;  // [channels * channels], row-major
  std::vector<double> position; // one per frame of a full unit
};

// Measured on minimax_h3_video_vae; see docs/latent_packing.md.
const Weights& h3_video_weights();
// Quantiser step for a target PSNR, in dB, of the decoded video against the
// decode of the original latents. Calibrated with h3_video_weights().
double quality_step(double db);

// Appends the coded segment. Returns false, appending nothing, when the values
// cannot be quantised: non-finite input or coefficients beyond 2^30 steps.
bool encode_transform_segment(const float* values, const SegmentShape& shape, double step,
                              const Weights& weights, std::vector<uint8_t>& out);
// Throws std::runtime_error on malformed input.
void decode_transform_segment(ByteReader& in, const SegmentShape& shape, const Weights& weights,
                              float* values);

} // namespace slopfab::latent_pack
