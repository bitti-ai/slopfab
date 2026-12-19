#pragma once

#include "slopfab/vae/vit_decoder.h"
#include <algorithm>

namespace slopfab::vae::detail {

// Mirror ViTDecoder::Impl::ensure_scratch. Attention and pixel projection
// run one document at a time, while the other activations scale with batch.
inline int decoder_batch_limit(const ViTConfig& cfg, bool w4a8, size_t patches, int batch,
                               size_t available) {
  const size_t seq = patches + cfg.num_suffix;
  const size_t dim = cfg.dim;
  const size_t inner = cfg.ffn_inner;
  const size_t proj = cfg.patch_dim();
  // Leave room for allocator rounding and lazy CUDA library allocations.
  size_t shared = (128u << 20) + (2 * seq * cfg.rope_dim + patches * proj) * sizeof(float);
  size_t per_tile = (3 * patches * cfg.in_channels + seq * (2 * dim + proj)) * sizeof(float);
  if (cfg.transformer_mode == ViTTransformerMode::kExact) {
    per_tile += seq * dim * sizeof(uint16_t);
  } else {
    shared += 4 * seq * cfg.heads * cfg.head_dim * sizeof(uint16_t);
    per_tile += seq * ((3 * dim + 2 * inner) * sizeof(float) +
                       std::max(dim, inner) * sizeof(uint16_t));
    if (w4a8)
      per_tile += seq * (std::max(dim, inner) + sizeof(float));
  }
  const size_t fit = available > shared ? (available - shared) / per_tile : 0;
  return static_cast<int>(std::clamp<size_t>(fit, 1, batch));
}

} // namespace slopfab::vae::detail
