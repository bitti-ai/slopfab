#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace slopfab::dit {

// A small next-token language model. Each token is a streamed layer ID.
// Separate embedding rows for full and cache-reuse passes keep the two
// successors of a branch from training against each other. The embedding
// projects directly to vocabulary logits (a neural bigram model).
class LayerPredictor {
public:
  explicit LayerPredictor(size_t layers) : layers_(layers), logits_(2 * layers * layers) {
    if (!layers)
      throw std::invalid_argument("layer predictor needs a nonempty vocabulary");
    // A dense transformer visits layers in order, even on the first pass.
    for (size_t i = 0; i < 2 * layers; ++i)
      logits_[i * layers + (i + 1) % layers] = 2.f;
  }

  // Only actual requests are training labels. A speculative read, eviction
  // or failed transfer must never become part of the observed sequence.
  void observe(size_t layer, bool reuse) {
    if (layer >= layers_)
      throw std::out_of_range("invalid layer token");
    if (previous_ != empty) {
      // One online cross-entropy gradient step, with stable softmax.
      auto row = logits_.begin() + previous_ * layers_;
      const float peak = *std::max_element(row, row + layers_);
      float sum = 0;
      for (size_t i = 0; i < layers_; ++i)
        sum += std::exp(row[i] - peak);
      for (size_t i = 0; i < layers_; ++i)
        row[i] += (i == layer ? 1.f : 0.f) - std::exp(row[i] - peak) / sum;
    }
    previous_ = layer + (reuse ? layers_ : 0);
  }

  size_t predict() const {
    if (previous_ == empty)
      return 0;
    auto row = logits_.begin() + previous_ * layers_;
    return static_cast<size_t>(std::max_element(row, row + layers_) - row);
  }

  void begin_pass() {
    previous_ = empty;
  }

private:
  static constexpr size_t empty = size_t(-1);
  size_t layers_, previous_ = empty;
  std::vector<float> logits_;
};

// Hits do not change insertion order. Publish a slot only after its upload
// has been successfully scheduled. A failed replacement leaves a miss.
class LayerFifo {
public:
  static constexpr size_t missing = size_t(-1);
  explicit LayerFifo(size_t capacity) : capacity_(capacity) {
    if (!capacity || capacity > ids_.size())
      throw std::invalid_argument("invalid layer slot count");
  }

  size_t find(size_t layer) const {
    for (size_t i = 0; i < capacity_; ++i)
      if (ids_[i] == layer)
        return i;
    return missing;
  }

  template <class Upload> size_t ensure(size_t layer, Upload upload) {
    const auto hit = find(layer);
    if (hit != missing)
      return hit;
    const auto slot = oldest_;
    ids_[slot] = missing;
    upload(slot);
    ids_[slot] = layer;
    oldest_ = (slot + 1) % capacity_;
    return slot;
  }

private:
  std::array<size_t, 2> ids_{missing, missing};
  size_t capacity_, oldest_ = 0;
};

inline bool fits_layer_ram(size_t bytes, size_t available) {
  // Leave room for the rest of the process and OS, including CUDA staging.
  const size_t reserve = std::max<size_t>(size_t(1) << 30, available / 5);
  return available > reserve && bytes <= available - reserve;
}

} // namespace slopfab::dit
