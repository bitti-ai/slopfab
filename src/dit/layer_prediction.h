#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace slopfab::dit {

// A tiny neural language model over layer IDs. Embed the two most recent
// requests, concatenate their features, and predict the next ID with a
// softmax head. A separate token bank distinguishes cache-reuse passes.
class LayerPredictor {
  static constexpr size_t width = 16;
  static constexpr size_t empty = size_t(-1);
  using Features = std::array<float, 2 * width>;

public:
  explicit LayerPredictor(size_t layers)
      : embeddings_(2 * layers), output_(layers), logits_(layers) {
    if (!layers)
      throw std::invalid_argument("layer predictor needs a nonempty vocabulary");
    // Deterministic initialization independent of the generation RNG.
    uint32_t state = 17;
    for (auto& token : embeddings_)
      for (float& x : token) {
        state = 1664525u * state + 1013904223u;
        x = (state >> 31) ? .25f : -.25f;
      }
  }

  // Only actual requests are training labels. Speculative reads and
  // evictions must never become part of the observed sequence.
  void observe(size_t layer, bool reuse) {
    if (layer >= logits_.size())
      throw std::out_of_range("invalid layer token");
    if (history_[0] != empty)
      train(layer);
    history_[1] = history_[0];
    history_[0] = layer + (reuse ? logits_.size() : 0);
    for (size_t j = 0; j < hidden_.size(); ++j) {
      const auto token = history_[j / width];
      hidden_[j] = token == empty ? 0.f : std::tanh(embeddings_[token][j % width]);
    }
    for (size_t i = 0; i < logits_.size(); ++i) {
      // A dense transformer visits layers in order even on the first pass.
      logits_[i] = i == (layer + 1) % logits_.size() ? 2.f : 0.f;
      for (size_t j = 0; j < hidden_.size(); ++j)
        logits_[i] += output_[i][j] * hidden_[j];
    }
  }

  size_t predict() const {
    if (history_[0] == empty)
      return 0;
    return static_cast<size_t>(std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
  }

  void begin_pass() {
    history_.fill(empty);
  }

private:
  // One online cross-entropy update using the previous prediction.
  void train(size_t target) {
    constexpr float rate = .5f;
    const float peak = *std::max_element(logits_.begin(), logits_.end());
    float sum = 0;
    for (auto& x : logits_) {
      x = std::exp(x - peak);
      sum += x;
    }
    Features gradient{};
    for (size_t i = 0; i < logits_.size(); ++i) {
      const float delta = rate * ((i == target ? 1.f : 0.f) - logits_[i] / sum);
      for (size_t j = 0; j < hidden_.size(); ++j) {
        gradient[j] += delta * output_[i][j];
        output_[i][j] += delta * hidden_[j];
      }
    }
    for (size_t j = 0; j < hidden_.size(); ++j) {
      const auto token = history_[j / width];
      if (token != empty)
        embeddings_[token][j % width] += gradient[j] * (1.f - hidden_[j] * hidden_[j]);
    }
  }

  std::array<size_t, 2> history_{empty, empty};
  Features hidden_{};
  std::vector<std::array<float, width>> embeddings_;
  std::vector<Features> output_;
  std::vector<float> logits_;
};

// Speculation alone cannot change the order on a hit. Once a layer runs,
// recycle the preceding slot so the next upload can overlap this reader.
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

  void reading(size_t layer) {
    const auto slot = find(layer);
    if (slot != missing)
      victim_ = (slot + 1) % capacity_;
  }

  template <class Upload> size_t ensure(size_t layer, Upload upload) {
    const auto hit = find(layer);
    if (hit != missing)
      return hit;
    const auto slot = victim_;
    ids_[slot] = missing;
    upload(slot);
    ids_[slot] = layer;
    victim_ = (slot + 1) % capacity_;
    return slot;
  }

private:
  std::array<size_t, 2> ids_{missing, missing};
  size_t capacity_, victim_ = 0;
};

inline size_t layer_ram_budget(size_t available) {
  // Leave room for the rest of the process and OS, including CUDA staging.
  const size_t reserve = std::max<size_t>(size_t(1) << 30, available / 5);
  return available > reserve ? available - reserve : 0;
}

inline bool fits_layer_ram(size_t bytes, size_t available) {
  return bytes <= layer_ram_budget(available);
}

enum class LayerImports { None, Slots, All };

// While a DirectStorage queue owns its D3D12 heap, CUDA can report both
// the heap and its import against free memory. Allow one extra charge for
// each live heap. Prefer reusable disk slots over one-shot resident uploads.
inline LayerImports plan_layer_imports(size_t retained, size_t slots, size_t headroom) {
  if (slots > headroom)
    return LayerImports::None;
  if (retained <= headroom - slots)
    return LayerImports::All;
  return slots ? LayerImports::Slots : LayerImports::None;
}

} // namespace slopfab::dit
