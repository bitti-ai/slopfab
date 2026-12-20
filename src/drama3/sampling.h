#pragma once
#include "drama3.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

namespace slopfab::drama3 {
class Sampler {
  std::mt19937_64 rng;
  const Options& o;

public:
  Sampler(const Options& options) : rng(options.seed), o(options) {
  }

  int draw(std::vector<float> logits, bool retry = false) {
    int n = int(logits.size());
    for (float a : logits)
      if (!std::isfinite(a))
        throw std::runtime_error("non-finite Drama 3 logits");
    int k = std::min(n, retry ? 30 : o.top_k);
    float p = retry ? .95f : o.top_p, temp = retry ? 1.f : o.temperature;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
      return logits[a] > logits[b];
    });
    if (!temp || k == 1)
      return order[0];
    float peak = logits[order[0]];
    double total = 0;
    for (auto& a : logits)
      total += a = std::exp((a - peak) / temp);
    double kept = logits[order[0]];
    int end = 1;
    while (end < k && kept + logits[order[end]] <= p * total)
      kept += logits[order[end++]];
    double target = std::generate_canonical<double, 53>(rng) * kept;
    for (int i = 0; i < end; i++)
      if ((target -= logits[order[i]]) <= 0)
        return order[i];
    return order[0];
  }
};

// Both backends consume the same prompt rows, random draws and end token.
template <class Backbone, class Tower, class Head>
Speech sample_speech(const Options& o, const std::vector<Row>& prompt, int& pos, Sampler& sampler,
                     Backbone backbone, Tower tower, Head audio_logits) {
  Speech result;
  for (; pos < int(prompt.size()) - 1; pos++) {
    o.progress("prompt", pos, int(prompt.size()));
    backbone(prompt[pos]);
    Row next = prompt[pos + 1];
    tower(prompt[pos], next, false);
  }
  Row r = prompt.back();
  for (int step = 0; step < o.max_frames; step++, pos++) {
    o.progress("speech", step, o.max_frames);
    backbone(r);
    auto values = audio_logits();
    int draw = sampler.draw(values);
    auto& frames = result.frames;
    for (int j = int(frames.size()) - 1; draw && j >= std::max(0, int(frames.size()) - 16); --j)
      if (frames[j][0] == draw - 1) {
        draw = sampler.draw(std::move(values), true);
        break;
      }
    if (!draw)
      break;
    Row next{first_code + draw - 1};
    next.codes[0] = draw - 1;
    tower(r, next, true);
    frames.push_back(next.codes);
    r = next;
  }
  if (result.frames.empty())
    throw std::runtime_error("Drama 3 ended without generating speech");
  result.truncated = int(result.frames.size()) == o.max_frames;
  return result;
}
} // namespace slopfab::drama3
