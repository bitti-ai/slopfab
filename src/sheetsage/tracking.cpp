// Beat and melody decoding adapted from SheetSage2-Refined 0.5.2.
// See third_party/sheetsage2-refined/LICENSE.
#include "internal.h"
#include <array>
#include <limits>
#include <numeric>

namespace slopfab::sheetsage {
namespace {
constexpr float low = -std::numeric_limits<float>::infinity();

float sigmoid(float a) {
  return 1.f / (1 + std::exp(-a));
}

float safe_log(float x) {
  return std::log(std::clamp(x, 1e-6f, 1.f));
}

// Each row of the transition matrix is a distribution over the NEXT
// interval. Double/half tempo transitions are only available on bar lines.
Matrix transitions(const std::vector<int>& intervals, bool bar) {
  int n = int(intervals.size());
  Matrix costs(n, n);
  for (int i = 0; i < n; ++i) {
    double sum = 0;
    for (int j = 0; j < n; ++j) {
      double ratio = double(intervals[j]) / intervals[i];
      auto likelihood = [](double x) { return std::exp(-100 * std::abs(x - 1)); };
      double prob = likelihood(ratio);
      if (bar)
        prob += .02 * (likelihood(2 * ratio) + likelihood(ratio / 2));
      sum += prob;
      costs[i][j] = float(std::log(prob));
    }
    for (int j = 0; j < n; ++j)
      costs[i][j] -= float(std::log(sum));
  }
  return costs;
}

std::vector<int> meters(const Matrix& evidence) {
  std::vector<int> sizes;
  int favorite = 4;
  double best = -1;
  for (int b = 2; b <= 16; ++b) {
    double sum = 0, window = 0, peak = 0;
    for (int r = 0; r < evidence.rows; ++r) {
      sum += evidence[r][b - 1];
      window += evidence[r][b - 1];
      if (r >= 50)
        window -= evidence[r - 50][b - 1];
      peak = std::max(peak, window);
    }
    if (sum > best) {
      best = sum;
      favorite = b;
    }
    if (sum >= .04 * evidence.rows || peak >= 25)
      sizes.push_back(b);
  }
  if (sizes.empty())
    sizes.push_back(favorite);
  return sizes;
}
} // namespace

std::vector<Beat> beats(const Predictions& p) {
  auto evidence = p.bar;
  for (int r = 0; r < evidence.rows; ++r) {
    softmax(evidence[r], 16);
    softmax(evidence[r] + 16, 16);
  }
  std::vector<int> intervals;
  for (int i = 0; i < 60; ++i) {
    int t = int(std::round(6000. / 440 * std::pow(440. / 50, i / 59.)));
    if (intervals.empty() || t > intervals.back())
      intervals.push_back(t);
  }
  auto inner = transitions(intervals, false), boundary = transitions(intervals, true);
  auto sizes = meters(evidence);
  struct Row { int size, position; };
  std::vector<Row> rows;
  for (int b : sizes)
    for (int k = 0; k < b; ++k)
      rows.push_back({b, k});

  // Interpolate frame probabilities to a 10 ms grid. A beat accounts for
  // the nine observations centered on it. The shortest interval is 140 ms,
  // so these observations never overlap between two beats.
  int frames = 4 * p.binary.rows - 1;
  Matrix gain(frames, 2);
  for (int t = 0; t < frames; ++t) {
    int i = std::max(0, t - 2) / 4, j = std::min(p.binary.rows - 1, i + 1);
    float a = (std::max(0, t - 2) % 4) * .25f;
    auto prob = [&](int k) {
      return (1 - a) * sigmoid(p.binary[i][k]) + a * sigmoid(p.binary[j][k]);
    };
    float beat = prob(2), down = prob(3);
    for (int k = 0; k < 2; ++k)
      gain[t][k] = safe_log(beat) - safe_log(1 - beat) + safe_log(k ? down : 1 - down);
  }

  // State is (meter, beat within bar, interval to the following beat).
  // Only 1.2 seconds of scores are needed. Keep compact back pointers.
  const int n = int(intervals.size()), states = int(rows.size()) * n;
  const int ring = intervals.back() + 1;
  Matrix history(ring, states);
  std::vector<uint16_t> back(size_t(frames) * states);
  float best = low;
  int last = -1, state = 0;
  Samples prev(states), obs(rows.size());
  for (int t = 0; t < frames; ++t) {
    for (int r = 0; r < int(rows.size()); ++r) {
      auto [b, k] = rows[r];
      const float* bar = evidence[t / 4];
      obs[r] = safe_log(bar[16 + b - k - 1]) + (k == 0 ? safe_log(bar[b - 1]) : 0);
      for (int f = std::max(0, t - 4); f <= std::min(frames - 1, t + 4); ++f)
        obs[r] += gain[f][k == 0];
      for (int i = 0; i < n; ++i) {
        int at = t - intervals[i];
        prev[r * n + i] = at < 0 ? 0 : history[at % ring][r * n + i];
      }
    }
    auto* out = history[t % ring];
    std::fill_n(out, states, low);
    for (int r = 0; r < int(rows.size()); ++r) {
      auto [b, k] = rows[r];
      bool end = k + 1 == b;
      auto& tr = end ? boundary : inner;
      for (int i = 0; i < n; ++i) {
        int from = r * n + i;
        auto update = [&](int dest, float penalty) {
          float score = prev[from] + obs[dest] + penalty;
          for (int j = 0; j < n; ++j) {
            int to = dest * n + j;
            float v = score + tr[i][j];
            if (v > out[to]) {
              out[to] = v;
              back[size_t(t) * states + to] = uint16_t(from);
            }
          }
        };
        if (!end)
          update(r + 1, 0);
        else {
          int dest = 0;
          for (int next : sizes) {
            update(dest, sizes.size() == 1 ? 0 : next == b ? std::log(.98f)
                                                           : std::log(.02f / (sizes.size() - 1)));
            dest += next;
          }
        }
      }
    }
    if (t + intervals.back() >= frames)
      for (int s = 0; s < states; ++s)
        if (t + intervals[s % n] >= frames && out[s] > best) {
          best = out[s];
          state = s;
          last = t;
        }
  }
  std::vector<Beat> path;
  for (int t = last; t >= 0;) {
    auto [size, pos] = rows[state / n];
    int peak = t / 4;
    for (int j = std::max(0, t / 4 - 1); j <= std::min(p.binary.rows - 1, t / 4 + 1); ++j)
      if (p.binary[j][2] > p.binary[peak][2])
        peak = j;
    double time = t * .01;
    double refined = (peak + .5 + std::clamp(p.offset[peak][0], -1.5f, 1.5f)) / 25;
    if (std::abs(refined - time) <= .06)
      time = std::max(0., refined);
    path.push_back({time, size, pos, 4});
    state = back[size_t(t) * states + state];
    t -= intervals[state % n];
  }
  std::reverse(path.begin(), path.end());
  if (path.size() < 2)
    throw std::invalid_argument("SheetSage2 could not identify two beats in this recording");

  // Pick a written beat unit per measure, penalizing jumps in quarter-note tempo.
  std::vector<int> starts{0};
  for (int i = 1; i < int(path.size()); ++i)
    if (!path[i].position)
      starts.push_back(i);
  starts.push_back(int(path.size()));
  Matrix unit = p.unit;
  for (int r = 0; r < unit.rows; ++r)
    softmax(unit[r], 4);
  Matrix costs(int(starts.size()) - 1, 4);
  std::vector<std::array<int, 4>> from(costs.rows);
  double previous = 0;
  for (int m = 0; m < costs.rows; ++m) {
    int first = starts[m], end = starts[m + 1];
    double stop = end == int(path.size()) ? unit.rows / 25. : path[end].time;
    int a = std::min(unit.rows - 1, int(25 * path[first].time));
    int b = std::clamp(int(25 * stop), a + 1, unit.rows);
    // A clipped final beat is not evidence for a new denominator. Estimate
    // tempo from complete intervals and keep the previous unit on a lone tail.
    int last_beat = std::min(end, int(path.size()) - 1);
    std::vector<double> periods;
    for (int i = first; i < last_beat; ++i)
      periods.push_back(path[i + 1].time - path[i].time);
    std::sort(periods.begin(), periods.end());
    double period = periods.empty() ? previous : periods[periods.size() / 2];
    for (int j = 0; j < 4; ++j) {
      double sum = 0;
      for (int r = a; r < b; ++r)
        sum += unit[r][j];
      float v = m ? low : 0;
      if (m)
        for (int i = 0; i < 4; ++i) {
          if (periods.empty() && i != j)
            continue;
          double jump = std::log(period / previous) + (j - i) * std::log(2.);
          float option = costs[m - 1][i] - float(4 * std::abs(jump));
          if (option > v) {
            v = option;
            from[m][j] = i;
          }
        }
      costs[m][j] = v + safe_log(float(sum / (b - a)));
    }
    previous = period;
  }
  auto* tail = costs[costs.rows - 1];
  int u = int(std::max_element(tail, tail + 4) - tail);
  for (int m = costs.rows - 1; m >= 0; --m) {
    for (int i = starts[m]; i < starts[m + 1]; ++i)
      path[i].unit = 2 << u;
    u = from[m][u];
  }
  return path;
}

std::vector<Note> melody(const Matrix& line) {
  // 0 is silence, 1..88 are attacks, 89..176 are held piano keys.
  // An attack may follow a rest or a held note, including the same pitch.
  constexpr int states = 177;
  std::array<double, states> prev{}, next{};
  prev.fill(low);
  prev[0] = 0;
  std::vector<std::array<uint8_t, states>> back(line.rows);
  for (int t = 0; t < line.rows; ++t) {
    double on = std::clamp(double(sigmoid(line[t][125])), 1e-6, 1. - 1e-6);
    double start = 2 * std::log(on) - .5, keep = 2 * std::log(1 - on);
    int end = int(std::max_element(prev.begin(), prev.end()) - prev.begin());
    int source = int(std::max_element(prev.begin() + 89, prev.end()) - prev.begin());
    if (prev[0] >= prev[source])
      source = 0;
    back[t][0] = uint8_t(end);
    next[0] = prev[end] + keep + line[t][0];
    for (int i = 1; i <= 88; ++i) {
      int hold = prev[i] >= prev[i + 88] ? i : i + 88;
      back[t][i] = uint8_t(source);
      back[t][i + 88] = uint8_t(hold);
      next[i] = prev[source] + start + line[t][i];
      next[i + 88] = prev[hold] + keep + line[t][i];
    }
    prev = next;
  }
  int state = int(std::max_element(prev.begin(), prev.end()) - prev.begin());
  std::vector<int> path(line.rows);
  for (int t = line.rows - 1; t >= 0; --t) {
    path[t] = state;
    state = back[t][state];
  }
  std::vector<Note> notes;
  for (int t = 0; t < line.rows; ++t) {
    if (path[t] < 1 || path[t] > 88)
      continue;
    int end = t + 1;
    while (end < line.rows && path[end] == path[t] + 88)
      ++end;
    double begin = (t + .5 + std::clamp(line[t][126], -1.5f, 1.5f)) / 25;
    if (!notes.empty() && path[t - 1] != 0)
      notes.back().end = begin;
    notes.push_back({begin, end / 25., path[t] + 20});
  }
  return notes;
}
} // namespace slopfab::sheetsage
