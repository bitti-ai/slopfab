#include "internal.h"
#include <array>
#include <sstream>

namespace slopfab::sheetsage {
namespace {
constexpr const char* sharp[] = {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
constexpr const char* flat[] = {"C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"};
// Frozen SheetSage2-Refined chord_detail vocabulary, quality-major order.
constexpr const char* quality[] = {
    "5", "", "-5", "m", "dim", "aug", "sus2", "sus4", "6", "7", "M7", "m6", "m7", "mM7",
    "7-5", "m7-5", "aug7", "augM7", "7sus4", "dim7", "add9", "madd9", "69", "7(9)",
    "7(13)", "7(b9)", "7(#9)", "7(#11)", "7(b13)", "7-5(b13)", "M7(9)", "M7(b9)",
    "M7(13)", "M7(#11)", "m69", "m7(9)", "m7(11)", "m7(13)", "m7(b9)", "mM7(9)",
    "mM7(13)", "aug7(9)", "augM7(#9)", "add9(#11)", "m7-5(b9)", "7(9,13)", "7(9,b13)",
    "7(9,#11)", "7(b9,#9)", "7(b9,13)", "7(b9,b13)", "7(b9,#11)", "7(#9,13)", "7(#9,b13)",
    "7(#11,13)", "m7(9,11)", "m7(9,13)", "M7(9,13)", "M7(9,#11)", "7(9,#11,13)",
    "7(9,#11,b13)", "M7(9,#11,13)"};
static_assert(std::size(quality) == 62);

int vote(const Matrix& logits, int first, int end) {
  Samples sum(logits.cols);
  first = std::clamp(first, 0, logits.rows - 1);
  end = std::clamp(end, first + 1, logits.rows);
  for (int r = first; r < end; ++r) {
    Samples row(logits[r], logits[r] + logits.cols);
    softmax(row.data(), logits.cols);
    for (int k = 0; k < logits.cols; ++k)
      sum[k] += row[k];
  }
  return int(std::max_element(sum.begin(), sum.end()) - sum.begin());
}

struct Spelling {
  int fifths;
  std::array<int, 7> accidentals{};
  explicit Spelling(int key) {
    // Relative major determines the signature, including for minor keys.
    constexpr int signatures[] = {0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5};
    fifths = signatures[(key + (key >= 12 ? 3 : 0)) % 12];
    reset();
  }
  void reset() {
    accidentals.fill(0);
    for (int i = 0; i < std::abs(fifths); ++i) {
      const char* order = fifths > 0 ? "FCGDAEB" : "BEADGCF";
      accidentals[order[i] - 'A'] = fifths > 0 ? 1 : -1;
    }
  }
  std::string name(int pc) const { return (fifths < 0 ? flat : sharp)[pc]; }
  std::string note(int midi) {
    auto pitch = name(midi % 12);
    int alteration = pitch.size() == 1 ? 0 : pitch[1] == '#' ? 1 : -1;
    char letter = pitch.front();
    auto& current = accidentals[letter - 'A'];
    std::string result;
    if (current != alteration) {
      result += alteration == 0 ? '=' : alteration > 0 ? '^' : '_';
      current = alteration;
    }
    int octave = midi / 12 - 1;
    result += char(letter + (octave >= 5 ? 'a' - 'A' : 0));
    if (octave < 4)
      result.append(4 - octave, ',');
    if (octave > 5)
      result.append(octave - 5, '\'');
    return result;
  }
};

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return (values[values.size() / 2] + values[(values.size() - 1) / 2]) * .5;
}
} // namespace

Result score(const Predictions& p) {
  auto grid = beats(p);
  auto notes = melody(p.line);
  std::vector<double> quarters;
  for (size_t i = 1; i < grid.size(); ++i)
    quarters.push_back((grid[i].time - grid[i - 1].time) * grid[i - 1].unit / 4);
  double quarter = median(quarters);
  if (!(quarter > 0))
    throw std::invalid_argument("SheetSage2 could not determine a tempo");
  Result result;
  result.bpm = int(std::round(60 / quarter));
  // Retain a pickup that starts before the first detected beat.
  while (!notes.empty() && grid.front().time - notes.front().start > quarter / 8) {
    Beat b = grid.front();
    b.time -= quarter * 4 / b.unit;
    b.position = (b.position + b.meter - 1) % b.meter;
    grid.insert(grid.begin(), b);
  }
  // An inferred downbeat right at EOF has no audible measure following it.
  if (grid.size() > 2 && !grid.back().position &&
      p.line.rows / 25. - grid.back().time < quarter / grid.back().unit &&
      (notes.empty() || notes.back().start < grid.back().time))
    grid.pop_back();
  // The last measure can have a different tempo from the song median.
  // Keep the entire tail and extrapolate a clipped beat at the local tempo.
  const auto& penultimate = grid[grid.size() - 2];
  double last_period = (grid.back().time - penultimate.time) * penultimate.unit / grid.back().unit;
  double finish = std::max(p.line.rows / 25., grid.back().time + last_period);
  // Map seconds to a sixteenth-note grid using the local beat lengths.
  std::vector<int> ticks{0};
  for (auto& beat : grid)
    ticks.push_back(ticks.back() + 16 / beat.unit);
  auto tick = [&](double t) {
    auto it = std::upper_bound(grid.begin(), grid.end(), t,
                               [](double a, const Beat& b) { return a < b.time; });
    int i = std::max(0, int(it - grid.begin()) - 1);
    double end = it == grid.end() ? finish : it->time;
    double f = std::clamp((t - grid[i].time) / (end - grid[i].time), 0., 1.);
    return ticks[i] + int(std::round(f * (ticks[i + 1] - ticks[i])));
  };
  std::vector<int> voice(ticks.back(), -1);
  for (int i = 0; i < int(notes.size()); ++i) {
    int a = std::min(tick(notes[i].start), ticks.back() - 1);
    int b = std::max(a + 1, tick(notes[i].end));
    std::fill(voice.begin() + a, voice.begin() + b, i);
  }
  int key = vote(p.key, 0, p.key.rows);
  Spelling spelling(key);
  std::ostringstream abc;
  int meter = grid[0].meter, unit = grid[0].unit;
  abc << "X:1\nM:" << meter << "/" << unit << "\nL:1/16\nQ:1/4=" << result.bpm
      << "\nK:" << spelling.name(key % 12) << (key >= 12 ? "m" : "") << "\n";
  std::vector<std::string> chords(ticks.back());
  int previous = 744;
  for (size_t i = 0; i < grid.size(); ++i) {
    double end = i + 1 == grid.size() ? finish : grid[i + 1].time;
    int c = vote(p.chord, int(std::round(grid[i].time * 25)), int(std::round(end * 25)));
    if (c != previous) {
      chords[ticks[i]] = c == 744 ? "N.C." : spelling.name(c % 12) + quality[c / 12];
      previous = c;
    }
  }
  double written_quarter = quarter;
  for (size_t i = 0; i < grid.size();) {
    size_t end = i + 1;
    while (end < grid.size() && grid[end].position)
      ++end;
    if (meter != grid[i].meter || unit != grid[i].unit) {
      meter = grid[i].meter;
      unit = grid[i].unit;
      abc << "[M:" << meter << "/" << unit << "] ";
    }
    // Follow sustained tempo changes without writing a marking for every
    // small expressive timing variation.
    std::vector<double> periods;
    for (size_t j = i; j < end && j + 1 < grid.size(); ++j)
      periods.push_back((grid[j + 1].time - grid[j].time) * grid[j].unit / 4);
    if (periods.size() >= 2) {
      double local = median(periods);
      if (local > 1.25 * written_quarter || local < .8 * written_quarter) {
        written_quarter = local;
        abc << "[Q:1/4=" << int(std::round(60 / local)) << "] ";
      }
    }
    spelling.reset();
    for (int a = ticks[i]; a < ticks[end];) {
      int id = voice[a], b = a + 1;
      while (b < ticks[end] && voice[b] == id && chords[b].empty())
        ++b;
      if (!chords[a].empty())
        abc << '"' << chords[a] << '"';
      if (id < 0)
        abc << 'z';
      else {
        abc << spelling.note(notes[id].midi);
        if (!a || voice[a - 1] != id)
          ++result.notes;
      }
      if (b - a > 1)
        abc << b - a;
      if (id >= 0 && b < ticks.back() && voice[b] == id)
        abc << '-';
      abc << ' ';
      a = b;
    }
    ++result.bars;
    abc << (end == grid.size() ? "|]\n" : result.bars % 4 == 0 ? "|\n" : "| ");
    i = end;
  }
  result.abc = abc.str();
  return result;
}
} // namespace slopfab::sheetsage
