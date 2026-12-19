#pragma once
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace slopfab::audio {
struct SongLevels {
  // Silence and recordings without a complete gated block have no integrated LUFS.
  std::optional<double> lufs;
  double peak_dbfs = -std::numeric_limits<double>::infinity();
  double true_peak_dbtp = -std::numeric_limits<double>::infinity();
  double rms_dbfs = -std::numeric_limits<double>::infinity();
  double bass_fraction = 0, treble_fraction = 0, side_fraction = 0;
};

enum class EqShape { Bell, LowShelf, HighShelf };

struct EqBand {
  double hz, db, q = 1;
  EqShape shape = EqShape::Bell;
};

struct Compressor {
  double threshold_db, ratio, attack_ms = 25, release_ms = 160;
};

struct MasteringSettings {
  double gain_db = 0, hpf_hz = 0;
  std::vector<EqBand> eq;
  std::optional<Compressor> comp;
  double saturation_db = 0, width_percent = 100, reverb_percent = 0;
  std::optional<double> limiter_dbtp, target_lufs;
};

struct MasteringTemplate {
  const char* name;
  const char* description;
};

struct MasteringResult {
  SongLevels output;
  double loudness_gain_db = 0, limiter_reduction_db = 0;
  bool target_met = false;
};

using SongProgress = std::function<void(const char*)>;
const std::vector<MasteringTemplate>& mastering_templates();
MasteringSettings mastering_settings(const std::string& name, const SongLevels& input, int rate);
SongLevels analyze_song(const std::vector<float>& pcm, int channels, int rate);
// Process interleaved mono or stereo in place. Frame count and sample rate stay fixed.
MasteringResult process_song(std::vector<float>& pcm, int channels, int rate,
                             const MasteringSettings&, const SongProgress& progress = {});
} // namespace slopfab::audio
