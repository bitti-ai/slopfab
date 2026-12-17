#pragma once

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace slopfab::sampler {

// Merge update boundaries at (index + 1) / modality_steps. Integer comparisons
// avoid rounding mismatches. Each entry evaluates both modalities at their
// current noise levels, then advances only the indicated schedulers. Both
// terminal updates coincide; equal counts retain the original zipped loop.
struct JointStep {
  size_t video;
  size_t audio;
  bool advance_video;
  bool advance_audio;
};

// Half-open range of joint evaluations on the original grids. An early end
// returns the last clean video prediction and the ordinary updated audio state.
// The next range starts from caller-supplied rows at the same boundary.
struct DenoiseRange {
  int begin = 0;
  int end = 0; // zero runs through terminal sigma

  int limit(const std::vector<JointStep>& schedule) const {
    const int count = static_cast<int>(schedule.size());
    const int stop = end ? end : count;
    if (begin < 0 || begin >= stop || stop > count ||
        (begin && !schedule[begin - 1].advance_video) || !schedule[stop - 1].advance_video)
      throw std::invalid_argument("denoise range must start and end on video update boundaries");
    return stop;
  }
};

// Count joint calls up to and including video update n. Subtract the
// coincident audio/video boundaries, which share a transformer evaluation.
inline int split_evaluation(int n, size_t video, size_t audio) {
  if (n <= 0 || size_t(n) >= video || !audio)
    throw std::invalid_argument("split step must leave at least one video update in each stage");
  return n + int(uint64_t(n) * audio / video) - int(uint64_t(n) * std::gcd(video, audio) / video);
}

inline size_t joint_step_count(size_t video, size_t audio) {
  return video + audio - std::gcd(video, audio);
}

inline std::vector<JointStep> joint_schedule(size_t video, size_t audio) {
  if (video == 0 || audio == 0)
    throw std::invalid_argument("joint schedule requires nonempty video and audio schedules");
  std::vector<JointStep> result;
  result.reserve(joint_step_count(video, audio));
  size_t v = 0, a = 0;
  while (v < video && a < audio) {
    const uint64_t video_boundary = uint64_t(v + 1) * audio;
    const uint64_t audio_boundary = uint64_t(a + 1) * video;
    const bool advance_video = video_boundary <= audio_boundary;
    const bool advance_audio = audio_boundary <= video_boundary;
    result.push_back({v, a, advance_video, advance_audio});
    v += advance_video;
    a += advance_audio;
  }
  return result;
}

} // namespace slopfab::sampler
