#include "publish_wav.h"
#include "agent.h"
#include "../audio/publish_wav.h"

namespace slopfab::cli {
namespace fs = std::filesystem;

void publish_wav(const fs::path& out, const std::vector<float>& pcm, int channels, int rate,
                 audio::SampleFormat format) {
  try {
    audio::write_wav_atomic(out, pcm, channels, rate, format, [] {
      if (cancelled())
        throw_cancelled();
    });
  } catch (const fs::filesystem_error&) {
    throw CliError("OUTPUT_FAILED", "cannot publish WAV", 6);
  }
}
} // namespace slopfab::cli
