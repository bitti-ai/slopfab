#include "publish_wav.h"
#include "agent.h"
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace slopfab::cli {
namespace fs = std::filesystem;

void publish_wav(const fs::path& out, const std::vector<float>& pcm, int channels, int rate,
                 audio::SampleFormat format) {
  auto temp = out;
  temp += "." + unique_id() + ".tmp";
  try {
    audio::write_wav(temp.u8string(), pcm, channels, rate, format);
    if (cancelled())
      throw_cancelled();
#ifdef _WIN32
    if (!MoveFileExW(temp.c_str(), out.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
      throw CliError("OUTPUT_FAILED", "cannot publish WAV", 6);
#else
    fs::rename(temp, out);
#endif
  } catch (...) {
    std::error_code ec;
    fs::remove(temp, ec);
    throw;
  }
}
} // namespace slopfab::cli
