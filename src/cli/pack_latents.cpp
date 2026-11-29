#include "commands.h"
#include "agent.h"
#include "slopfab/latent_pack.h"
#include "slopfab/safetensors.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace slopfab::cli {
namespace {
namespace fs = std::filesystem;

double number(const std::string& option, const std::string& value) {
  size_t used = 0;
  double parsed = 0;
  try {
    parsed = std::stod(value, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (!used || used != value.size())
    throw std::invalid_argument("invalid " + option);
  return parsed;
}

bool is_latent_archive(const fs::path& path) {
  try {
    SafeTensors file;
    file.open(path.u8string());
    const auto it = file.metadata().find("slopfab_latents");
    return it != file.metadata().end() && it->second == "h3-av-v1";
  } catch (const std::exception&) {
    return false;
  }
}

// A directory stands for the latent archives directly inside it, by name.
void add_input(const std::string& argument, std::vector<std::string>& inputs) {
  const fs::path path = fs::u8path(argument);
  if (!fs::is_directory(path)) {
    inputs.push_back(argument);
    return;
  }
  std::vector<fs::path> found;
  for (const auto& entry : fs::directory_iterator(path))
    if (entry.is_regular_file() && entry.path().extension() == ".safetensors" &&
        is_latent_archive(entry.path()))
      found.push_back(entry.path());
  if (found.empty())
    throw std::invalid_argument("no H3 latent archives in " + argument);
  std::sort(found.begin(), found.end());
  for (const auto& file : found)
    inputs.push_back(file.u8string());
}

double megabytes(uint64_t bytes) {
  return double(bytes) / 1e6;
}

void print_archives(const LatentPackInfo& info, bool errors) {
  for (const auto& a : info.archives) {
    std::printf("  %s: %dx%d, %d frames, %d latent frames, %d new", a.name.c_str(), a.width,
                a.height, a.frames, a.latent_frames, a.new_latent_frames);
    if (errors && !info.lossless)
      std::printf(", rmse %.4f, max error %.3f", a.video_rmse, a.video_max_error);
    std::printf("\n");
  }
}

void print_mode(const LatentPackInfo& info) {
  if (info.lossless)
    std::printf("mode: lossless\n");
  else
    std::printf("mode: lossy, step %.4f, %s\n", info.step,
                info.decoder_weighting ? "decoder-weighted" : "unweighted");
}
} // namespace

int cmd_pack_latents(int argc, char** argv) {
  std::string output;
  std::vector<std::string> inputs;
  LatentPackOptions options;
  bool quality_set = false, step_set = false;
  for (int i = 0; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (++i >= argc)
        throw std::invalid_argument(arg + " requires a value");
      return argv[i];
    };
    if (arg == "--out")
      output = next();
    else if (arg == "--input")
      add_input(next(), inputs);
    else if (arg == "--quality") {
      options.quality = number(arg, next());
      quality_set = true;
    } else if (arg == "--step") {
      options.step = number(arg, next());
      step_set = true;
    } else if (arg == "--audio-step")
      options.audio_step = number(arg, next());
    else if (arg == "--lossless")
      options.lossless = true;
    else if (arg == "--no-decoder-weighting")
      options.decoder_weighting = false;
    else if (arg.rfind("--", 0) == 0)
      throw std::invalid_argument("unknown pack-latents option: " + arg);
    else
      add_input(arg, inputs);
  }
  if (output.empty() || inputs.empty())
    throw std::invalid_argument("pack-latents requires --out and at least one latent archive");
  if (options.lossless && (quality_set || step_set))
    throw std::invalid_argument("--lossless cannot be combined with --quality or --step");
  if (quality_set && step_set)
    throw std::invalid_argument("use either --quality or --step");
  if (quality_set && !(options.quality >= 20 && options.quality <= 80))
    throw std::invalid_argument("--quality must be between 20 and 80 dB");
  if (step_set && !(options.step > 0 && options.step <= 4))
    throw std::invalid_argument("--step must be positive and at most 4");
  if (!(options.audio_step > 0 && options.audio_step <= 1))
    throw std::invalid_argument("--audio-step must be positive and at most 1");
  const LatentPackInfo info = pack_latents(inputs, output, options);
  std::printf("packed %zu archives into %s: %.1f MB -> %.2f MB (%.1fx)\n", info.archives.size(),
              output.c_str(), megabytes(info.original_bytes), megabytes(info.packed_bytes),
              double(info.original_bytes) / double(info.packed_bytes));
  print_mode(info);
  print_archives(info, true);
  return 0;
}

int cmd_unpack_latents(int argc, char** argv) {
  std::string input, directory = ".";
  std::vector<std::string> only;
  bool list = false, overwrite = false;
  for (int i = 0; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (++i >= argc)
        throw std::invalid_argument(arg + " requires a value");
      return argv[i];
    };
    if (arg == "--input")
      input = next();
    else if (arg == "--out-dir")
      directory = next();
    else if (arg == "--only")
      only.push_back(next());
    else if (arg == "--list")
      list = true;
    else if (arg == "--overwrite")
      overwrite = true;
    else if (arg.rfind("--", 0) == 0 || !input.empty())
      throw std::invalid_argument("unknown unpack-latents option: " + arg);
    else
      input = arg;
  }
  if (input.empty())
    throw std::invalid_argument("unpack-latents requires --input");
  if (list) {
    const LatentPackInfo info = inspect_latent_pack(input);
    std::printf("%s: %zu archives, %.2f MB packed, %.1f MB unpacked (%.1fx)\n", input.c_str(),
                info.archives.size(), megabytes(info.packed_bytes), megabytes(info.original_bytes),
                double(info.original_bytes) / double(info.packed_bytes));
    print_mode(info);
    print_archives(info, false);
    return 0;
  }
  if (!overwrite) {
    const LatentPackInfo info = inspect_latent_pack(input);
    for (const auto& a : info.archives) {
      if (!only.empty() && std::find(only.begin(), only.end(), a.name) == only.end())
        continue;
      const fs::path target = fs::u8path(directory) / fs::u8path(a.name);
      if (fs::exists(target))
        throw CliError("OUTPUT_EXISTS", "output already exists: " + target.u8string(), 6);
    }
  }
  for (const auto& path : unpack_latents(input, directory, only, overwrite))
    std::printf("wrote %s\n", path.c_str());
  return 0;
}
} // namespace slopfab::cli
