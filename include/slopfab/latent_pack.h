// Compact container for H3 latent archives, for moving them between machines.
//
// A pack holds any number of `h3-av-v1` archives (the files written by
// --save-latents). Video latents are split into the five-latent windows of the
// H3 timeline and each distinct window is stored once, so the cumulative
// archives of a continuation chain cost only their new frames. Windows are then
// transform coded to a chosen quality, or coded bit-exactly. Unpacking writes
// the archives back with their original headers. See docs/latent_packing.md.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace slopfab {

struct LatentPackOptions {
  // Target PSNR, in dB, of the decoded video against the decode of the original
  // latents. Content moves the result by about 1.5 dB either way.
  double quality = 45.0;
  // Quantiser step in latent units; overrides quality when positive.
  double step = 0.0;
  // Reproduce every tensor bit for bit. Ignores quality and step.
  bool lossless = false;
  // Place quantisation error where the H3 video VAE decoder is least sensitive.
  // Disable for latents meant for a different decoder.
  bool decoder_weighting = true;
  // Audio latents are quantised uniformly; they are a small share of a pack.
  double audio_step = 1.0 / 512;
  // Most video latent values coded together. Bounds working memory, about 16
  // bytes per value, for clips of any length; smaller runs cost a little size.
  size_t segment_values = size_t(1) << 25;
};

struct LatentPackArchive {
  std::string name;
  int width = 0, height = 0, frames = 0;
  int latent_frames = 0;
  // Latent frames this archive added to the pack; the rest are shared.
  int new_latent_frames = 0;
  uint64_t original_bytes = 0;
  // Error of the unpacked video latents. Filled by pack_latents only.
  double video_rmse = 0, video_max_error = 0;
};

struct LatentPackInfo {
  bool lossless = false;
  bool decoder_weighting = false;
  double step = 0, audio_step = 0;
  uint64_t packed_bytes = 0, original_bytes = 0;
  std::vector<LatentPackArchive> archives;
};

// True when the file starts with the pack signature.
bool is_latent_pack(const std::string& path);

// Archive names inside the pack are the input file names, which must differ.
// The pack is verified by decoding before it replaces `output`.
LatentPackInfo pack_latents(const std::vector<std::string>& inputs, const std::string& output,
                            const LatentPackOptions& options = {});

LatentPackInfo inspect_latent_pack(const std::string& path);

// Writes the archives into `directory`, creating it if needed, and returns
// their paths. `only` selects archives by name; empty selects all. Existing
// files are replaced only when `overwrite` is set; nothing is written otherwise.
std::vector<std::string> unpack_latents(const std::string& path, const std::string& directory,
                                        const std::vector<std::string>& only = {},
                                        bool overwrite = false);

} // namespace slopfab
