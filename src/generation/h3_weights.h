#pragma once

#include "slopfab/cuda/device.h"
#include "slopfab/dit/transformer.h"
#include "slopfab/generate.h"

#include <cstdlib>
#include <filesystem>
#include <memory>

namespace slopfab::generation {

// One checkpoint per session. A generation takes exclusive possession until
// successful delivery so an interrupted forward never becomes a cache hit.
struct CudaH3Weights {
  int device;
  std::string key;
  SafeTensors checkpoint;
  std::unique_ptr<dit::Transformer> model;

  CudaH3Weights(int device, std::string key) : device(device), key(std::move(key)) {
  }

  ~CudaH3Weights() {
    // A DLL caller can clear a session from a different thread/device.
    int previous = 0;
    const bool switched = model && cudaGetDevice(&previous) == cudaSuccess && previous != device &&
                          cudaSetDevice(device) == cudaSuccess;
    model.reset();
    if (switched)
      cudaSetDevice(previous);
  }
};

inline std::string h3_weight_key(const std::string& path, const std::vector<LoraSpec>& adapters,
                                 const GeneratePlan& plan, const RunOptions& options, int device) {
  std::string key = plan.model.family + "/" + std::to_string(device) + "/" +
                    std::to_string(int(options.attention_mode));
  auto file = [&](const std::string& name) {
    std::error_code ec;
    auto absolute = std::filesystem::weakly_canonical(std::filesystem::u8path(name), ec);
    append_file_identity(key, ec ? name : absolute.u8string());
  };
  file(path);
  for (const auto& adapter : adapters) {
    file(adapter.path);
    key.append(reinterpret_cast<const char*>(&adapter.strength), sizeof(adapter.strength));
  }
  for (const auto* name : {"SLOPFAB_DIT_FULL_QUERIES", "SLOPFAB_NATIVE_NVFP4",
                           "SLOPFAB_SOL_PIPELINE", "SLOPFAB_DIRECTSTORAGE", "SLOPFAB_LAYER_RAM_MIB",
                           "SLOPFAB_DEBUG_RAM_MIB", "SLOPFAB_DEBUG_VRAM_MIB",
                           "SLOPFAB_DIT_OFFLOAD_BLOCKS", "SLOPFAB_DIT_VRAM_GIB"}) {
    key.push_back('\0');
    if (const char* value = std::getenv(name))
      key += value;
  }
  return key;
}

inline bool h3_capture_enabled() {
  return std::getenv("SLOPFAB_H3_TRANSFORMER_CAPTURE") || std::getenv("SLOPFAB_H3_GRAPH_CAPTURE") ||
         std::getenv("SLOPFAB_H3_BLOCK_CAPTURE") || std::getenv("SLOPFAB_SOL_CAPTURE") ||
         std::getenv("SLOPFAB_ARENA_HASH") || std::getenv("SLOPFAB_TENSOR_DIAG");
}

} // namespace slopfab::generation
