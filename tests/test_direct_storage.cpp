#include "../src/dit/direct_storage.h"
#include "slopfab/dit/transformer.h"
#include "slopfab/safetensors_write.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <windows.h>

namespace {
void require(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

struct Fixture {
  std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("slopfab-dstorage-" + std::to_string(GetCurrentProcessId()) + ".safetensors");

  ~Fixture() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};
} // namespace

int main(int argc, char** argv) try {
  using namespace slopfab;
  using dit::DirectStorageArena;
  if (argc == 2) {
    // Optional real-checkpoint parity probe. Compare SLOPFAB_ARENA_HASH
    // with SLOPFAB_DIRECTSTORAGE=0 and 1 in separate processes.
    dit::Transformer model;
    model.load_file(argv[1]);
    std::vector<float> input(16 * model.config().text_dim);
    for (size_t i = 0; i < input.size(); ++i)
      input[i] = static_cast<float>(int(i % 31) - 15) / 31.f;
    model.prepare_text(input.data(), 16);
    const auto text = model.debug_text_cache();
    require(!text.empty() && std::all_of(text.begin(), text.end(),
                                         [](float x) {
                                           return std::isfinite(x);
                                         }),
            "invalid refiner output");
    std::printf("refiner %zu values, first %.8g\n", text.size(), text.front());
    return 0;
  }
  Fixture file;
  constexpr size_t count = (16u << 20) + 17;
  std::vector<TensorWrite> tensors{{"large", {count}, std::vector<float>(count)},
                                   {"small", {1}, {42.f}}};
  for (size_t i = 0; i < count; ++i)
    tensors[0].data[i] = static_cast<float>(i % 65521);
  write_safetensors(file.path.u8string(), tensors);
  SafeTensors checkpoint;
  checkpoint.open(file.path.u8string());
  _putenv_s("SLOPFAB_DIRECTSTORAGE", "0");
  require(!DirectStorageArena::enabled(checkpoint), "opt-out ignored");
  _putenv_s("SLOPFAB_DIRECTSTORAGE", "1");
  require(!DirectStorageArena::enabled(SafeTensors::borrowed(checkpoint.tensors(), {}, "view")),
          "borrowed overlay accepted");
  const char* category = std::getenv("SLOPFAB_TEST_CATEGORY");
  const bool large_arena = category && std::string(category) == "integration";
  if (large_arena) {
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < (8ull << 30))
      return 77;
  }
  // Cross the 4 GiB boundary mid-request. A wrapped destination would
  // overwrite the small tensor and the guard at the beginning of the heap.
  const size_t gap = large_arena ? (4ull << 30) - (4u << 20) : 256;
  const auto& large = checkpoint.at("large");
  const size_t size = gap + large.nbytes;
  auto arena = DirectStorageArena::create(checkpoint, size);
  if (!arena)
    return 77;
  auto* base = arena->data();
  bool rejected = false;
  try {
    arena->defer(base + gap, large.data, large.nbytes + 1);
  } catch (const std::out_of_range&) {
    rejected = true;
  }
  require(rejected, "invalid destination accepted");
  // Streaming encoders repeatedly refill the same imported allocation.
  // Complete one batch and verify it before overwriting the first value.
  arena->defer(base, large.data, sizeof(float));
  require(arena->finish(true), "first streaming read failed");
  float initial = -1.f;
  require(cudaMemcpy(&initial, base, sizeof(initial), cudaMemcpyDeviceToHost) == cudaSuccess &&
              initial == tensors[0].data[0],
          "first streaming value mismatch");
  const float guard = -12.5f;
  require(cudaMemcpy(base + 4, &guard, sizeof(guard), cudaMemcpyHostToDevice) == cudaSuccess,
          "CUDA write failed");
  arena->defer(base, checkpoint.at("small").data, sizeof(float));
  arena->defer(base + gap, large.data, large.nbytes);
  checkpoint.close();
  require(arena->finish(), "DirectStorage transfer failed");
  float first[2]{};
  require(cudaMemcpy(first, base, sizeof(first), cudaMemcpyDeviceToHost) == cudaSuccess,
          "guard read failed");
  require(first[0] == 42.f && first[1] == guard, "small tensor or CUDA guard corrupted");
  std::vector<float> result(count);
  require(cudaMemcpy(result.data(), base + gap, count * sizeof(float), cudaMemcpyDeviceToHost) ==
              cudaSuccess,
          "CUDA read failed");
  require(result == tensors[0].data, "large tensor mismatch");
  arena.reset();

  // The text projection reader keeps one queue across independent matrices.
  // A re-opened mapping must never pick up the previous file's cached handle.
  dit::DirectStorageReader reader;
  for (int pass = 0; pass < 2; ++pass) {
    if (pass) {
      tensors[0].data[0] = 123.f;
      write_safetensors(file.path.u8string(), tensors);
    }
    checkpoint.open(file.path.u8string());
    reader.enable(checkpoint);
    const auto& matrix = checkpoint.at("large");
    require(!reader.read(checkpoint, matrix.data, 32), "tiny tensor imported");
    require(!reader.read(checkpoint, result.data(), matrix.nbytes), "scratch data imported");
    auto projection = reader.read(checkpoint, matrix.data, matrix.nbytes);
    require(bool(projection), "CUDA text projection import failed");
    checkpoint.close();
    require(cudaMemcpy(result.data(), projection->data(), count * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
                result == tensors[0].data,
            "CUDA text projection mismatch after reopen");
  }
  return 0;
} catch (const std::exception& e) {

  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
