#include "../src/dit/direct_storage.h"
#include "../src/dit/layer_stream.h"
#include "../src/dit/reference_cache.h"
#include "slopfab/cuda/device.h"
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

void check_layer_imports(const slopfab::SafeTensors& checkpoint) {
  using namespace slopfab;
  constexpr size_t bytes = 64u << 10;
  const auto* src = static_cast<const float*>(checkpoint.at("large").data);
  cuda::Stream compute;
  dit::LayerPlan plan;
  plan.resizable = true;
  plan.retained = {bytes, bytes};
  // With no spare VRAM the entire stack stages. With two slots' worth,
  // keep the resident layers in CUDA and import just the reusable slots.
  _putenv_s("SLOPFAB_DIRECTSTORAGE", "");
  for (size_t spare : {size_t(0), 2 * bytes}) {
    plan.import_headroom = spare;
    dit::LayerStream stream(compute.get(), checkpoint, 5, bytes, false, "test", plan);
    for (size_t i = 0; i < 5; ++i)
      stream.ranges[i].push_back({src + i * (bytes / sizeof(float)), 0, bytes, true});
    stream.begin_pass();
    for (size_t i = 0; i < 5; ++i) {
      float actual = -1;
      SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(&actual, stream.acquire(i), sizeof(float),
                                         cudaMemcpyDeviceToHost, compute.get()));
      stream.predict_next(i);
      compute.synchronize();
      require(actual == src[i * (bytes / sizeof(float))], "wrong staged or imported layer");
    }
    require(stream.using_direct_storage() == (spare != 0), "unexpected slot import");
    stream.release_resident(bytes);
    require(stream.device_bytes() == 3 * bytes, "resident layers were imported together");
  }
  _putenv_s("SLOPFAB_DIRECTSTORAGE", "1");
  plan.import_headroom = 0;
  dit::LayerStream forced(compute.get(), checkpoint, 2, 0, false, "forced", plan);
  require(forced.using_direct_storage(), "forced import ignored");
}

// Just over the 64 MiB eligibility threshold. Constant rows are represented
// exactly after rotation and rounding. Each block and refresh gets its own
// value to catch stale file handles, bad offsets and premature slot reuse.
void check_reference_spill() {
  using namespace slopfab;
  constexpr int width = 4096, rows = 1024, layers = 32;
  dit::SequenceLayout layout;
  layout.num_text = 1;
  layout.num_condition_video = rows;
  layout.num_video_rows = 1;
  cuda::Stream stream;
  cuda::DeviceBuffer<uint16_t> input(size_t(rows) * width), scratch(input.size());
  auto* x = reinterpret_cast<__nv_bfloat16*>(input.get());
  auto* tmp = reinterpret_cast<__nv_bfloat16*>(scratch.get());
  _putenv_s("SLOPFAB_REFERENCE_CACHE_RAM_MIB", "0");
  dit::ReferenceCache cache(stream.get(), layout, dit::build_indices(layout), width, layers, 6);
  for (int step : {1, 2, 3, 4}) {
    const bool replay = step % 2 == 0;
    cache.begin_pass(step);
    require(cache.replay() == replay, "reference cache did not capture or replay");
    for (int layer = 0; layer < layers; ++layer) {
      cache.begin_layer(layer);
      const int byte = 40 + layer + (step > 2 ? 32 : 0);
      SLOPFAB_CUDA_CHECK(cudaMemsetAsync(x, replay ? 0 : byte, input.nbytes(), stream.get()));
      cache.process(layout.condition_start(), rows, x, tmp);
      if (replay) {
        uint16_t value = 0;
        SLOPFAB_CUDA_CHECK(cudaMemcpyAsync(&value, input.get() + input.size() - 1, sizeof(value),
                                           cudaMemcpyDeviceToHost, stream.get()));
        SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        require(value == byte * 257, "wrong reference block or stale refresh");
      }
      cache.end_layer(layer);
    }
    SLOPFAB_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    cache.finish_pass();
    require(cache.using_direct_storage(), "reference cache did not use DirectStorage");
  }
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
  check_layer_imports(checkpoint);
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
  check_reference_spill();
  return 0;
} catch (const std::exception& e) {

  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
