#include "slopfab/safetensors.h"
#include "slopfab/vulkan/linear.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <windows.h>

namespace {
using namespace slopfab;
using namespace slopfab::vulkan;

struct Fixture {
  std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("slopfab-vk-dstorage-" + std::to_string(GetCurrentProcessId()) + ".safetensors");

  ~Fixture() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

std::vector<uint16_t> expand(TensorContext& context, LinearWeight& weight) {
  const uint64_t shape[] = {weight.out_features(), weight.in_features()};
  auto output = context.allocate(TensorLayout::contiguous(shape, 2), ScalarType::kBFloat16);
  auto batch = context.begin_batch();
  weight.materialize_bf16(batch, output);
  batch.submit().wait();
  std::vector<uint16_t> result(shape[0] * shape[1]);
  context.download_bytes(output, result.data(), result.size() * sizeof(uint16_t));
  return result;
}

int run() {
  if (!Instance::available())
    return 77;
  auto instance = Instance::create();
  for (const auto& physical : instance.enumerate_devices()) {
    if (!physical.info().timeline_semaphore ||
        !physical.info().supports_extension("VK_KHR_external_memory_win32"))
      continue;
    DeviceOptions options;
    options.enable_timeline_semaphore = true;
    options.portable_arithmetic = true;
    auto device = physical.create_device(options);
    TensorContextOptions settings;
    settings.pipeline_sets = TensorPipelineSet::kCore;
    TensorContext context(device, settings);
    Fixture file;
    // Two matrix slices at distinct offsets in a checkpoint over 64 MiB.
    constexpr size_t side = 1024, bytes = side * side;
    std::vector<int8_t> codes(bytes);
    std::vector<float> scales(side);
    for (size_t i = 0; i < bytes; ++i)
      codes[i] = static_cast<int8_t>(int(i % 251) - 125);
    for (size_t i = 0; i < side; ++i)
      scales[i] = float(i + 1) / 4096.f;
    {
      std::ofstream out(file.path, std::ios::binary);
      out.exceptions(std::ios::failbit | std::ios::badbit);
      std::string header =
          R"({"w":{"dtype":"I8","shape":[65536,1024],"data_offsets":[0,67108864]}})";
      header.resize((header.size() + 7) & ~size_t{7}, ' ');
      const uint64_t size = header.size();
      out.write(reinterpret_cast<const char*>(&size), sizeof(size));
      out.write(header.data(), size);
      out.write(reinterpret_cast<const char*>(codes.data()), bytes);
      out.seekp(62 * bytes, std::ios::cur);
      for (auto& code : codes)
        code = -code;
      out.write(reinterpret_cast<const char*>(codes.data()), bytes);
    }
    SafeTensors checkpoint;
    checkpoint.open(file.path.u8string());
    LinearWeightUpload u;
    u.format = LinearWeightFormat::kInt8;
    u.out_features = u.in_features = side;
    u.data = checkpoint.at("w").data;
    u.data_bytes = bytes;
    u.weight_scale = scales.data();
    u.weight_scale_count = side;
    _putenv_s("SLOPFAB_DIRECTSTORAGE", "0");
    auto staged = LinearWeight::upload(context, u, &checkpoint);
    if (staged.used_direct_storage())
      throw std::runtime_error("Vulkan DirectStorage ignored opt-out");
    _putenv_s("SLOPFAB_DIRECTSTORAGE", "1");
    auto first = LinearWeight::upload(context, u, &checkpoint);
    if (!first.used_direct_storage())
      continue;
    u.data = static_cast<const int8_t*>(u.data) + 63 * bytes;
    auto last = LinearWeight::upload(context, u, &checkpoint);
    u.data = codes.data();
    auto scratch = LinearWeight::upload(context, u, &checkpoint);
    checkpoint.close();
    if (!last.used_direct_storage() || scratch.used_direct_storage())
      throw std::runtime_error("incorrect Vulkan checkpoint provenance");
    auto a = expand(context, first);
    auto b = expand(context, last);
    if (a == b || a != expand(context, staged) || b != expand(context, scratch))
      throw std::runtime_error("Vulkan DirectStorage changed expanded INT8 weights");
    return 0;
  }
  return 77;
}
} // namespace

int main() try { return run(); } catch (const std::exception& e) {

  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
