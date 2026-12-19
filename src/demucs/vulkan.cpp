#include "gpu.h"
#include "demucs_shaders.h"
#include "slopfab/vulkan/compute.h"
#include <algorithm>
#include <cstring>

namespace slopfab::demucs {
namespace {
namespace vk = slopfab::vulkan;
using Access = vk::BufferAccess;
using Usage = vk::BufferUsage;
using Memory = vk::MemoryUsage;

vk::Device select_device(const vk::Instance& instance) {
  auto devices = instance.enumerate_devices();
  std::stable_sort(devices.begin(), devices.end(), [](const auto& a, const auto& b) {
    return a.info().discrete > b.info().discrete;
  });
  for (auto& d : devices) {
    auto& info = d.info();
    if (info.software || !info.timeline_semaphore || info.max_compute_workgroup_invocations < 256 ||
        info.max_compute_workgroup_size[0] < 256 || info.max_storage_buffer_bytes < (128u << 20))
      continue;
    vk::DeviceOptions opts;
    opts.enable_timeline_semaphore = true;
    return d.create_device(opts);
  }
  throw std::runtime_error("Demucs: no compatible Vulkan GPU");
}

template <size_t N>
vk::ComputePipeline pipeline(const vk::Device& device, const unsigned char (&bytes)[N],
                             uint32_t bindings, uint32_t size, uint32_t x, uint32_t y) {
  static_assert(N % 4 == 0);
  std::vector<uint32_t> code(N / 4);
  std::memcpy(code.data(), bytes, N);
  vk::ComputePipelineOptions opts;
  opts.storage_binding_count = bindings;
  opts.push_constant_bytes = size;
  opts.local_size[0] = x;
  opts.local_size[1] = y;
  return vk::ComputePipeline::create(device, code, opts);
}

struct Allocation final : Storage {
  vk::Buffer buffer;

  Allocation(int count, vk::BufferPool& pool)
      : Storage(count),
        buffer(pool.allocate(size_t(count) * sizeof(float),
                             Usage::kStorage | Usage::kTransferSource | Usage::kTransferDestination,
                             Memory::kDevice)) {
  }
};

vk::Buffer& buffer(const Buffer& b) {
  return static_cast<Allocation&>(*b).buffer;
}

struct Vulkan final : Gpu {
  vk::Instance instance = vk::Instance::create();
  vk::Device device = select_device(instance);
  vk::BufferPool pool{device, 64ull << 20};
  vk::ComputeContext context{device, {2, 4, 256}};
  vk::ComputePipeline ops = pipeline(device, ops_spv, 4, sizeof(Params), 256, 1);
  vk::ComputePipeline product = pipeline(device, gemm_spv, 3, sizeof(Product), 16, 16);
  vk::CommandList commands;
  int binds = 0;
  static_assert(sizeof(Params) == 64 && sizeof(Product) == 36);

  const char* name() const override {
    return "vulkan";
  }

  Buffer create(int count) override {
    return std::make_shared<Allocation>(count, pool);
  }

  vk::CommandList& batch() {
    if (!commands)
      commands = context.begin();
    return commands;
  }

  void finish(vk::Buffer& dst) {
    batch().barrier(dst, Access::kComputeWrite, Access::kComputeReadWrite);
    if (++binds >= 256) {
      context.submit(std::move(commands));
      binds = 0;
    }
  }

  void write(const Buffer& dst, const std::vector<float>& src) override {
    auto bytes = src.size() * sizeof(float);
    auto staging = pool.allocate(bytes, Usage::kTransferSource, Memory::kUpload);
    staging.write(0, src.data(), bytes);
    auto& cmd = batch();
    cmd.barrier(staging, Access::kHostWrite, Access::kTransferRead);
    cmd.copy_buffer(staging, buffer(dst), bytes);
    cmd.barrier(buffer(dst), Access::kTransferWrite, Access::kComputeRead);
  }

  void read(const Buffer& src, std::vector<float>& dst) override {
    auto bytes = dst.size() * sizeof(float);
    auto staging = pool.allocate(bytes, Usage::kTransferDestination, Memory::kReadback);
    auto& cmd = batch();
    cmd.barrier(buffer(src), Access::kComputeWrite, Access::kTransferRead);
    cmd.copy_buffer(buffer(src), staging, bytes);
    cmd.barrier(staging, Access::kTransferWrite, Access::kHostRead);
    context.submit(std::move(commands)).wait();
    binds = 0;
    staging.read(0, dst.data(), bytes);
  }

  void run(const Params& p, int groups, const Buffer& dst, const Buffer& x, const Buffer& y,
           const Buffer& z) override {
    auto& cmd = batch();
    auto& out = buffer(dst);
    cmd.barrier(out, Access::kComputeReadWrite, Access::kComputeWrite);
    cmd.bind_compute(
        ops, {{0, &out}, {1, &buffer(x)}, {2, &buffer(y ? y : x)}, {3, &buffer(z ? z : x)}});
    cmd.push_constants(&p, sizeof(p));
    int width = std::min(groups, 65535);
    cmd.dispatch(width, (groups + width - 1) / width);
    finish(out);
  }

  void gemm(const Product& g, const Buffer& dst, const Buffer& a, const Buffer& b) override {
    auto& cmd = batch();
    auto& out = buffer(dst);
    cmd.barrier(out, Access::kComputeReadWrite, Access::kComputeWrite);
    cmd.bind_compute(product, {{0, &out}, {1, &buffer(a)}, {2, &buffer(b)}});
    cmd.push_constants(&g, sizeof(g));
    cmd.dispatch((g.n + 63) / 64, (g.m + 63) / 64);
    finish(out);
  }
};
}

std::shared_ptr<Gpu> vulkan_gpu() {
  return std::make_shared<Vulkan>();
}
} // namespace slopfab::demucs
