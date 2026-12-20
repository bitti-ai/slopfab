#pragma once
#include "slopfab/vulkan/compute.h"
#include "slopfab/safetensors.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace slopfab::drama3::gpu {
namespace vk = slopfab::vulkan;
using Access = vk::BufferAccess;
using Usage = vk::BufferUsage;
using Memory = vk::MemoryUsage;
using Buffer = vk::Buffer;
constexpr size_t MiB = 1u << 20;

inline vk::Device select_device(const vk::Instance& instance) {
  auto devices = instance.enumerate_devices();
  std::stable_sort(devices.begin(), devices.end(), [](const auto& a, const auto& b) {
    return a.info().discrete > b.info().discrete;
  });
  for (auto& d : devices) {
    const auto& info = d.info();
    if (info.software || !info.timeline_semaphore || info.max_compute_workgroup_invocations < 256 ||
        info.max_compute_workgroup_size[0] < 256 || info.max_storage_buffer_bytes < 128 * MiB)
      continue;
    vk::DeviceOptions opts;
    opts.enable_timeline_semaphore = true;
    return d.create_device(opts);
  }
  throw std::runtime_error("Drama 3: no compatible Vulkan GPU");
}

struct Gpu {
  vk::Instance instance = vk::Instance::create();
  vk::Device device = select_device(instance);
  vk::BufferPool pool{device, 48 * MiB};
  vk::ComputeContext context{device, {2, 4, 192}};
  vk::CommandList commands;
  int binds = 0;
  size_t pending = 0;
  bool trim_after_batch = false;

  template <size_t N>
  vk::ComputePipeline pipeline(const unsigned char (&bytes)[N], int bindings, int size, int x = 256,
                               int y = 1) {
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

  vk::CommandList& batch() {
    if (!commands)
      commands = context.begin();
    return commands;
  }

  void flush(bool wait = true) {
    if (commands) {
      auto submission = context.submit(std::move(commands));
      if (wait)
        submission.wait();
    } else if (wait) {
      device.wait_idle();
    }
    context.collect();
    if (trim_after_batch)
      pool.trim();
    pending = 0;
    binds = 0;
  }

  Buffer allocate(size_t bytes) {
    if (bytes > device.info().max_storage_buffer_bytes)
      throw std::runtime_error("Drama 3 tensor exceeds Vulkan storage buffer range");
    // Command lists retain temporaries until completion, including large codec windows.
    if (pending + bytes > 256 * MiB && commands)
      flush();
    pending += bytes;
    return pool.allocate(bytes,
                         Usage::kStorage | Usage::kTransferSource | Usage::kTransferDestination,
                         Memory::kDevice);
  }

  template <class Fill> void stage(Buffer& dst, size_t offset, size_t bytes, Fill fill) {
    if (pending + bytes > 256 * MiB && commands)
      flush();
    pending += bytes;
    auto staging = pool.allocate(bytes, Usage::kTransferSource, Memory::kUpload);
    fill(static_cast<uint8_t*>(staging.mapped_data()));
    staging.flush();
    auto& cmd = batch();
    cmd.barrier(staging, Access::kHostWrite, Access::kTransferRead);
    cmd.barrier(dst, Access::kComputeReadWrite, Access::kTransferWrite, offset, bytes);
    cmd.copy_buffer(staging, dst, bytes, 0, offset);
    cmd.barrier(dst, Access::kTransferWrite, Access::kComputeReadWrite, offset, bytes);
  }

  void upload(Buffer& dst, const void* src, size_t bytes, size_t offset = 0) {
    stage(dst, offset, bytes, [&](void* p) {
      std::memcpy(p, src, bytes);
    });
  }

  std::vector<float> read(Buffer& src, size_t first, size_t count) {
    auto bytes = count * sizeof(float);
    auto staging = pool.allocate(bytes, Usage::kTransferDestination, Memory::kReadback);
    auto& cmd = batch();
    cmd.barrier(src, Access::kComputeWrite, Access::kTransferRead);
    cmd.copy_buffer(src, staging, bytes, first * sizeof(float));
    cmd.barrier(staging, Access::kTransferWrite, Access::kHostRead);
    flush();
    std::vector<float> result(count);
    staging.read(0, result.data(), bytes);
    return result;
  }

  template <class Params>
  void run(vk::ComputePipeline& pipeline, const Params& params,
           const std::vector<vk::StorageBinding>& buffers, int x, int y = 1) {
    auto& cmd = batch();
    cmd.bind_compute(pipeline, buffers);
    cmd.push_constants(&params, sizeof(params));
    cmd.dispatch(x, y);
    cmd.barrier(*buffers[0].buffer, Access::kComputeReadWrite, Access::kComputeReadWrite);
    if (++binds >= 192)
      flush(false);
  }
};
} // namespace slopfab::drama3::gpu
