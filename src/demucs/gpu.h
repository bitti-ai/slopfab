#pragma once
#include "internal.h"
#include <cstdint>
#include <stdexcept>

namespace slopfab::demucs {
struct Storage {
  explicit Storage(int capacity) : capacity(capacity) {
  }

  virtual ~Storage() = default;
  int capacity;
};

using Buffer = std::shared_ptr<Storage>;

// Row-major A[M,K] * B[K,N]. Offsets and output stride are in floats.
// Convolutions tile N to bound workspace; attention processes one head at a time.
struct Product {
  int m, n, k, offset_a = 0, offset_b = 0, offset_c = 0, stride = 0, transpose_a = 0,
               transpose_b = 0;
};

struct Params {
  int op, count, c, f, t, u = 0, v = 0, w = 0, kf = 0, kt = 0, sf = 0, st = 0, pf = 0, pt = 0,
                          dilation = 0, transposeFlag = 0;
};

struct Gpu {
  virtual ~Gpu() = default;
  virtual const char* name() const = 0;
  virtual Buffer create(int count) = 0;
  virtual void write(const Buffer&, const std::vector<float>&) = 0;
  virtual void read(const Buffer&, std::vector<float>&) = 0;
  virtual void run(const Params&, int groups, const Buffer& dst, const Buffer& x, const Buffer& y,
                   const Buffer& z) = 0;
  virtual void gemm(const Product&, const Buffer& dst, const Buffer& a, const Buffer& b) = 0;

  Buffer allocate(int count);
  Buffer weight(const std::vector<float>& values);
  Tensor upload(const Tensor&);
  Tensor download(const Tensor&);
  Tensor point(int op, const Tensor&, const Buffer& y = {}, const Buffer& z = {}, int arg = 0);
  Tensor position(const Tensor&, int frequencies);
  Tensor conv(const Tensor&, const Weight&, const std::vector<float>& bias, int of, int ot, int kf,
              int kt, int sf, int st, int pf, int pt, int dilation, bool transpose);
  Tensor linear(const Tensor&, const Weight&, const std::vector<float>& bias, int out, int offset);
  Tensor attention(const Tensor&, const Tensor&, const Tensor&);

private:
  std::vector<Buffer> pool;
  std::map<const float*, Buffer> constants;
  std::map<std::pair<int, int>, Buffer> positions;
};

std::shared_ptr<Gpu> cuda_gpu();
std::shared_ptr<Gpu> vulkan_gpu();
} // namespace slopfab::demucs
