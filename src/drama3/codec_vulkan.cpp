#include "codec_windows.h"
#include "vulkan.h"
#include "vulkan/drama_shaders.h"
#include "vulkan/demucs_shaders.h"
#include <cmath>
#include <limits>
#include <unordered_map>

namespace slopfab::drama3 {
namespace {
using namespace gpu;

struct Matrix {
  int n, c;
  mutable Buffer data;

  int size() const {
    return n * c;
  }
};

struct Params {
  int op, count, c, kernel = 1, stride = 1, dilation = 1, first = 0, flag = 0;
};

struct Product {
  int rows, cols, k, offset_a, offset_b, offset_c, stride, transpose_a, transpose_b;
};

class Codec {
  SafeTensors file;
  Gpu gpu;
  vk::ComputePipeline ops = gpu.pipeline(codec_spv, 4, sizeof(Params));
  vk::ComputePipeline gemm = gpu.pipeline(demucs::gemm_spv, 3, sizeof(Product), 16, 16);
  std::unordered_map<std::string, Buffer> weights;

  Matrix matrix(int rows, int cols) {
    return {rows, cols, gpu.allocate(size_t(rows) * cols * sizeof(float))};
  }

  Buffer& load(const std::string& name, size_t count) {
    const auto& w = file.at(name);
    if (w.dtype != DType::kF32 || w.nbytes != count * sizeof(float))
      throw std::invalid_argument("invalid Drama 3 codec tensor: " + name);
    auto& buffer = weights[name];
    if (!buffer) {
      buffer = gpu.allocate(w.nbytes);
      gpu.stage(buffer, 0, w.nbytes, [&](void* dst) {
        file.read_range(dst, w.data, w.nbytes);
      });
    }
    return buffer;
  }

  void dispatch(Params p, Buffer& out, Buffer* x = nullptr, Buffer* w = nullptr,
                Buffer* b = nullptr) {
    const int groups = p.op == 9 || p.op == 10 ? p.count : (p.count + 255) / 256;
    int width = std::min(groups, 65535);
    gpu.run(ops, p, {{0, &out}, {1, x ? x : &out}, {2, w ? w : &out}, {3, b ? b : &out}}, width,
            (groups + width - 1) / width);
  }

  void activate(Matrix& x, int op, const std::string& name = {}, const Matrix* other = nullptr) {
    Params p{op, x.size(), x.c};
    p.flag = !name.empty();
    dispatch(p, x.data, other ? &other->data : nullptr, p.flag ? &load(name, x.c) : nullptr);
  }

  void multiply(const Product& g, Buffer& x, Buffer& w, Buffer& out) {
    gpu.run(gemm, g, {{0, &out}, {1, &x}, {2, &w}}, (g.cols + 63) / 64, (g.rows + 63) / 64);
  }

  Matrix conv(const Matrix& x, const std::string& p, int width, int k, int stride = 1,
              int dilation = 1, bool trans = false, bool bias = true) {
    auto& w = load(p + ".weight", size_t(x.c) * width * k);
    auto y = matrix(trans ? x.n * stride : x.n / stride, width);
    if (trans) {
      auto cols = matrix(x.n, width * k);
      multiply({x.n, width * k, x.c, 0, 0, 0, 0, 0, 0}, x.data, w, cols.data);
      dispatch({7, y.size(), width, k, stride}, y.data, &cols.data, &load(p + ".bias", width));
    } else {
      int tile = std::min(y.n, (16 << 20) / (x.c * k));
      Buffer cols;
      if (k != 1)
        cols = gpu.allocate(size_t(tile) * x.c * k * 4);
      for (int first = 0; first < y.n; first += tile) {
        int n = std::min(tile, y.n - first);
        if (k != 1) {
          if (first)
            gpu.batch().barrier(cols, Access::kComputeRead, Access::kComputeWrite);
          dispatch({6, n * x.c * k, x.c, k, stride, dilation, first}, cols, &x.data);
        }
        multiply({n, width, x.c * k, k == 1 ? first * x.c : 0, 0, first * width, 0, 0, 1},
                 k == 1 ? x.data : cols, w, y.data);
      }
      if (bias)
        activate(y, 0, p + ".bias");
    }
    return y;
  }

  Matrix linear(const Matrix& x, const std::string& p, int width, bool bias = false) {
    return conv(x, p, width, 1, 1, 1, false, bias);
  }

  Matrix norm(const Matrix& x, const std::string& p, bool layer = false) {
    auto y = matrix(x.n, 1024);
    dispatch({9, x.n, 1024, 1, 1, 1, 0, int(layer)}, y.data, &x.data, &load(p + ".weight", 1024),
             layer ? &load(p + ".bias", 1024) : nullptr);
    return y;
  }

  Matrix attention(Matrix& qkv, int window) {
    dispatch({11, qkv.n * 1024, 1024}, qkv.data);
    auto y = matrix(qkv.n, 1024);
    dispatch({10, qkv.n * 16, 1024, window}, y.data, &qkv.data);
    return y;
  }

  Matrix depthwise(const Matrix& x, const std::string& p) {
    auto y = matrix(x.n, 1024);
    dispatch({8, x.size(), 1024}, y.data, &x.data, &load(p + "dwconv.conv.weight", 7168),
             &load(p + "dwconv.conv.bias", 1024));
    return y;
  }

  Matrix clone(const Matrix& x) {
    auto y = matrix(x.n, x.c);
    auto& cmd = gpu.batch();
    cmd.barrier(x.data, Access::kComputeReadWrite, Access::kTransferRead);
    cmd.copy_buffer(x.data, y.data, x.data.size());
    cmd.barrier(y.data, Access::kTransferWrite, Access::kComputeReadWrite);
    cmd.barrier(x.data, Access::kTransferRead, Access::kComputeReadWrite);
    return y;
  }

  Matrix upload(const std::vector<float>& src, int rows, int cols) {
    auto x = matrix(rows, cols);
    gpu.stage(x.data, 0, x.data.size(), [&](uint8_t* dst) {
      std::memcpy(dst, src.data(), src.size() * 4);
      std::memset(dst + src.size() * 4, 0, x.data.size() - src.size() * 4);
    });
    return x;
  }

  std::vector<float> download(Matrix& x) {
    return gpu.read(x.data, 0, x.size());
  }

#include "codec_graph.inc"

  Codec(const Options& o, bool) {
    // At each upsampling stage the full-rate buffers grow. Return unused
    // allocations rather than keeping all previous waveform shapes resident.
    gpu.trim_after_batch = true;
    file.open(o.codec);
  }
};
} // namespace

std::vector<Codes> encode_vulkan(const Options& o, const std::vector<float>& pcm) {
  return Codec(o, true).reference(pcm);
}

std::vector<float> decode_vulkan(const Options& o, const std::vector<Codes>& frames) {
  return decode_windows<Codec>(o, frames);
}
} // namespace slopfab::drama3
