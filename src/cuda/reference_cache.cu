#include "../dit/reference_cache.h"
#include "slopfab/cuda/device.h"
#include "slopfab/cuda/linear.cuh"

namespace slopfab::dit {
namespace {
using BF = __nv_bfloat16;

// One independent scale per row. The visual rotation is orthogonal and
// self-inverse, so the same butterfly spreads and restores outliers.
template <bool Four>
__global__ void pack(const BF* x, uint8_t* packed, int width) {
  constexpr int limit = Four ? 7 : 127;
  const int bytes = Four ? width / 2 : width;
  x += size_t(blockIdx.x) * width;
  packed += size_t(blockIdx.x) * (bytes + sizeof(float));
  __shared__ float maxima[256];
  const int t = threadIdx.x;
  float peak = 0;
  for (int i = t; i < width; i += blockDim.x)
    peak = fmaxf(peak, fabsf(__bfloat162float(x[i])));
  maxima[t] = peak;
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (t < stride)
      maxima[t] = fmaxf(maxima[t], maxima[t + stride]);
    __syncthreads();
  }
  const float scale = maxima[0] > 0 ? maxima[0] / limit : 1.f;
  if (!t)
    *reinterpret_cast<float*>(packed) = scale;
  packed += sizeof(float);
  for (int i = t; i < bytes; i += blockDim.x) {
    if constexpr (Four) {
      const int lo = __float2int_rn(__bfloat162float(x[2 * i]) / scale) + 8;
      const int hi = __float2int_rn(__bfloat162float(x[2 * i + 1]) / scale) + 8;
      packed[i] = uint8_t(lo | (hi << 4));
    } else {
      packed[i] = uint8_t(__float2int_rn(__bfloat162float(x[i]) / scale) + 128);
    }
  }
}

template <bool Four>
__global__ void unpack(const uint8_t* packed, BF* x, int width) {
  const int bytes = Four ? width / 2 : width;
  packed += size_t(blockIdx.x) * (bytes + sizeof(float));
  x += size_t(blockIdx.x) * width;
  const float scale = *reinterpret_cast<const float*>(packed);
  packed += sizeof(float);
  for (int i = threadIdx.x; i < bytes; i += blockDim.x) {
    const int v = packed[i];
    if constexpr (Four) {
      x[2 * i] = __float2bfloat16(((v & 15) - 8) * scale);
      x[2 * i + 1] = __float2bfloat16(((v >> 4) - 8) * scale);
    } else {
      x[i] = __float2bfloat16((v - 128) * scale);
    }
  }
}
} // namespace

void reference_codec(cudaStream_t stream, bool decode, bool int4, int rows, int width, BF* data,
                     BF* scratch, uint8_t* packed) {
  if (int4 && decode) {
    unpack<true><<<rows, 256, 0, stream>>>(packed, scratch, width);
    SLOPFAB_CUDA_CHECK(cudaGetLastError());
    cuda::launch_convrot(scratch, data, rows, width, 256, stream);
  } else if (int4) {
    cuda::launch_convrot(data, scratch, rows, width, 256, stream);
    pack<true><<<rows, 256, 0, stream>>>(scratch, packed, width);
  } else if (decode) {
    unpack<false><<<rows, 256, 0, stream>>>(packed, data, width);
  } else {
    pack<false><<<rows, 256, 0, stream>>>(data, packed, width);
  }
  SLOPFAB_CUDA_CHECK(cudaGetLastError());
}
} // namespace slopfab::dit
