#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace slopfab::drama3 {
namespace {
using BF = __nv_bfloat16;

__device__ float sigmoid(float x) {
  return 1.f / (1.f + expf(-x));
}

__device__ float silu(float x) {
  return x * sigmoid(x);
}

__device__ float warp_sum(float a) {
  for (int d = 16; d; d /= 2)
    a += __shfl_down_sync(0xffffffff, a, d);
  return a;
}

template <bool maximum = false> __device__ float reduce(float x) {
  __shared__ float buf[256];
  int t = threadIdx.x;
  buf[t] = x;
  __syncthreads();
  for (int d = blockDim.x / 2; d; d /= 2) {
    if (t < d)
      buf[t] = maximum ? fmaxf(buf[t], buf[t + d]) : buf[t] + buf[t + d];
    __syncthreads();
  }
  float result = buf[0];
  __syncthreads();
  return result;
}

__global__ void matvec(const BF* w, const float* x, float* y, int m, int n, bool residual) {
  int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (r >= m)
    return;
  float a = 0;
  auto row = reinterpret_cast<const __nv_bfloat162*>(w + r * n);
  auto input = reinterpret_cast<const float2*>(x);
  for (int j = lane; j < n / 2; j += 32) {
    auto u = __bfloat1622float2(row[j]), v = input[j];
    a += u.x * v.x + u.y * v.y;
  }
  a = warp_sum(a);
  if (!lane)
    y[r] = residual ? y[r] + a : a;
}

__global__ void rms(const float* x, const BF* w, float* out, int n) {
  float a = 0;
  for (int i = threadIdx.x; i < n; i += 256)
    a += x[i] * x[i];
  float inv = rsqrtf(reduce(a) / n + 1e-6f);
  for (int i = threadIdx.x; i < n; i += 256)
    out[i] = x[i] * inv * (1.f + float(w[i]));
}

__global__ void swiglu(float* x, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  x[i] = silu(x[i]) * x[i + n];
}

struct Frame {
  int codes[10];
  bool audio;
};

__global__ void embed(float* x, const BF* word, const BF* books, Frame f) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float v = word[i];
  x[i] = f.audio ? (v + float(books[(4096 + f.codes[1]) * 2048 + i])) * .70710678118f : v;
}

__global__ void tower_input(float* x, const BF* code, const BF* books, Frame f, bool semantic) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float sum = semantic ? float(code[i]) : 0;
  if (books && f.audio)
    for (int j = 2; j < 10; j++)
      sum += float(books[(4096 * j + f.codes[j]) * 2048 + i]);
  x[i] = sum;
}

// Backbone Q/gate rows alternate by head. MTP packs all queries before all gates.
// The two networks also use different pairings for the 64 rotary channels.
__global__ void rotate_heads(float* qkv, const BF* qn, const BF* kn, float* kv, int pos,
                             bool tower) {
  int h = blockIdx.x, t = threadIdx.x;
  float* p = qkv + (h < 16 ? h * (tower ? 256 : 512) : 8192 + (h - 16) * 256);
  float x = p[t];
  float inv = rsqrtf(reduce(x * x) / 256 + 1e-6f);
  __shared__ float row[256];
  row[t] = x * inv * (1.f + float((h < 16 ? qn : kn)[t]));
  __syncthreads();
  float v = row[t];
  if (t < 64) {
    int j = tower ? t / 2 : t % 32;
    float angle = pos * powf(1e7f, -j / 32.f);
    bool second = tower ? (t % 2 != 0) : t >= 32;
    v = v * cosf(angle) + (second ? 1.f : -1.f) * row[t ^ (tower ? 1 : 32)] * sinf(angle);
  }
  if (h < 16)
    p[t] = v;
  else {
    kv[pos * 1024 + (h - 16) * 256 + t] = v;
    kv[pos * 1024 + 512 + (h - 16) * 256 + t] = p[512 + t];
  }
}

__global__ void attend(const float* qkv, const float* kv, float* scores, float* out, int pos,
                       bool tower) {
  int h = blockIdx.x, t = threadIdx.x;
  const float* q = qkv + h * (tower ? 256 : 512);
  const float* gate = tower ? q + 4096 : q + 256;
  kv += (h / 8) * 256;
  scores += h * (pos + 1);
  float peak = -3.402823466e38f;
  for (int r = t / 32; r <= pos; r += 8) {
    float a = 0;
    for (int j = t % 32; j < 256; j += 32)
      a += q[j] * kv[r * 1024 + j];
    a = warp_sum(a) / 16.f;
    if (t % 32 == 0) {
      scores[r] = a;
      peak = fmaxf(peak, a);
    }
  }
  peak = reduce<true>(peak);
  float sum = 0;
  for (int r = t; r <= pos; r += 256)
    sum += scores[r] = expf(scores[r] - peak);
  float inv = 1.f / reduce(sum);
  float v = 0;
  for (int r = 0; r <= pos; r++)
    v += scores[r] * kv[r * 1024 + 512 + t];
  out[h * 256 + t] = v * inv * sigmoid(gate[t]);
}

__global__ void conv_step(float* qkv, const BF* kernel, float* prev) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float curr = qkv[i];
  float v = curr * float(kernel[4 * i + 3]);
  for (int j = 0; j < 3; j++)
    v += prev[j * 8192 + i] * float(kernel[4 * i + j]);
  prev[i] = prev[8192 + i];
  prev[8192 + i] = prev[16384 + i];
  prev[16384 + i] = curr;
  qkv[i] = silu(v);
}

// State is transposed so each warp owns a contiguous 128-element column.
// Apply exponential forgetting before computing the prediction error.
__global__ void delta(const float* qkv, const float* ab, const BF* A, const BF* dt, float* state,
                      float* out) {
  int r = blockIdx.x * 8 + threadIdx.x / 32, h = r / 128, lane = threadIdx.x % 32;
  const float* q = qkv + (h / 2) * 128;
  float decay = expf(-expf(float(A[h])) * log1pf(expf(fminf(ab[h] + float(dt[h]), 80.f))));
  float mem = 0, kk = 0, qq = 0;
  float s[4];
  for (int j = 0; j < 4; j++) {
    int i = j * 32 + lane;
    s[j] = state[r * 128 + i] * decay;
    float k = q[2048 + i];
    kk += k * k;
    qq += q[i] * q[i];
    mem += k * s[j];
  }
  float ki = rsqrtf(__shfl_sync(0xffffffff, warp_sum(kk), 0) + 1e-6f);
  float qi = rsqrtf(128.f * (__shfl_sync(0xffffffff, warp_sum(qq), 0) + 1e-6f));
  float change =
      (qkv[4096 + r] - ki * __shfl_sync(0xffffffff, warp_sum(mem), 0)) * sigmoid(ab[32 + h]) * ki;
  float y = 0;
  for (int j = 0; j < 4; j++) {
    int i = j * 32 + lane;
    s[j] += q[2048 + i] * change;
    state[r * 128 + i] = s[j];
    y += s[j] * q[i];
  }
  y = warp_sum(y);
  if (!lane)
    out[r] = y * qi;
}

__global__ void gated_norm(float* out, const float* z, const BF* w) {
  int i = blockIdx.x * 128 + threadIdx.x;
  float v = out[i];
  out[i] = v * rsqrtf(reduce(v * v) / 128.f + 1e-6f) * float(w[threadIdx.x]) * silu(z[i]);
}

struct Routes {
  int id[8];
  float probability[8];
};

__global__ void route(const float* logits, Routes* routes) {
  __shared__ float work[256];
  int t = threadIdx.x;
  work[t] = logits[t];
  float total = 0;
  for (int k = 0; k < 8; k++) {
    float peak = reduce<true>(work[t]);
    if (!t) {
      int id = 0;
      while (id < 255 && work[id] != peak)
        ++id;
      routes->id[k] = id;
      work[id] = -3.402823466e38f;
      total += routes->probability[k] = expf(peak - logits[routes->id[0]]);
    }
    __syncthreads();
  }
  if (!t)
    for (int k = 0; k < 8; k++)
      routes->probability[k] /= total;
}

// Slots hold one expert's two contiguous projections. Scale indices stay
// in the original checkpoint order even when slots are recycled.
struct ExpertSlots {
  const uint8_t* data[8];
};

template <int M, int N>
__global__ void experts(ExpertSlots slots, const float* scales, const Routes* routes,
                        const float* x, float* y) {
  int k = blockIdx.y, r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  int id = routes->id[k];
  const auto* w = slots.data[k] + (N == 512 ? (2 << 20) : 0) + r * N;
  scales += (id * (M / 128) + r / 128) * (N / 128);
  if (N == 512)
    x += k * 512;
  float a = 0;
  for (int j = 0; j < N; j += 128) {
    auto bytes = reinterpret_cast<const uint32_t*>(w + j)[lane];
    float2 u = __half22float2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(bytes), __NV_E4M3));
    float2 v = __half22float2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(bytes >> 16), __NV_E4M3));
    float4 f = reinterpret_cast<const float4*>(x + j)[lane];
    a += (u.x * f.x + u.y * f.y + v.x * f.z + v.y * f.w) * scales[j / 128];
  }
  a = warp_sum(a);
  if (!lane)
    y[k * M + r] = a;
}

__global__ void expert_act(const float* pair, float* x) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int j = i + (i / 512) * 512;
  x[i] = silu(pair[j]) * pair[j + 512];
}

__global__ void combine(float* x, const float* values, const Routes* routes, const float* shared,
                        const float* gate) {
  int i = blockIdx.x * 256 + threadIdx.x;
  float a = shared[i] * sigmoid(*gate);
  for (int k = 0; k < 8; k++)
    a += routes->probability[k] * values[k * 2048 + i];
  x[i] += a;
}
} // namespace
} // namespace slopfab::drama3
