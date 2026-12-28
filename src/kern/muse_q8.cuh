#pragma once
// Local decode specialization for Muse Glimmer on Blackwell (32 Q heads, 2 KV,
// d=128, INT8 cache, no logit softcap). Prefill and other geometries stay stock.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include "kern/muse_cold.cuh"

namespace axd::kern::gpu {

__device__ __forceinline__ float warp_reduce_max(float);

// One CTA owns a single tree node and Heads adjacent query heads sharing a KV
// head. Load each 4-byte KV lane once for the group. Retain the stock kernel's
// 8 stripes, FP32 accumulation order, merge order, and explicit tree slots.
template <int Heads, int Depth, bool OneExp = false, bool Hybrid = false>
static __global__ void __launch_bounds__(256, 2) k_muse_q8_grouped(
    const float* __restrict__ q, const int8_t* __restrict__ k, const int8_t* __restrict__ v,
    int rows, int prefix, float scale, bool sliding, int window, int ring,
    const int32_t* __restrict__ positions, const int32_t* __restrict__ slots,
    const uint32_t* __restrict__ tree, float* __restrict__ out,
    const __half* __restrict__ ks, const __half* __restrict__ vs,
    const int32_t* __restrict__ prefix_ptr, ColdView cold = {}) {
  constexpr int Warps = 8, QHeads = 32, Group = 16;
  static_assert(Heads > 0 && Heads <= Warps && Group % Heads == 0 && Depth > 0);
  __shared__ float maximum[Heads][Warps], sum[Heads][Warps];
  __shared__ float4 part[Heads][Warps][32];
  const int m = blockIdx.y, h = blockIdx.x * Heads, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int n = prefix_ptr ? prefix_ptr[0] : prefix; // live length during CUDA graph replay
  const int pos = positions[m];
  const int begin = sliding ? max(0, pos - window + 1) : 0;
  const int end = min(n, pos + 1);
  int query[Heads];
  float qscale[Heads], mx[Heads], den[Heads];
  float4 acc[Heads];
#pragma unroll
  for (int i = 0; i < Heads; ++i) {
    const float4 x = __ldg(reinterpret_cast<const float4*>(q) + (m * QHeads + h + i) * 32 + lane);
    const float limit = warp_reduce_max(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    const float inv = limit > 1e-12f ? 127.f / limit : 0.f;
    qscale[i] = (limit > 1e-12f ? limit * (1.f / 127.f) : 0.f) * scale;
    auto pack = [&](float a) { return __float2int_rn(fminf(127.f, fmaxf(-127.f, a * inv))) & 255u; };
    query[i] = static_cast<int>(pack(x.x) | (pack(x.y) << 8) | (pack(x.z) << 16) | (pack(x.w) << 24));
    mx[i] = -1e30f;
    den[i] = 0.f;
    acc[i] = make_float4(0, 0, 0, 0);
  }
  struct Cell { int key; char4 val; __half sk, sv; };
  auto fetch = [&](int slot, bool current = false) {
    if constexpr (Hybrid) {
      if (!current && slot < cold.cutoff(n)) {
        const auto& c = cold.data[slot * 2 + h / Group];
        union { unsigned u; char4 v; } val;
        val.u = unpack_cold4(c.v, lane);
        return Cell{int(unpack_cold4(c.k, lane)), val.v, c.k.scale, c.v.scale};
      }
      if (!current || !slots) slot %= cold.ring;
    }
    const size_t idx = static_cast<size_t>(slot) * 2 + h / Group;
    return Cell{__ldg(reinterpret_cast<const int*>(k) + idx * 32 + lane),
                __ldg(reinterpret_cast<const char4*>(v) + idx * 32 + lane),
                __ldg(ks + idx), __ldg(vs + idx)};
  };
  auto update = [&](Cell cell) {
    float dot[Heads];
#pragma unroll
    for (int i = 0; i < Heads; ++i) {
      int d = __dp4a(query[i], cell.key, 0);
#if __CUDA_ARCH__ >= 800
      // A 128-term signed INT8 dot product fits int32. REDUX is exact here.
      d = __reduce_add_sync(0xffffffffu, d);
#else
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
#endif
      dot[i] = static_cast<float>(d) * (__half2float(cell.sk) * qscale[i]);
    }
#pragma unroll
    for (int i = 0; i < Heads; ++i) {
      const float mm = fmaxf(mx[i], dot[i]);
      float a, b;
      if constexpr (OneExp) {
        // For finite logits the larger term is exp(0) = 1 exactly. The other
        // exponent is always negative; preserve the eight FP32 reduction stripes.
        const float u = __expf(-fabsf(mx[i] - dot[i]));
        a = mx[i] >= dot[i] ? 1.f : u;
        b = mx[i] >= dot[i] ? u : 1.f;
      } else {
        a = __expf(mx[i] - mm);
        b = __expf(dot[i] - mm);
      }
      const float w = b * __half2float(cell.sv);
      den[i] = den[i] * a + b;
      mx[i] = mm;
      acc[i].x = __fmaf_rn(w, static_cast<float>(cell.val.x), acc[i].x * a);
      acc[i].y = __fmaf_rn(w, static_cast<float>(cell.val.y), acc[i].y * a);
      acc[i].z = __fmaf_rn(w, static_cast<float>(cell.val.z), acc[i].z * a);
      acc[i].w = __fmaf_rn(w, static_cast<float>(cell.val.w), acc[i].w * a);
    }
  };
  int t = begin + warp, slot = sliding ? t % ring : t;
  // Fetch a small stripe ahead. No speculative memory access past the prefix.
  for (; t + (Depth - 1) * Warps < end; t += Depth * Warps) {
    Cell cells[Depth];
#pragma unroll
    for (int j = 0; j < Depth; ++j) {
      cells[j] = fetch(slot);
      slot += Warps;
      if (sliding && slot >= ring) slot -= ring;
    }
#pragma unroll
    for (int j = 0; j < Depth; ++j) update(cells[j]);
  }
  for (; t < end; t += Warps) {
    update(fetch(slot));
    slot += Warps;
    if (sliding && slot >= ring) slot -= ring;
  }
  for (int j = warp; j < rows; j += Warps) {
    const bool visible = tree ? ((tree[m] >> j) & 1u) != 0 : j <= m;
    if (visible && positions[j] >= begin) {
      update(fetch(slots ? slots[j] : (sliding ? (n + j) % ring : n + j), true));
    }
  }
#pragma unroll
  for (int i = 0; i < Heads; ++i) {
    if (lane == 0) { maximum[i][warp] = mx[i]; sum[i][warp] = den[i]; }
    part[i][warp][lane] = acc[i];
  }
  __syncthreads();
  if (warp < Heads) {
    float global = -1e30f;
#pragma unroll
    for (int i = 0; i < Warps; ++i)
      if (sum[warp][i] > 0.f) global = fmaxf(global, maximum[warp][i]);
    float total = 0.f;
    float4 y = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < Warps; ++i) {
      const float w = sum[warp][i] > 0.f ? __expf(maximum[warp][i] - global) : 0.f;
      total += sum[warp][i] * w;
      const float4 a = part[warp][i][lane];
      y.x = __fmaf_rn(a.x, w, y.x); y.y = __fmaf_rn(a.y, w, y.y);
      y.z = __fmaf_rn(a.z, w, y.z); y.w = __fmaf_rn(a.w, w, y.w);
    }
    const float inv = total > 0.f ? 1.f / total : 0.f;
    reinterpret_cast<float4*>(out)[(m * QHeads + h + warp) * 32 + lane] =
        make_float4(y.x * inv, y.y * inv, y.z * inv, y.w * inv);
  }
}

inline bool use_muse_q8_one_exp() {
  static const bool enabled = [] {
    const char* value = std::getenv("BXD_Q8_ONE_EXP");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

inline bool use_muse_q8_grouped() {
  static const bool enabled = [] {
    const char* stock = std::getenv("BXD_MUSE_STOCK_ATTN");
    return !stock || stock[0] != '1';
  }();
  return enabled;
}

} // namespace axd::kern::gpu
