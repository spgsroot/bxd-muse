#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace axd::kern::gpu {
// Experimental, explicitly selected. Keep the original per-head FP16 scale and
// quantize Q8 values in groups of 32. Two signed nibbles per byte; no FP storage
// for the distant rows. One warp owns a head and each lane owns four dimensions.
struct alignas(4) ColdHead {
  uint16_t data[32];
  uint8_t step[4];
  __half scale;
};
struct ColdPair { ColdHead k, v; };
static_assert(sizeof(ColdPair) == 144);
struct ColdView {
  ColdPair* data = nullptr;
  int keep = 0;
  int ring = 0;
  __host__ __device__ int cutoff(int prefix) const {
    return prefix > keep ? (prefix - keep) & ~255 : 0;
  }
};

__device__ __forceinline__ void pack_cold_head(ColdHead& dst, const int8_t* src, __half scale, int lane) {
  const char4 v = reinterpret_cast<const char4*>(src)[lane];
  int peak = max(max(abs(int(v.x)), abs(int(v.y))), max(abs(int(v.z)), abs(int(v.w))));
#pragma unroll
  for (int d = 4; d; d >>= 1) peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, d, 8));
  const int step = max(1, (peak + 3) / 7);
  auto q = [=](int x) { return (max(-7, min(7, __float2int_rn(float(x) / step))) & 15); };
  dst.data[lane] = uint16_t(q(v.x) | (q(v.y)<<4) | (q(v.z)<<8) | (q(v.w)<<12));
  if ((lane & 7) == 0) dst.step[lane / 8] = uint8_t(step);
  if (lane == 0) dst.scale = scale;
}

static __global__ void pack_cold_rows(ColdView cold, int first, int end, const int8_t* k,
                                        const int8_t* v, const __half* ks, const __half* vs) {
  const int head = int(blockIdx.x) * 8 + int(threadIdx.x) / 32;
  const int row = first + head / 2;
  if (row >= end) return;
  const int h = (row % cold.ring) * 2 + (head & 1);
  auto& dst = cold.data[row * 2 + (head & 1)];
  pack_cold_head(dst.k, k + h * 128, ks[h], threadIdx.x & 31);
  pack_cold_head(dst.v, v + h * 128, vs[h], threadIdx.x & 31);
}

__device__ __forceinline__ unsigned unpack_cold4(const ColdHead& h, int lane) {
  const unsigned word = h.data[lane];
  const int step = h.step[lane / 8];
  unsigned result = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int level = (int((word >> (4*j)) & 15u) ^ 8) - 8;
    result |= (unsigned(level * step) & 255u) << (j*8);
  }
  return result;
}
} // namespace axd::kern::gpu
