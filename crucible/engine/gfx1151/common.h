// Shared device helpers for the Crucible engine (gfx1151, wave32).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "../runtime/fatal.h"
#include "cache_hints.h"
#include "fp16_clamp.h"
#include "limits.h"
#include "wht128_dpp.h"

// A failed HIP call: crucible::HipFailed prints the error and exits 1 (the CLI), or throws FatalError inside a C ABI
// call (runtime/fatal.h), so a host process outlives a device failure.
#ifndef HIP_OK
#define HIP_OK(x)                                                                         \
  do {                                                                                    \
    hipError_t e_ = (x);                                                                  \
    if (e_ != hipSuccess) crucible::HipFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)
#endif

// HIP_OK for destructors and other cleanup: it never throws (crucible::HipCleanupFailed). In the CLI it exits 1 as
// HIP_OK does; inside a C ABI call the failure is counted and the call returns CRUCIBLE_E_DEVICE.
#ifndef HIP_OK_CLEANUP
#define HIP_OK_CLEANUP(x)                                                                             \
  do {                                                                                                \
    hipError_t e_ = (x);                                                                              \
    if (e_ != hipSuccess) crucible::HipCleanupFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)
#endif

namespace crucible {

__device__ __forceinline__ float Bf16(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
// Clamped IEEE-754 RNE float32 <-> float16 helpers for 2-byte bulk prefill residual stream (pf_H_).
__device__ __forceinline__ uint16_t Fp16FromFloat(float x) {
  return __half_as_ushort(__float2half_rn(ClampFp16Range(x)));
}
__device__ __forceinline__ float Fp16ToFloat(uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ uint32_t Fp16Pack2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(ClampFp16Range(lo), ClampFp16Range(hi));
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void Fp16Unpack2(uint32_t w, float& lo, float& hi) {
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
  lo = f.x;
  hi = f.y;
}
__device__ __forceinline__ void Fp16ResidualAdd4(uint16_t* dst4, const float v[4], float scale) {
  const uint2 cur = *reinterpret_cast<const uint2*>(dst4);
  float h0, h1, h2, h3;
  Fp16Unpack2(cur.x, h0, h1);
  Fp16Unpack2(cur.y, h2, h3);
  h0 = fmaf(scale, v[0], h0);
  h1 = fmaf(scale, v[1], h1);
  h2 = fmaf(scale, v[2], h2);
  h3 = fmaf(scale, v[3], h3);
  *reinterpret_cast<uint2*>(dst4) = make_uint2(Fp16Pack2(h0, h1), Fp16Pack2(h2, h3));
}
__device__ __forceinline__ float RoundH(float v) { return __half2float(__float2half(v)); }
__device__ __forceinline__ float Sigmoid(float v) { return 1.f / (1.f + __expf(-v)); }
__device__ __forceinline__ float Silu(float v) { return v / (1.f + __expf(-v)); }

// Cross-lane XOR exchange by gfx1151 DPP / permlanex16 (0 ds_bpermute, 0 LDS wait).
// Falls back to __shfl_xor on CPU emulation or non-gfx1151 targets.
template <int M, class T>
__device__ __forceinline__ T LaneXor(T v) {
  static_assert(sizeof(T) == 4 && (M == 1 || M == 2 || M == 4 || M == 8 || M == 16));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1151__)
  int x = __builtin_bit_cast(int, v);
  if constexpr (M == 16) x = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, true);
  else x = __builtin_amdgcn_mov_dpp(x, 0x160 + M, 0xf, 0xf, true);
  return __builtin_bit_cast(T, x);
#else
  return __shfl_xor(v, M, 32);
#endif
}

__device__ __forceinline__ float WaveSum(float v) {
  v += LaneXor<1>(v);
  v += LaneXor<2>(v);
  v += LaneXor<4>(v);
  v += LaneXor<8>(v);
  return v + LaneXor<16>(v);
}

__device__ __forceinline__ float WaveSumDesc(float v) {
  v += LaneXor<16>(v);
  v += LaneXor<8>(v);
  v += LaneXor<4>(v);
  v += LaneXor<2>(v);
  return v + LaneXor<1>(v);
}

__device__ __forceinline__ float WaveMax(float v) {
  v = fmaxf(v, LaneXor<16>(v));
  v = fmaxf(v, LaneXor<8>(v));
  v = fmaxf(v, LaneXor<4>(v));
  v = fmaxf(v, LaneXor<2>(v));
  return fmaxf(v, LaneXor<1>(v));
}

__device__ __forceinline__ unsigned WaveMin(unsigned v) {
  v = min(v, LaneXor<16>(v));
  v = min(v, LaneXor<8>(v));
  v = min(v, LaneXor<4>(v));
  v = min(v, LaneXor<2>(v));
  return min(v, LaneXor<1>(v));
}

__device__ __forceinline__ float WaveMax16(float v) {
  v = fmaxf(v, LaneXor<8>(v));
  v = fmaxf(v, LaneXor<4>(v));
  v = fmaxf(v, LaneXor<2>(v));
  return fmaxf(v, LaneXor<1>(v));
}

__device__ __forceinline__ float WaveSum16(float v) {
  v += LaneXor<8>(v);
  v += LaneXor<4>(v);
  v += LaneXor<2>(v);
  return v + LaneXor<1>(v);
}

__device__ __forceinline__ int WaveMax8(int v) {
  v = max(v, LaneXor<4>(v));
  v = max(v, LaneXor<2>(v));
  return max(v, LaneXor<1>(v));
}

// Sum over a whole block of NT threads; `red` holds NT/32 floats. Every thread
// gets the same fixed-order result.
template <int NT>
__device__ __forceinline__ float BlockSum(float v, float* red) {
  v = WaveSum(v);
  const int w = threadIdx.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) t += red[i];
  return t;
}

}  // namespace crucible
