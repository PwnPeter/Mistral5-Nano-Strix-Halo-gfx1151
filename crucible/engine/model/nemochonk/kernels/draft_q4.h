// SPDX-License-Identifier: Apache-2.0
// The 4-bit projections of the DFlash2 drafter (Wave 16: BF16 activations, fused SwiGLU, 40-CU exact-wave Split-K).
//
// Blocks of 64 outputs by 64 inputs, 2 KB each: [out/64][in/64][out_tile 0..3][lane 0..31][k_tile 0..3]. The scales of a
// block are [lane16][out_tile]. A code n stands for (n - 8) * scale. PackG64TiledKernel writes them.
#pragma once
#include "../../../gfx1151/cache_hints.h"
#include "formats.h"
#include "wave7.h"

namespace crucible::nemochonk::kernels::draft_q4 {
using B16 = short __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
using Dwords4 = uint32_t __attribute__((ext_vector_type(4)));
using Dwords8 = uint32_t __attribute__((ext_vector_type(8)));
using BfPair = __bf16 __attribute__((ext_vector_type(2)));

inline constexpr int kMaxSplitK = 5;

// A wave reads whole blocks and uses each input row for T tiles of 16 outputs.
// BF16 holds 16 + n exactly for a code n, so a shift and one logic operation expand two weights. The sum of the inputs of a
// row times 24 takes the offset out again. The sums of a block are in units of its scale.
template <int RM>
constexpr int kQ4Tiles = RM == 4 ? 2 : 4;

// By value: a bit cast of one element of a vector reads element 0.
__device__ __forceinline__ float AddPair(float sum, uint32_t pair) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(BfPair, pair), __builtin_bit_cast(BfPair, 0x3F803F80u), sum, false);
}

template <typename ActT>
__device__ __forceinline__ void StoreAct(ActT* dst, size_t idx, float sum) {
  if constexpr (std::is_same_v<ActT, uint16_t>) {
    dst[idx] = format::Bfloat(sum);
  } else {
    dst[idx] = format::Expand(format::Bfloat(sum));
  }
}

template <int RM, typename ActT>
struct Q4Inputs {
  static constexpr int kVecs = std::is_same_v<ActT, uint16_t> ? 2 : 4;
  Dwords4 x[RM][kVecs];

  __device__ __forceinline__ void Load(const ActT* __restrict__ src, int row0, int i, int rows, int in_dim, int k) {
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      const size_t r = size_t(min(row0 + rm * 16 + i, rows - 1));
      const auto* row = reinterpret_cast<const Dwords4*>(src + r * size_t(in_dim) + size_t(k));
#pragma unroll
      for (int q = 0; q < kVecs; ++q) x[rm][q] = row[q];
    }
  }

  __device__ __forceinline__ void Pack(Dwords8 (&a)[RM], float (&total)[RM]) const {
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      if constexpr (std::is_same_v<ActT, uint16_t>) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          a[rm][j] = x[rm][0][j];
          total[rm] = AddPair(total[rm], a[rm][j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          a[rm][4 + j] = x[rm][1][j];
          total[rm] = AddPair(total[rm], a[rm][4 + j]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const Dwords4 v = x[rm][j >> 1];
          a[rm][j] = v[2 * j & 3] >> 16 | (v[(2 * j & 3) + 1] & 0xFFFF0000u);
          total[rm] = AddPair(total[rm], a[rm][j]);
        }
      }
    }
  }
};

template <int RM, int T, int Waves, typename ActT>
__device__ __forceinline__ void Q4AccumRange(const ActT* __restrict__ x, int rows, const uint32_t* __restrict__ codes,
                                             const uint16_t* __restrict__ scales, int in_dim, int tile0, int row0,
                                             int g_begin, int g_end, int wave, int lane, F8 (&acc)[T][RM]) {
  const int half = lane >> 4, i = lane & 15;
  const int blocks = in_dim >> 6;
  const size_t first = size_t(tile0 >> 2) * size_t(blocks);
  const auto stream = crucible::StreamRsrc(codes + (first << 9), uint32_t(blocks) << 11);
  const uint16_t* scale = scales + (first << 6) + size_t(i * 4 + (tile0 & 3));
  const int g0 = g_begin + wave;
  if (g0 >= g_end) return;

  struct Block { Dwords4 words[T]; uint32_t scales[T / 2]; };
  auto weights = [&](int g, Block& b) {
#pragma unroll
    for (int t = 0; t < T; ++t)
      b.words[t] = __builtin_amdgcn_raw_buffer_load_b128(
          stream, uint32_t(g) << 11 | uint32_t((tile0 & 3) + t) << 9 | uint32_t(lane) << 4, 0, 4);
#pragma unroll
    for (int t = 0; t < T; t += 2) b.scales[t / 2] = *reinterpret_cast<const uint32_t*>(scale + size_t(g) * 64u + size_t(t));
  };
  Block next;
  Q4Inputs<RM, ActT> ahead;
  weights(g0, next);
  if constexpr (RM < 4) ahead.Load(x, row0, i, rows, in_dim, g0 * 64);
  for (int g = g0; g < g_end; g += Waves) {
    const Block cur = next;
    const bool more = g + Waves < g_end;
    if (more) weights(g + Waves, next);
    float total[RM] = {};
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      if constexpr (RM == 4) ahead.Load(x, row0, i, rows, in_dim, g * 64 + kt * 16);
      Dwords8 a[RM];
      ahead.Pack(a, total);
      __builtin_amdgcn_sched_barrier(0);
      if constexpr (RM < 4) ahead.Load(x, row0, i, rows, in_dim, kt < 3 ? g * 64 + (kt + 1) * 16 : more ? (g + Waves) * 64 : 0);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const uint32_t own = cur.words[t][kt];
        const uint32_t peer = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xFEDCBA98u, false, false);
        const uint32_t word[2] = {half ? peer : own, half ? own : peer};
        B16 b;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t w = word[j >> 2], at = j & 3;
          const uint32_t pair = ((at ? w >> (4 * at - 3) : w << 3) & 0x00780078u) | 0x41804180u;
          b[2 * j] = short(pair);
          b[2 * j + 1] = short(pair >> 16);
        }
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) acc[t][rm] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32((B16)a[rm], b, acc[t][rm]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    float unit[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int high = 16 * (t & 1);
      unit[t] = format::Expand(uint16_t(cur.scales[t / 2] >> high));
      if (more) unit[t] *= __builtin_amdgcn_rcpf(format::Expand(uint16_t(next.scales[t / 2] >> high)));
    }
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int even = __builtin_amdgcn_readlane(__float_as_int(total[rm]), 2 * j);
        const int odd = __builtin_amdgcn_readlane(__float_as_int(total[rm]), 2 * j + 1);
        const float sum = __int_as_float(half ? odd : even);
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t][rm][j] = fmaf(-24.0f, sum, acc[t][rm][j]) * unit[t];
      }
    }
  }
}

template <int RM, int T, typename ActT>
__device__ __forceinline__ void Q4ReduceStore(const F8 (&acc)[T][RM], int rows, int out_dim, int tile0, int row0,
                                              int wave, int lane, ActT* __restrict__ out, int out_stride) {
  const int half = lane >> 4, i = lane & 15;
  __shared__ float partial[T][8][8][32];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    if (row0 + rm * 16 >= rows) break;
    if (rm > 0) __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) partial[t][wave][j][lane] = acc[t][rm][j];
    __syncthreads();
    const int r = row0 + rm * 16 + 2 * wave + half;
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int col = (tile0 + t) * 16 + i;
      if (r < rows && col < out_dim) {
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) sum += partial[t][p][wave][lane];
        StoreAct(out, size_t(r) * out_stride + col, sum);
      }
    }
  }
}

template <int RM>
__global__ void __launch_bounds__(256) Q4BlockKernel(const float* __restrict__ x, int rows,
                                                     const uint32_t* __restrict__ codes,
                                                     const uint16_t* __restrict__ scales, int out_dim, int in_dim,
                                                     float* __restrict__ out, int out_stride) {
  constexpr int T = kQ4Tiles<RM>;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int tile0 = int(blockIdx.x) * T, row0 = int(blockIdx.y) * (RM * 16);
  F8 acc[T][RM] = {};
  Q4AccumRange<RM, T, 8, float>(x, rows, codes, scales, in_dim, tile0, row0, 0, in_dim >> 6, wave, lane, acc);
  Q4ReduceStore<RM, T, float>(acc, rows, out_dim, tile0, row0, wave, lane, out, out_stride);
}

template <int RM>
__global__ void __launch_bounds__(256) Q4BlockKernelBf16(const uint16_t* __restrict__ x, int rows,
                                                         const uint32_t* __restrict__ codes,
                                                         const uint16_t* __restrict__ scales, int out_dim, int in_dim,
                                                         uint16_t* __restrict__ out, int out_stride) {
  constexpr int T = kQ4Tiles<RM>;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int tile0 = int(blockIdx.x) * T, row0 = int(blockIdx.y) * (RM * 16);
  F8 acc[T][RM] = {};
  Q4AccumRange<RM, T, 8, uint16_t>(x, rows, codes, scales, in_dim, tile0, row0, 0, in_dim >> 6, wave, lane, acc);
  Q4ReduceStore<RM, T, uint16_t>(acc, rows, out_dim, tile0, row0, wave, lane, out, out_stride);
}

// Wave 16: Fused interleaved [gate32, up32] Q4 projection + SwiGLU epilogue (0 extra VGPRs/LDS vs Q4BlockKernel!).
// Each 64-col Q4 block packs gate[b*32..b*32+31] in out_tiles 0..1 and up[b*32..b*32+31] in out_tiles 2..3.
template <int RM, typename ActT>
__global__ void __launch_bounds__(256) Q4BlockSwiGLUKernel(const ActT* __restrict__ x, int rows,
                                                           const uint32_t* __restrict__ codes,
                                                           const uint16_t* __restrict__ scales, int inter_dim,
                                                           int in_dim, ActT* __restrict__ out, int out_stride) {
  static_assert(RM <= 2);
  constexpr int T = 4;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, half = lane >> 4, i = lane & 15;
  const int tile0 = int(blockIdx.x) * T, row0 = int(blockIdx.y) * (RM * 16);
  F8 acc[T][RM] = {};
  Q4AccumRange<RM, T, 8, ActT>(x, rows, codes, scales, in_dim, tile0, row0, 0, in_dim >> 6, wave, lane, acc);
  __shared__ float partial[T][8][8][32];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    if (row0 + rm * 16 >= rows) break;
    if (rm > 0) __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int j = 0; j < 8; ++j) partial[t][wave][j][lane] = acc[t][rm][j];
    __syncthreads();
    const int r = row0 + rm * 16 + 2 * wave + half;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      const int col = (int(blockIdx.x) * 2 + t) * 16 + i;
      if (r < rows && col < inter_dim) {
        float g_sum = 0.0f, u_sum = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          g_sum += partial[t][p][wave][lane];
          u_sum += partial[t + 2][p][wave][lane];
        }
        g_sum = format::Expand(format::Bfloat(g_sum));
        u_sum = format::Expand(format::Bfloat(u_sum));
        const float act = g_sum / (1.0f + __expf(-g_sum)) * u_sum;
        StoreAct(out, size_t(r) * out_stride + col, act);
      }
    }
  }
}

// Wave 16: 40-CU exact-wave Split-K Q4 projection (eliminates 24-WG conv_proj & 48-WG o_proj/down_proj tail waves!).
// Waves=4 (128 threads, 16 KiB LDS -> 4 WGs/CU) for in_dim=3072 (120/240 WGs); Waves=8 (256 threads) for in_dim=12288 (240 WGs).
template <int Waves, typename ActT>
__global__ void __launch_bounds__(Waves * 32) Q4BlockSplitKernel(const ActT* __restrict__ x, int rows,
                                                                 const uint32_t* __restrict__ codes,
                                                                 const uint16_t* __restrict__ scales, int out_dim,
                                                                 int in_dim, int split_k, float* __restrict__ partial_out) {
  constexpr int T = 4;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, half = lane >> 4, i = lane & 15;
  const int tile0 = int(blockIdx.x) * T;
  const int sp = int(blockIdx.y);
  const int blocks = in_dim >> 6;
  const int g_begin = (sp * blocks) / split_k;
  const int g_end = ((sp + 1) * blocks) / split_k;
  F8 acc[T][1] = {};
  Q4AccumRange<1, T, Waves, ActT>(x, rows, codes, scales, in_dim, tile0, 0, g_begin, g_end, wave, lane, acc);
  __shared__ float partial[T][Waves][8][32];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int j = 0; j < 8; ++j) partial[t][wave][j][lane] = acc[t][0][j];
  __syncthreads();
  constexpr int kPasses = 8 / Waves;
#pragma unroll
  for (int pass = 0; pass < kPasses; ++pass) {
    const int j_idx = wave + pass * Waves;
    const int r = 2 * j_idx + half;
    if (r < rows) {
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const int col = (tile0 + t) * 16 + i;
        if (col < out_dim) {
          float sum = 0.0f;
#pragma unroll
          for (int p = 0; p < Waves; ++p) sum += partial[t][p][j_idx][lane];
          partial_out[(size_t(sp) * size_t(rows) + size_t(r)) * size_t(out_dim) + size_t(col)] = sum;
        }
      }
    }
  }
}

// Deterministic ascending split-K reduction into packed BF16 or FP32 output (0 LDS, <= 20 VGPRs, 0 spills).
template <typename ActT>
__global__ void __launch_bounds__(256) Q4SplitReduceKernel(const float* __restrict__ partial_out, int rows, int out_dim,
                                                           int split_k, ActT* __restrict__ out, int out_stride) {
  const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
  const int total = rows * out_dim;
  if (idx >= total) return;
  const int r = idx / out_dim;
  const int col = idx - r * out_dim;
  float sum = 0.0f;
  const size_t stride = size_t(total);
  for (int sp = 0; sp < split_k; ++sp) sum += partial_out[size_t(sp) * stride + size_t(idx)];
  StoreAct(out, size_t(r) * size_t(out_stride) + size_t(col), sum);
}

inline void Launch(const float* x, int rows, const uint32_t* codes, const uint16_t* scales, int out_dim, int in_dim,
                   float* out, int out_stride, hipStream_t stream) {
  auto run = [&]<int RM>() {
    constexpr int cols = 16 * kQ4Tiles<RM>;
    Q4BlockKernel<RM><<<dim3((out_dim + cols - 1) / cols, (rows + 16 * RM - 1) / (16 * RM)), 256, 0, stream>>>(
        x, rows, codes, scales, out_dim, in_dim, out, out_stride);
  };
  if (rows > 32) run.template operator()<4>();
  else if (rows > 16) run.template operator()<2>();
  else run.template operator()<1>();
}

inline void LaunchBf16(const uint16_t* x, int rows, const uint32_t* codes, const uint16_t* scales, int out_dim,
                       int in_dim, uint16_t* out, int out_stride, hipStream_t stream) {
  auto run = [&]<int RM>() {
    constexpr int cols = 16 * kQ4Tiles<RM>;
    Q4BlockKernelBf16<RM><<<dim3((out_dim + cols - 1) / cols, (rows + 16 * RM - 1) / (16 * RM)), 256, 0, stream>>>(
        x, rows, codes, scales, out_dim, in_dim, out, out_stride);
  };
  if (rows > 32) run.template operator()<4>();
  else if (rows > 16) run.template operator()<2>();
  else run.template operator()<1>();
}

template <typename ActT>
inline void LaunchExactWave(const ActT* x, int rows, const uint32_t* codes, const uint16_t* scales, int out_dim,
                            int in_dim, ActT* out, int out_stride, float* split_buf, size_t split_buf_elems,
                            hipStream_t stream) {
  const int tiles64 = (out_dim + 63) / 64;
  const int blocks = in_dim >> 6;
  const bool use_split5 = wave16::cu40_waves && split_buf != nullptr && rows <= 16 && blocks >= 40 &&
                          (tiles64 % 40) != 0 && tiles64 <= 48 &&
                          split_buf_elems >= size_t(kMaxSplitK) * size_t(rows) * size_t(out_dim);
  if (use_split5) {
    if (blocks >= 80) {
      Q4BlockSplitKernel<8, ActT><<<dim3(tiles64, kMaxSplitK), 256, 0, stream>>>(
          x, rows, codes, scales, out_dim, in_dim, kMaxSplitK, split_buf);
    } else {
      Q4BlockSplitKernel<4, ActT><<<dim3(tiles64, kMaxSplitK), 128, 0, stream>>>(
          x, rows, codes, scales, out_dim, in_dim, kMaxSplitK, split_buf);
    }
    const int total = rows * out_dim;
    Q4SplitReduceKernel<ActT><<<(total + 255) / 256, 256, 0, stream>>>(
        split_buf, rows, out_dim, kMaxSplitK, out, out_stride);
    return;
  }
  if constexpr (std::is_same_v<ActT, uint16_t>) {
    LaunchBf16(x, rows, codes, scales, out_dim, in_dim, out, out_stride, stream);
  } else {
    Launch(x, rows, codes, scales, out_dim, in_dim, out, out_stride, stream);
  }
}

template <typename ActT>
inline void LaunchSwiGLU(const ActT* x, int rows, const uint32_t* codes, const uint16_t* scales, int inter_dim,
                         int in_dim, ActT* out, int out_stride, hipStream_t stream) {
  const int gx = (inter_dim + 31) / 32;
  if (rows > 16) {
    Q4BlockSwiGLUKernel<2, ActT><<<dim3(gx, (rows + 31) / 32), 256, 0, stream>>>(
        x, rows, codes, scales, inter_dim, in_dim, out, out_stride);
  } else {
    Q4BlockSwiGLUKernel<1, ActT><<<dim3(gx, 1), 256, 0, stream>>>(
        x, rows, codes, scales, inter_dim, in_dim, out, out_stride);
  }
}
}  // namespace crucible::nemochonk::kernels::draft_q4
