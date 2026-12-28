// SPDX-License-Identifier: Apache-2.0
// The 4-bit projections of the DFlash2 drafter.
//
// Blocks of 64 outputs by 64 inputs, 2 KB each: [out/64][in/64][out_tile 0..3][lane 0..31][k_tile 0..3]. The scales of a
// block are [lane16][out_tile]. A code n stands for (n - 8) * scale. PackG64TiledKernel writes them.
#pragma once
#include "../../../gfx1151/cache_hints.h"
#include "formats.h"

namespace crucible::nemochonk::kernels::draft_q4 {
using B16 = short __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
using Dwords4 = uint32_t __attribute__((ext_vector_type(4)));
using Dwords8 = uint32_t __attribute__((ext_vector_type(8)));
using BfPair = __bf16 __attribute__((ext_vector_type(2)));

// A wave reads whole blocks and uses each input row for T tiles of 16 outputs.
// BF16 holds 16 + n exactly for a code n, so a shift and one logic operation expand two weights. The sum of the inputs of a
// row times 24 takes the offset out again. The sums of a block are in units of its scale.
template <int RM>
constexpr int kQ4Tiles = RM == 4 ? 2 : 4;

// By value: a bit cast of one element of a vector reads element 0.
__device__ __forceinline__ float AddPair(float sum, uint32_t pair) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(BfPair, pair), __builtin_bit_cast(BfPair, 0x3F803F80u), sum, false);
}

template <int RM>
__global__ void __launch_bounds__(256) Q4BlockKernel(const float* __restrict__ x, int rows,
                                                     const uint32_t* __restrict__ codes,
                                                     const uint16_t* __restrict__ scales, int out_dim, int in_dim,
                                                     float* __restrict__ out, int out_stride) {
  constexpr int T = kQ4Tiles<RM>;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, i = lane & 15;
  const int tile0 = int(blockIdx.x) * T, row0 = int(blockIdx.y) * (RM * 16);
  const int blocks = in_dim >> 6;
  const size_t first = size_t(tile0 >> 2) * size_t(blocks);
  const auto stream = crucible::StreamRsrc(codes + (first << 9), uint32_t(blocks) << 11);
  const uint16_t* scale = scales + (first << 6) + size_t(i * 4 + (tile0 & 3));
  F8 acc[T][RM] = {};

  if (wave < blocks) {
    struct Block { Dwords4 words[T]; uint32_t scales[T / 2]; };
    struct Inputs { Dwords4 x[RM][4]; };
    auto weights = [&](int g, Block& b) {
#pragma unroll
      for (int t = 0; t < T; ++t)
        b.words[t] = __builtin_amdgcn_raw_buffer_load_b128(
            stream, uint32_t(g) << 11 | uint32_t((tile0 & 3) + t) << 9 | uint32_t(lane) << 4, 0, 4);
#pragma unroll
      for (int t = 0; t < T; t += 2) b.scales[t / 2] = *reinterpret_cast<const uint32_t*>(scale + size_t(g) * 64u + size_t(t));
    };
    auto inputs = [&](int k, Inputs& in) {
#pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        // The output of a row past the end is not stored.
        const auto* row = reinterpret_cast<const Dwords4*>(x + size_t(min(row0 + rm * 16 + i, rows - 1)) * size_t(in_dim) + size_t(k));
#pragma unroll
        for (int q = 0; q < 4; ++q) in.x[rm][q] = row[q];
      }
    };
    Block next;
    Inputs ahead;
    weights(wave, next);
    if constexpr (RM < 4) inputs(wave * 64, ahead);
    for (int g = wave; g < blocks; g += 8) {
      const Block cur = next;
      const bool more = g + 8 < blocks;
      if (more) weights(g + 8, next);
      float total[RM] = {};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        // The large tile cannot keep four rows of lookahead beside 64 accumulators on gfx1151.
        if constexpr (RM == 4) inputs(g * 64 + kt * 16, ahead);
        Dwords8 a[RM];
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const Dwords4 v = ahead.x[rm][j >> 1];
            a[rm][j] = v[2 * j & 3] >> 16 | (v[(2 * j & 3) + 1] & 0xFFFF0000u);
            total[rm] = AddPair(total[rm], a[rm][j]);
          }
        }
        // A branch at the last load, or a free order of the loads, needs more registers than a wave has.
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (RM < 4) inputs(kt < 3 ? g * 64 + (kt + 1) * 16 : more ? (g + 8) * 64 : 0, ahead);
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
        for (int j = 0; j < 8; ++j) {  // Lane j of acc has row 2 * j in the lower half and row 2 * j + 1 in the upper half.
          const int even = __builtin_amdgcn_readlane(__float_as_int(total[rm]), 2 * j);
          const int odd = __builtin_amdgcn_readlane(__float_as_int(total[rm]), 2 * j + 1);
          const float sum = __int_as_float(half ? odd : even);
#pragma unroll
          for (int t = 0; t < T; ++t) acc[t][rm][j] = fmaf(-24.0f, sum, acc[t][rm][j]) * unit[t];
        }
      }
    }
  }
  __shared__ float partial[T][8][8][32];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    if (row0 + rm * 16 >= rows) break;
    if (rm > 0) __syncthreads();
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
      for (int j = 0; j < 8; ++j) partial[t][wave][j][lane] = acc[t][rm][j];
    }
    __syncthreads();
    const int r = row0 + rm * 16 + 2 * wave + half;
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const int col = (tile0 + t) * 16 + i;
      if (r < rows && col < out_dim) {
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < 8; ++p) sum += partial[t][p][wave][lane];
        out[size_t(r) * out_stride + col] = format::Expand(format::Bfloat(sum));
      }
    }
  }
}

inline void Launch(const float* x, int rows, const uint32_t* codes, const uint16_t* scales, int out_dim, int in_dim, float* out,
                   int out_stride, hipStream_t stream) {
  auto run = [&]<int RM>() {
    constexpr int cols = 16 * kQ4Tiles<RM>;
    Q4BlockKernel<RM><<<dim3((out_dim + cols - 1) / cols, (rows + 16 * RM - 1) / (16 * RM)), 256, 0, stream>>>(
        x, rows, codes, scales, out_dim, in_dim, out, out_stride);
  };
  if (rows > 32) run.template operator()<4>();
  else if (rows > 16) run.template operator()<2>();
  else run.template operator()<1>();
}
}  // namespace crucible::nemochonk::kernels::draft_q4
