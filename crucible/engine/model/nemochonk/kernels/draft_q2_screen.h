// SPDX-License-Identifier: Apache-2.0
// Wave 16 2-bit Lloyd-Max G64 draft screen + exact 32-row native BF16 rescore for NemoChonk DFlash-2 on gfx1151.
//
// Memory layout (100% coalesced Wave32 512B nontemporal streaming bursts, 0 LDS weight transpose):
//   - Codes:  [v_tile = ceil(V/16)][g_pair = H/128][lane = 0..31][4 dwords] = V * H / 4 bytes (201.3 MB @ 262K x 3072)
//   - Scales: [v_tile = ceil(V/16)][g_pair = H/128][row16 = 0..15][2 bf16] = V * H / 32 bytes (25.2 MB @ 262K x 3072)
//   - Total:  226.5 MB vs 427.8 MB Q4 screen (-201.3 MB / -47% draft head UMA traffic, 100% 262K vocab coverage!)
//   - Code q in {0,1,2,3} reconstructs w_hat = (q - 1.5) * scale = ((4 + q) - 5.5) * scale, expanding two BF16
//     values in one shift + v_and_or_b32 (((w << s) & 0x00600060u) | 0x40804080u) directly into BF16 WMMA!
//   - Followed by a 32-row exact native BF16 rescore (0.8 MB, < 10 us) so selector unary logits are exact.
#pragma once
#include "../../../gfx1151/cache_hints.h"
#include "../../../gfx1151/common.h"
#include "formats.h"
#include "huffman_wave.h"
#include "wave7.h"

#include <cmath>
#include <cstdint>

namespace crucible::nemochonk::kernels::draft_q2 {

struct NativeHeadRef {
  const uint32_t* words = nullptr;
  const huffman::Row* index = nullptr;
  const uint32_t* table = nullptr;
  unsigned word_count = 0;
  unsigned rows = 0;
  unsigned escape_bits = 0;
  bool Valid() const noexcept { return words != nullptr && index != nullptr && table != nullptr && rows > 0; }
};

using B16 = short __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
using Dwords4 = uint32_t __attribute__((ext_vector_type(4)));
using Dwords8 = uint32_t __attribute__((ext_vector_type(8)));
using BfPair = __bf16 __attribute__((ext_vector_type(2)));

inline constexpr int kQ2Chunks = 160;  // 4 WGs/CU across 40 CUs (zero tail wave!)

inline constexpr size_t Q2PaddedVocab(int vocab) noexcept {
  return size_t((vocab + 127) & ~127);
}

inline constexpr size_t Q2CodesBytes(int vocab, int width) noexcept {
  return Q2PaddedVocab(vocab) * size_t(width >> 2);
}

inline constexpr size_t Q2ScalesBytes(int vocab, int width) noexcept {
  return Q2PaddedVocab(vocab) * size_t(width >> 6) * sizeof(uint16_t);
}

__device__ __forceinline__ float AddPairBf16(float sum, uint32_t pair) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(BfPair, pair),
                                         __builtin_bit_cast(BfPair, 0x3F803F80u), sum, false);
}

__device__ __forceinline__ bool BetterCandQ2(float v, int id, float bv, int bid) {
  return v > bv || (v == bv && (bid < 0 || (id >= 0 && id < bid)));
}

__device__ __forceinline__ void InsertTop32WaveQ2(float& tv, int& tid_reg, float cand_v, int cand_id, bool active,
                                                  int lane) {
  const float min_v = __shfl(tv, 31);
  const int min_id = __shfl(tid_reg, 31);
  unsigned mask = __ballot(active && BetterCandQ2(cand_v, cand_id, min_v, min_id));
  while (mask) {
    const int src = __ffs(mask) - 1;
    mask &= (mask - 1u);
    const float cv = __shfl(cand_v, src);
    const int cid = __shfl(cand_id, src);
    const float cur_min_v = __shfl(tv, 31);
    const int cur_min_id = __shfl(tid_reg, 31);
    if (!BetterCandQ2(cv, cid, cur_min_v, cur_min_id)) continue;
    const unsigned ge_mask = __ballot(BetterCandQ2(cv, cid, tv, tid_reg));
    const int ins = __ffs(ge_mask) - 1;
    const float prev_v = __shfl_up(tv, 1);
    const int prev_id = __shfl_up(tid_reg, 1);
    if (lane == ins) {
      tv = cv;
      tid_reg = cid;
    } else if (lane > ins) {
      tv = prev_v;
      tid_reg = prev_id;
    }
  }
}

// Expands 16 even/odd-packed 2-bit codes in `w` into BF16 values {4.0, 5.0, 6.0, 7.0} (zero arithmetic!).
__device__ __forceinline__ B16 UnpackQ2ToB16(uint32_t w) {
  B16 b;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t shifted = (j < 3) ? (w << (5 - 2 * j)) : (w >> (2 * j - 5));
    const uint32_t pair = (shifted & 0x00600060u) | 0x40804080u;
    b[2 * j] = short(pair);
    b[2 * j + 1] = short(pair >> 16);
  }
  return b;
}

__device__ __forceinline__ void PackQ2Group64(float x, float y, int row, int g, int width, int lane,
                                              uint32_t* __restrict__ dst_codes, uint16_t* __restrict__ dst_scales) {
  float ww = crucible::WaveSum(x * x + y * y);
  float s = sqrtf(ww * (1.0f / 64.0f)) * 0.995f;
  auto quant = [](float v, float sc) -> int {
    if (!(sc > 0.0f)) return 1;
    return int(fminf(3.0f, fmaxf(0.0f, rintf(v / sc + 1.5f))));
  };
#pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const float cx = float(quant(x, s)) - 1.5f;
    const float cy = float(quant(y, s)) - 1.5f;
    const float xy = crucible::WaveSum(cx * x + cy * y);
    const float xx = crucible::WaveSum(cx * cx + cy * cy);
    s = (xx > 0.0f && xy > 0.0f) ? (xy / xx) : 0.0f;
  }
  uint16_t sbits = (s >= 0x1p-100f && isfinite(s)) ? format::Bfloat(s) : uint16_t(0);
  const float sc = format::Expand(sbits);
  const int qx = quant(x, sc);
  const int qy = quant(y, sc);

  const int kt = lane >> 3;
  const int sub = lane & 7;
  uint32_t word = (uint32_t(qx) << (2 * sub)) | (uint32_t(qy) << (16 + 2 * sub));
  word |= __shfl_xor(word, 1);
  word |= __shfl_xor(word, 2);
  word |= __shfl_xor(word, 4);

  const int v_tile = row >> 4;
  const int i = row & 15;
  const int g_pair = g >> 1;
  const int g_sub = g & 1;
  const int g_pairs = width >> 7;
  const size_t pair_idx = size_t(v_tile) * size_t(g_pairs) + size_t(g_pair);
  if (lane == 0) dst_scales[pair_idx * 32u + size_t(i) * 2u + size_t(g_sub)] = sbits;
  if (sub == 0) {
    const int half = kt >> 1;
    const int d_idx = g_sub * 2 + (kt & 1);
    const int dst_lane = half * 16 + i;
    dst_codes[(pair_idx * 32u + size_t(dst_lane)) * 4u + size_t(d_idx)] = word;
  }
}

__global__ void __launch_bounds__(32) PackQ2G64FromBf16Kernel(const uint16_t* __restrict__ src_bf16, int row_offset,
                                                              int num_rows, int width, uint32_t* __restrict__ dst_codes,
                                                              uint16_t* __restrict__ dst_scales) {
  const int g = int(blockIdx.x);
  const int local_row = int(blockIdx.y);
  const int lane = int(threadIdx.x);
  if (local_row >= num_rows) return;
  const size_t base = size_t(local_row) * size_t(width) + size_t(g) * 64u + size_t(lane) * 2u;
  const float x = format::Expand(src_bf16[base]);
  const float y = format::Expand(src_bf16[base + 1u]);
  PackQ2Group64(x, y, row_offset + local_row, g, width, lane, dst_codes, dst_scales);
}

__global__ void __launch_bounds__(32) PackQ2G64FromQ4Kernel(const uint8_t* __restrict__ q4_codes,
                                                            const uint16_t* __restrict__ q4_scales, int vocab,
                                                            int width, uint32_t* __restrict__ dst_codes,
                                                            uint16_t* __restrict__ dst_scales) {
  const int g = int(blockIdx.x);
  const int row = int(blockIdx.y);
  const int lane = int(threadIdx.x);
  if (row >= vocab) return;
  const float sc = format::Expand(q4_scales[size_t(row) * size_t(width >> 6) + size_t(g)]);
  const uint8_t byte = q4_codes[size_t(row) * size_t(width >> 1) + size_t(g) * 32u + size_t(lane)];
  const int a = int(int8_t(byte << 4)) >> 4;
  const int b = int(int8_t(byte)) >> 4;
  PackQ2Group64(float(a) * sc, float(b) * sc, row, g, width, lane, dst_codes, dst_scales);
}

constexpr int kCodeHint = wave18::load_once ? kCacheSlcDlc : kCacheDlc;
__device__ __forceinline__ F8 Q2ScoreTile16(__amdgpu_buffer_rsrc_t codes_rsrc, const uint32_t* __restrict__ scales_u32,
                                            const uint16_t* __restrict__ x_bf16, int width, int g_pairs, int r_load,
                                            size_t sc_vt_base, uint32_t c_vt_byte, int half) {
  F8 total_acc = {};
  Dwords4 next_c = __builtin_amdgcn_raw_buffer_load_b128(codes_rsrc, c_vt_byte, 0, kCodeHint);
  uint32_t next_s = scales_u32[sc_vt_base];
  for (int gp = 0; gp < g_pairs; ++gp) {
    const Dwords4 cur_c = next_c;
    const uint32_t cur_s = next_s;
    if (gp + 1 < g_pairs) {
      next_c = __builtin_amdgcn_raw_buffer_load_b128(codes_rsrc, c_vt_byte + uint32_t(gp + 1) * 512u, 0, kCodeHint);
      next_s = scales_u32[sc_vt_base + size_t(gp + 1) * 16u];
    }
#pragma unroll
    for (int gs = 0; gs < 2; ++gs) {
      const uint32_t w_a = gs == 0 ? cur_c[0] : cur_c[2];
      const uint32_t w_b = gs == 0 ? cur_c[1] : cur_c[3];
      const uint32_t p_a = __builtin_amdgcn_permlanex16(w_a, w_a, 0x76543210u, 0xFEDCBA98u, false, false);
      const uint32_t p_b = __builtin_amdgcn_permlanex16(w_b, w_b, 0x76543210u, 0xFEDCBA98u, false, false);
      const uint32_t kwords[4] = {half ? p_a : w_a, half ? p_b : w_b, half ? w_a : p_a, half ? w_b : p_b};
      const int k_base = (gp * 2 + gs) * 64;
      F8 g_acc = {};
      float xsum = 0.0f;
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const auto* xp =
            reinterpret_cast<const Dwords4*>(x_bf16 + size_t(r_load) * size_t(width) + size_t(k_base + kt * 16));
        const Dwords4 x0 = xp[0], x1 = xp[1];
        Dwords8 a;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          a[j] = x0[j];
          xsum = AddPairBf16(xsum, x0[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          a[4 + j] = x1[j];
          xsum = AddPairBf16(xsum, x1[j]);
        }
        g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32((B16)a, UnpackQ2ToB16(kwords[kt]), g_acc);
      }
      const float sc = format::Expand(uint16_t(gs == 0 ? cur_s : (cur_s >> 16)));
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int even = __builtin_amdgcn_readlane(__float_as_int(xsum), 2 * j);
        const int odd = __builtin_amdgcn_readlane(__float_as_int(xsum), 2 * j + 1);
        const float rsum = __int_as_float(half ? odd : even);
        total_acc[j] = fmaf(fmaf(-5.5f, rsum, g_acc[j]), sc, total_acc[j]);
      }
    }
  }
  return total_acc;
}

// Coalesced Wave32 2-bit Q2 Screen + Register Top-32 (0 LDS transpose, 0 __syncthreads in K-loop, 8 KiB LDS!).
// Narrow8=true handles <= 8 proposal rows (1 row/wave, 2x fewer Top-32 merges); Narrow8=false handles <= 16 rows.
template <bool Narrow8>
__global__ void __launch_bounds__(256) FusedQ2ScreenTopKChunkKernel(
    const uint32_t* __restrict__ codes, const uint16_t* __restrict__ scales, int vocab, int width,
    const uint16_t* __restrict__ x_bf16, int rows, int top_k, int total_chunks, float out_mul, float softcap,
    int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) {
  __shared__ float raw[16][128];  // 8 KiB LDS for wave-to-row top-32 handoff!
  const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int half = lane >> 4, i = lane & 15;
  const int ch = int(blockIdx.x);
  const int row0 = int(blockIdx.y) * 16;
  const int g_pairs = width >> 7;
  const int n_groups = (vocab + 127) >> 7;
  const int grp_beg = (ch * n_groups) / total_chunks;
  const int grp_end = ((ch + 1) * n_groups) / total_chunks;

  const size_t chunk_vt_beg = size_t(grp_beg) * 8u;
  const size_t chunk_vt_cnt = size_t(max(0, grp_end - grp_beg)) * 8u;
  const uint32_t* chunk_codes = codes + chunk_vt_beg * size_t(g_pairs) * 128u;
  const auto codes_rsrc =
      crucible::StreamRsrc(chunk_codes, uint32_t(chunk_vt_cnt * size_t(g_pairs) * 512u));
  const uint32_t* scales_u32 = reinterpret_cast<const uint32_t*>(scales);

  float top_v0 = -INFINITY, top_v1 = -INFINITY;
  int top_id0 = -1, top_id1 = -1;
  const int r_load = min(row0 + i, rows - 1);

  for (int grp = grp_beg; grp < grp_end; ++grp) {
    const int vt = grp * 8 + wave;
    const int local_vt = (grp - grp_beg) * 8 + wave;
    const size_t sc_vt_base = size_t(vt) * size_t(g_pairs) * 16u + size_t(i);
    const uint32_t c_vt_byte = uint32_t(local_vt * g_pairs) * 512u + uint32_t(lane) * 16u;
    const F8 total_acc = ((vt << 4) < vocab)
                             ? Q2ScoreTile16(codes_rsrc, scales_u32, x_bf16, width, g_pairs, r_load, sc_vt_base,
                                             c_vt_byte, half)
                             : F8{};

    const int col_local = wave * 16 + i;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = 2 * j + half;
      if (!Narrow8 || r < 8) {
        float v = total_acc[j] * out_mul;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        raw[r][col_local] = v;
      }
    }
    __syncthreads();

    auto merge_row = [&](int r_local, float& tv, int& tid_reg) {
      if (row0 + r_local >= rows) return;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int c_off = q * 32 + lane;
        const int cid = grp * 128 + c_off;
        InsertTop32WaveQ2(tv, tid_reg, raw[r_local][c_off], cid, cid < vocab, lane);
      }
    };
    if constexpr (Narrow8) {
      merge_row(wave, top_v0, top_id0);
    } else {
      merge_row(2 * wave, top_v0, top_id0);
      merge_row(2 * wave + 1, top_v1, top_id1);
    }
    __syncthreads();
  }

  if (lane < top_k) {
    auto write_row = [&](int r_local, float tv, int tid_reg) {
      const int r_abs = row0 + r_local;
      if (r_abs >= rows) return;
      const size_t o = (size_t(r_abs) * size_t(total_chunks) + size_t(ch)) * size_t(top_k) + size_t(lane);
      tmp_ids[o] = tid_reg;
      tmp_vals[o] = tid_reg >= 0 ? tv : -INFINITY;
    };
    if constexpr (Narrow8) {
      write_row(wave, top_v0, top_id0);
    } else {
      write_row(2 * wave, top_v0, top_id0);
      write_row(2 * wave + 1, top_v1, top_id1);
    }
  }
}

__device__ __forceinline__ uint32_t ExclusiveScan16x2(uint32_t lengths, unsigned lane) {
  uint32_t v = lengths;
  v += __builtin_amdgcn_mov_dpp(int(v), 0x111, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(int(v), 0x112, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(int(v), 0x114, 0xf, 0xf, true);
  v += __builtin_amdgcn_mov_dpp(int(v), 0x118, 0xf, 0xf, true);
  const uint32_t carry = __builtin_amdgcn_readlane(v, 15);
  return v - lengths + (lane >= 16 ? carry : 0u);
}

// 32-row exact native BF16 Huffman rescore: 1 wave per shortlisted candidate ID (48 WGs for 6 rows -> < 10 us!).
__global__ void __launch_bounds__(128) RescoreTopK32NativeKernel(NativeHeadRef head, const float* __restrict__ x_fp32,
                                                                 int k, float out_mul, float softcap,
                                                                 const int* __restrict__ cand_ids,
                                                                 float* __restrict__ unary) {
  __shared__ uint32_t lut[huffman::kTableSize];
  const auto* tbl4 = reinterpret_cast<const crucible::U32x4*>(head.table);
#pragma unroll
  for (unsigned i = 0; i < 2; ++i) {
    const unsigned at = unsigned(threadIdx.x) + i * 128u;
    const auto e = tbl4[at];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) lut[4u * at + j] = e[j];
  }
  __syncthreads();

  const int r = int(blockIdx.y);
  const int c = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
  const unsigned lane = unsigned(threadIdx.x) & 31u;
  if (c >= k) return;
  const int cid = cand_ids[r * k + c];
  if (cid < 0 || unsigned(cid) >= head.rows) {
    if (lane == 0) unary[r * k + c] = -INFINITY;
    return;
  }

  const auto data = crucible::StreamRsrc(head.words, head.word_count * 4u);
  const auto headers = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(head.index), head.rows * sizeof(huffman::Row));
  const unsigned hdr_off = unsigned(cid) * unsigned(sizeof(huffman::Row));
  const auto start = crucible::LoadB128<6>(headers, hdr_off, 0);
  const auto lengths = __builtin_amdgcn_raw_buffer_load_b32(headers, hdr_off + 16u + lane * 4u, 0, 6);
  const float* xr = x_fp32 + size_t(r) * huffman::kCols;

  float a[huffman::kStreams] = {};
  if (start[0] == start[1]) {
    for (unsigned t = 0; t < huffman::kSlices; ++t) {
      for (unsigned g = 0; g < huffman::kStreams; ++g) {
        const unsigned col = ((g * huffman::kSlices + t) * 32u + lane) * 8u;
        const auto w = crucible::LoadB128<6>(data, start[0] * 4u + col * 2u, 0);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
          a[g] = fmaf(__uint_as_float(w[j] << 16), xr[col + 2u * j], a[g]);
          a[g] = fmaf(__uint_as_float(w[j] & 0xFFFF0000u), xr[col + 2u * j + 1u], a[g]);
        }
      }
    }
  } else {
    const unsigned even = ExclusiveScan16x2(lengths & 0x00ff00ffu, lane);
    const unsigned odd = ExclusiveScan16x2((lengths >> 8) & 0x00ff00ffu, lane);
    huffman::Window streams[huffman::kStreams];
#pragma unroll
    for (unsigned g = 0; g < huffman::kStreams; ++g) {
      const unsigned bit = ((g & 1u ? odd : even) >> ((g >> 1) * 16u)) & 65535u;
      streams[g] = __builtin_bit_cast(huffman::Window, crucible::LoadB128<6>(data, (start[g] + (bit >> 5)) * 4u, 0));
      streams[g].Advance(bit & 31u);
    }
    const unsigned low_base = start[0] * 4u - huffman::kCols;
    for (unsigned t = 0; t < huffman::kSlices; ++t) {
      crucible::U32x4 low[2];
      low[0] = crucible::LoadB128<6>(data, low_base + ((2u * t + 0u) * 32u + lane) * 16u, 0);
      low[1] = crucible::LoadB128<6>(data, low_base + ((2u * t + 1u) * 32u + lane) * 16u, 0);
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
#pragma unroll
        for (unsigned g = 0; g < huffman::kStreams; ++g) {
          const unsigned col = ((g * huffman::kSlices + t) * 32u + lane) * 8u + j * 2u;
          const uint32_t bytes = low[g >> 1][(g & 1u) * 2u + (j >> 1)];
          const uint32_t pair = streams[g].Next(lut, head.escape_bits, bytes, j & 1u);
          a[g] = fmaf(__uint_as_float(pair << 16), xr[col], a[g]);
          a[g] = fmaf(__uint_as_float(pair & 0xFFFF0000u), xr[col + 1u], a[g]);
        }
      }
    }
  }
  float score = crucible::WaveSum((a[0] + a[1]) + (a[2] + a[3]));
  if (lane == 0) {
    score *= out_mul;
    if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
    unary[r * k + c] = score;
  }
}

// 32-row exact row-major BF16 rescore (used by unit tests and non-Huffman BF16 heads).
__global__ void __launch_bounds__(128) RescoreTopK32Bf16Kernel(const uint16_t* __restrict__ head_bf16, int vocab,
                                                               int width, const float* __restrict__ x_fp32, int k,
                                                               float out_mul, float softcap,
                                                               const int* __restrict__ cand_ids,
                                                               float* __restrict__ unary) {
  const int r = int(blockIdx.y);
  const int c = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
  const int lane = int(threadIdx.x) & 31;
  if (c >= k) return;
  const int cid = cand_ids[r * k + c];
  if (cid < 0 || cid >= vocab) {
    if (lane == 0) unary[r * k + c] = -INFINITY;
    return;
  }
  const uint16_t* wr = head_bf16 + size_t(cid) * size_t(width);
  const float* xr = x_fp32 + size_t(r) * size_t(width);
  float acc = 0.0f;
  for (int j = lane * 4; j < width; j += 128) {
    const float4 xv = *reinterpret_cast<const float4*>(xr + j);
    acc = fmaf(xv.x, format::Expand(wr[j + 0]),
               fmaf(xv.y, format::Expand(wr[j + 1]),
                    fmaf(xv.z, format::Expand(wr[j + 2]), fmaf(xv.w, format::Expand(wr[j + 3]), acc))));
  }
  float score = crucible::WaveSum(acc);
  if (lane == 0) {
    score *= out_mul;
    if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
    unary[r * k + c] = score;
  }
}

// Re-sorts each row's 32 rescored candidates into deterministic descending order (ties broken by smaller ID).
__global__ void __launch_bounds__(32) SortTopK32Kernel(int k, int* __restrict__ cand_ids, float* __restrict__ unary) {
  const int r = int(blockIdx.x);
  const int lane = int(threadIdx.x);
  const bool active = lane < k;
  const int cid = active ? cand_ids[r * k + lane] : -1;
  const float cv = active ? unary[r * k + lane] : -INFINITY;
  float tv = -INFINITY;
  int tid_reg = -1;
  InsertTop32WaveQ2(tv, tid_reg, cv, cid, active, lane);
  if (active) {
    cand_ids[r * k + lane] = tid_reg >= 0 ? tid_reg : 0;
    unary[r * k + lane] = tid_reg >= 0 ? tv : -INFINITY;
  }
}

inline void LaunchPackFromBf16(const uint16_t* src_bf16, int row_offset, int num_rows, int width, uint32_t* dst_codes,
                               uint16_t* dst_scales, hipStream_t s) {
  PackQ2G64FromBf16Kernel<<<dim3(width / 64, num_rows), 32, 0, s>>>(src_bf16, row_offset, num_rows, width, dst_codes,
                                                                    dst_scales);
}

inline void LaunchPackFromQ4(const uint8_t* q4_codes, const uint16_t* q4_scales, int vocab, int width,
                             uint32_t* dst_codes, uint16_t* dst_scales, hipStream_t s) {
  PackQ2G64FromQ4Kernel<<<dim3(width / 64, vocab), 32, 0, s>>>(q4_codes, q4_scales, vocab, width, dst_codes,
                                                               dst_scales);
}

inline void LaunchScreenAndRescore(const uint32_t* q2_codes, const uint16_t* q2_scales, int vocab, int width,
                                   const float* x_fp32, const uint16_t* x_bf16, int rows, int top_k, float out_mul,
                                   float softcap, const NativeHeadRef* native_head, const uint16_t* bf16_head,
                                   int* tmp_ids, float* tmp_vals, int* cand_ids, float* unary,
                                   void (*merge_fn)(const int*, const float*, int, int, int, int*, float*, hipStream_t),
                                   hipStream_t s) {
  const int n_groups = (vocab + 127) / 128;
  const int num_chunks = std::min(kQ2Chunks, std::max(1, n_groups));
  if (rows <= 8) {
    FusedQ2ScreenTopKChunkKernel<true><<<dim3(num_chunks, 1), 256, 0, s>>>(
        q2_codes, q2_scales, vocab, width, x_bf16, rows, top_k, num_chunks, out_mul, softcap, tmp_ids, tmp_vals);
  } else {
    FusedQ2ScreenTopKChunkKernel<false><<<dim3(num_chunks, (rows + 15) / 16), 256, 0, s>>>(
        q2_codes, q2_scales, vocab, width, x_bf16, rows, top_k, num_chunks, out_mul, softcap, tmp_ids, tmp_vals);
  }
  merge_fn(tmp_ids, tmp_vals, rows, num_chunks, top_k, cand_ids, unary, s);
  if (native_head && native_head->Valid() && x_fp32 && width == int(huffman::kCols)) {
    RescoreTopK32NativeKernel<<<dim3((top_k + 3) / 4, rows), 128, 0, s>>>(
        *native_head, x_fp32, top_k, out_mul, softcap, cand_ids, unary);
    SortTopK32Kernel<<<rows, 32, 0, s>>>(top_k, cand_ids, unary);
  } else if (bf16_head && x_fp32) {
    RescoreTopK32Bf16Kernel<<<dim3((top_k + 3) / 4, rows), 128, 0, s>>>(
        bf16_head, vocab, width, x_fp32, top_k, out_mul, softcap, cand_ids, unary);
    SortTopK32Kernel<<<rows, 32, 0, s>>>(top_k, cand_ids, unary);
  }
}

}  // namespace crucible::nemochonk::kernels::draft_q2
