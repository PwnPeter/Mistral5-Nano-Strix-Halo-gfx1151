// SPDX-License-Identifier: Apache-2.0
// Included by dsa.h after the index page and vector declarations.
#pragma once

namespace crucible::nemochonk::kernels::dsa_detail {
__device__ __forceinline__ I32x4 index_group(unsigned bytes) {
  const Half2 even = __builtin_bit_cast(Half2, half_pair(bytes));
  const Half2 odd = __builtin_bit_cast(Half2, half_pair(bytes >> 8));
  return {index_units(even[0]), index_units(odd[0]), index_units(even[1]), index_units(odd[1])};
}

// XOR within each eight-lane group. Move both halves through the register path.
template <int Mask>
__device__ __forceinline__ int64_t index_peer(int64_t x) {
  using Pair = int __attribute__((ext_vector_type(2)));
  const Pair v = __builtin_bit_cast(Pair, x);
  const Pair peer = {__builtin_amdgcn_mov_dpp(v[0], 0x160 | Mask, 15, 15, true),
                     __builtin_amdgcn_mov_dpp(v[1], 0x160 | Mask, 15, 15, true)};
  return __builtin_bit_cast(int64_t, peer);
}

// Four groups of eight lanes per wave. Each lane owns 16 columns for all four heads.
// Scan a page per block. Reuse the decoded Q over four independent groups of keys.
template <int CacheHint, class Batch=DsaBatch, bool DraftShift=false>
__global__ void __launch_bounds__(128) index_scores(const DsaIndexQuery* __restrict__ query,
                                                    const DsaIndexPage* __restrict__ pages,
                                                    float* __restrict__ scores, Batch batch) {
  // Adjacent target rows of one slot share the page and the raw K
  // vector. Each row keeps its own causal limit and four signed dots.
  constexpr bool paired = requires { batch.runs; };
  constexpr bool multi = paired && wave12::multi_index;
  static_assert(!paired || !DraftShift);
  const int lane = threadIdx.x & 7;
  int r = blockIdx.y;
  int run_count = 1;
  bool twin = false;
  if constexpr (multi) {
    const unsigned run = batch.runs[r];
    r = int(run & 31u);
    run_count = int((run >> 5) + 1u);
  } else if constexpr (paired) {
    const unsigned run = batch.runs[r];
    r = run & 127;
    twin = run >= 128;
    run_count = 1 + int(twin);
  }
  const int visible = batch.visible(r + run_count - 1);
  const int32_t* pt = nullptr;
  DsaIndexPage* const* idx_segs = nullptr;
  if constexpr (std::is_base_of_v<DsaBatch, Batch>) {
    pt = batch.page_ids;
    idx_segs = batch.idx_segs;
  } else {
    // A shorter sibling may not even have a page at this index.
    if (blockIdx.x*64 >= unsigned(visible)) return;
    pages = batch.rows[r].pages;
    pt = batch.rows[r].page_ids;
    idx_segs = batch.rows[r].idx_segs;
  }
  const bool shifted = DraftShift && (pt != nullptr);
  const int phys0 = pt ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x]) : int(blockIdx.x);
  const bool has_next = shifted && (blockIdx.x * 64 + 63 < unsigned(visible));
  const int phys1 = has_next ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x + 1]) : phys0;
  const DsaIndexPage* pg0 = pt ? resolve_seg_page_const(pages, idx_segs, phys0) : (pages + size_t(phys0));
  const DsaIndexPage* pg1 = pt ? resolve_seg_page_const(pages, idx_segs, phys1) : (pages + size_t(phys1));
  const auto resource = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg0), short(0), sizeof(DsaIndexPage), 0x31004000);
  const auto resource1 = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg1), short(0), sizeof(DsaIndexPage), 0x31004000);
  // Keep the following key in flight across four signed 64-bit dot
  // products. Only a shifted draft's last slot crosses a physical page.
  struct Key { DsaU32x4 bytes; unsigned bits; };
  const auto read = [&](int slot) -> Key {
    if (blockIdx.x * 64 + slot >= unsigned(visible)) return {};
    const int offset = slot + int(shifted);
    if constexpr (DraftShift) {
      if (offset == 64)
        return {__builtin_amdgcn_raw_buffer_load_b128(resource1, lane * 16, 0, CacheHint),
                __builtin_amdgcn_raw_buffer_load_b32(resource1, 8192, 0, CacheHint)};
    }
    return {__builtin_amdgcn_raw_buffer_load_b128(resource, offset * 128 + lane * 16, 0, CacheHint),
            __builtin_amdgcn_raw_buffer_load_b32(resource, 8192 + offset * 4, 0, CacheHint)};
  };
  if constexpr (multi) {
    // Gemini W11. Each eight-lane group reads the same 32 LDS banks,
    // with an identical address per bank across groups. Each key is
    // widened once for all queries in this page-local target run.
    constexpr int kCap = Batch::kMaxWidth;
    __shared__ I32x4 qh_lds[kCap][4][4][8];
    __shared__ float qw_lds[kCap][4];
#pragma unroll 1
    for (int idx = int(threadIdx.x); idx < run_count * 32; idx += 128) {
      const int j = idx >> 5, h = (idx >> 3) & 3, l = idx & 7;
      DsaU32x4 qraw;
      __builtin_memcpy(&qraw, query[r + j].q[h] + l * 16, 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) qh_lds[j][h][i][l] = index_group(qraw[i]);
    }
    if (!wave14::index_weights && int(threadIdx.x) < run_count * 4) {
      const int j = int(threadIdx.x) >> 2, h = int(threadIdx.x) & 3;
      qw_lds[j][h] = query[r + j].weight[h];
    }
    auto next = read(threadIdx.x >> 3);
    __syncthreads();
#pragma unroll 1
    for (int step = 0; step < 64; step += 16) {
      const int slot = step + (threadIdx.x >> 3), p = blockIdx.x * 64 + slot;
      const auto [raw, bits] = next;
      if (step < 48) next = read(slot + 16);
      I32x4 kv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) kv[i] = index_group(raw[i]);
      const float kscale = __builtin_bit_cast(float, bits);
#pragma unroll 1
      for (int j = 0; j < run_count; ++j) {
        float score = -inf;
        // IndexRuns::Group admits only consecutive positions with one
        // physical mapping. Reuse the last valid position already loaded
        // for the page guard. A clipped DsaBatch still uses visible().
        constexpr bool run = wave13::run_visibility && !std::is_base_of_v<DsaBatch, Batch>;
        if (p < (run ? visible - run_count + 1 + j : batch.visible(r + j))) {
          int64_t dot[4] = {};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              const I32x4 qv = qh_lds[j][h][i][lane];
#pragma unroll
              for (int d = 0; d < 4; ++d) {
                asm("v_mad_i64_i32 %0, null, %1, %2, %0" : "+v"(dot[h]) : "v"(kv[i][d]), "v"(qv[d]));
              }
            }
          }
          score = 0;
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            dot[h] += index_peer<4>(dot[h]);
            dot[h] += index_peer<2>(dot[h]);
            dot[h] += index_peer<1>(dot[h]);
            // The four coefficients have a uniform address across the wave.
            // Keep the widened query in LDS exactly at the 8/16 KiB boundary.
            const float weight=wave14::index_weights ? query[r+j].weight[h] : qw_lds[j][h];
            score += fmaxf(0.0f, index_dot(dot[h])) * weight;
          }
          score *= kscale;
        }
        if (!lane && p < batch.context) scores[size_t(r + j) * batch.context + p] = score;
      }
    }
    return;
  }
  constexpr int width = paired ? 2 : 1;
  I32x4 qh[width][4][4];
#pragma unroll
  for (int j = 0; j < width; ++j) {
    if (j && !twin) break;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      DsaU32x4 raw;
      __builtin_memcpy(&raw, query[r+j].q[h] + lane * 16, 16);
#pragma unroll
      for (int i = 0; i < 4; ++i) qh[j][h][i] = index_group(raw[i]);
    }
  }
  auto next = read(threadIdx.x >> 3);
#pragma unroll 1
  for (int step = 0; step < 64; step += 16) {
    const int slot = step + (threadIdx.x >> 3), p = blockIdx.x * 64 + slot;
    const auto [raw, bits] = next;
    if (step < 48) next = read(slot + 16);
    // Each query has a different causal limit. Widen the shared key
    // outside both masks so a twin never redoes the 16 conversions.
    constexpr bool share = paired && wave11::shared_key;
    I32x4 decoded[4];
    if constexpr (share) {
#pragma unroll
      for (int i = 0; i < 4; ++i) decoded[i] = index_group(raw[i]);
    }
#pragma unroll
    for (int j = 0; j < width; ++j) {
      if (j && !twin) break;
      float score = -inf;
      if (p < batch.visible(r+j)) {
        // Keep even the smallest product through cancellation in a lane or across lanes.
        int64_t dot[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const I32x4 key = share ? decoded[i] : index_group(raw[i]);
#pragma unroll
          for (int h = 0; h < 4; ++h) {
#pragma unroll
            for (int d = 0; d < 4; ++d) {
              // Force a signed multiply-add. Clang otherwise emits unsigned MADs and sign corrections.
              asm("v_mad_i64_i32 %0, null, %1, %2, %0" : "+v"(dot[h]) : "v"(key[d]), "v"(qh[j][h][i][d]));
            }
          }
        }
        score = 0;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          dot[h] += index_peer<4>(dot[h]);
          dot[h] += index_peer<2>(dot[h]);
          dot[h] += index_peer<1>(dot[h]);
          score += fmaxf(0.0f, index_dot(dot[h])) * query[r+j].weight[h];
        }
        score *= __builtin_bit_cast(float, bits);
      }
      if (!lane && p < batch.context) scores[size_t(r+j) * batch.context + p] = score;
    }
  }
}

__device__ __forceinline__ DsaU32x4 index_group_f16_lo(DsaU32x4 raw) {
  return {half_pair_normal(raw[0]), half_pair_normal(raw[0] >> 8),
          half_pair_normal(raw[1]), half_pair_normal(raw[1] >> 8)};
}

__device__ __forceinline__ DsaU32x4 index_group_f16_hi(DsaU32x4 raw) {
  return {half_pair_normal(raw[2]), half_pair_normal(raw[2] >> 8),
          half_pair_normal(raw[3]), half_pair_normal(raw[3] >> 8)};
}

__device__ __forceinline__ float index_fdot2_u32(uint32_t a, uint32_t b, float acc) {
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(Half2, a), __builtin_bit_cast(Half2, b), acc, false);
}

template <int Mask>
__device__ __forceinline__ float index_peer_f(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x160 | Mask, 15, 15, true));
}

// Non-exact FP16 v_dot2_f32_f16 index scorer for 100K decode across all decode widths
// (m=1 AR, m=2..8 MTP IndexPairs, m=1..4 C4 IndexRuns, m=1..16 DFlash-2, n=1..2 DraftPairs).
// Every finite E4M3FN byte (2^-9 .. 448) is exact in normal binary16; identical 8-lane fdot2
// and DPP reduction order preserves bit-exact parity across AR, MTP, DFlash-2 and C4.
// Halves LDS (8,192 B for 8-row IndexPairs, 4,096 B for 4-row IndexRuns -> 100% CU occupancy)
// and replaces quarter-rate v_mad_i64_i32 with dual-issue v_dot2_f32_f16.
template <int CacheHint, class Batch = DsaBatch, bool DraftShift = false>
__global__ void __launch_bounds__(128) index_scores_f16(const DsaIndexQuery* __restrict__ query,
                                                        const DsaIndexPage* __restrict__ pages,
                                                        float* __restrict__ scores, Batch batch) {
  constexpr bool paired = requires { batch.runs; };
  constexpr bool multi = paired && wave12::multi_index;
  constexpr bool has_fork = requires { batch.fork; };
  const int lane = threadIdx.x & 7;
  int r = blockIdx.y;
  int run_count = 1;
  bool twin = false;
  if constexpr (multi) {
    const unsigned run = batch.runs[r];
    r = int(run & 31u);
    run_count = int((run >> 5) + 1u);
  } else if constexpr (paired) {
    const unsigned run = batch.runs[r];
    r = run & 127;
    twin = run >= 128;
    run_count = 1 + int(twin);
  }
  const int visible = batch.visible(r + run_count - 1);
  const int32_t* pt = nullptr;
  DsaIndexPage* const* idx_segs = nullptr;
  if constexpr (std::is_base_of_v<DsaBatch, Batch>) {
    pt = batch.page_ids;
    idx_segs = batch.idx_segs;
  } else {
    if (blockIdx.x * 64 >= unsigned(visible)) return;
    pages = batch.rows[r].pages;
    pt = batch.rows[r].page_ids;
    idx_segs = batch.rows[r].idx_segs;
  }
  const bool shifted = DraftShift && (pt != nullptr);
  const int phys0 = pt ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x]) : int(blockIdx.x);
  const bool has_next = shifted && (blockIdx.x * 64 + 63 < unsigned(visible));
  const int phys1 = has_next ? __builtin_amdgcn_readfirstlane(pt[blockIdx.x + 1]) : phys0;
  const DsaIndexPage* pg0 = pt ? resolve_seg_page_const(pages, idx_segs, phys0) : (pages + size_t(phys0));
  const DsaIndexPage* pg1 = pt ? resolve_seg_page_const(pages, idx_segs, phys1) : (pages + size_t(phys1));
  const auto resource = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg0), short(0), sizeof(DsaIndexPage), 0x31004000);
  const auto resource1 = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<DsaIndexPage*>(pg1), short(0), sizeof(DsaIndexPage), 0x31004000);
  struct Key { DsaU32x4 bytes; unsigned bits; };
  const auto read = [&](int slot) -> Key {
    if (blockIdx.x * 64 + slot >= unsigned(visible)) return {};
    const int offset = slot + int(shifted);
    if constexpr (DraftShift) {
      if (offset == 64)
        return {__builtin_amdgcn_raw_buffer_load_b128(resource1, lane * 16, 0, CacheHint),
                __builtin_amdgcn_raw_buffer_load_b32(resource1, 8192, 0, CacheHint)};
    }
    return {__builtin_amdgcn_raw_buffer_load_b128(resource, offset * 128 + lane * 16, 0, CacheHint),
            __builtin_amdgcn_raw_buffer_load_b32(resource, 8192 + offset * 4, 0, CacheHint)};
  };
  if constexpr (multi) {
    constexpr int kCap = Batch::kMaxWidth;
    __shared__ DsaU32x4 qh_lds[kCap][4][2][8];
    __shared__ F32x4 qw_lds[kCap];
#pragma unroll 1
    for (int idx = int(threadIdx.x); idx < run_count * 32; idx += 128) {
      const int j = idx >> 5, h = (idx >> 3) & 3, l = idx & 7;
      DsaU32x4 qraw;
      __builtin_memcpy(&qraw, query[r + j].q[h] + l * 16, 16);
      qh_lds[j][h][0][l] = index_group_f16_lo(qraw);
      qh_lds[j][h][1][l] = index_group_f16_hi(qraw);
    }
    if (int(threadIdx.x) < run_count) {
      F32x4 wtmp;
      __builtin_memcpy(&wtmp, query[r + int(threadIdx.x)].weight, 16);
      qw_lds[int(threadIdx.x)] = wtmp;
    }
    auto next = read(threadIdx.x >> 3);
    __syncthreads();
#pragma unroll 1
    for (int step = 0; step < 64; step += 16) {
      const int slot = step + (threadIdx.x >> 3), p = blockIdx.x * 64 + slot;
      const auto [raw, bits] = next;
      if (step < 48) next = read(slot + 16);
      const DsaU32x4 kv0 = index_group_f16_lo(raw);
      const DsaU32x4 kv1 = index_group_f16_hi(raw);
      const float kscale = __builtin_bit_cast(float, bits);
#pragma unroll 1
      for (int j = 0; j < run_count; ++j) {
        const F32x4 qw = qw_lds[j];
        float score = -inf;
        constexpr bool run = wave13::run_visibility && !std::is_base_of_v<DsaBatch, Batch>;
        const int vis = run ? visible - run_count + 1 + j : batch.visible(r + j);
        bool keep = p < vis;
        if constexpr (has_fork) {
          if (keep && batch.fork.branched && p >= batch.first && p < batch.first + j &&
              !batch.fork.IsAncestor(p - batch.first, j))
            keep = false;
        }
        if (keep) {
          float dot[4] = {};
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const DsaU32x4 q0 = qh_lds[j][h][0][lane];
            const DsaU32x4 q1 = qh_lds[j][h][1][lane];
#pragma unroll
            for (int i = 0; i < 4; ++i) dot[h] = index_fdot2_u32(kv0[i], q0[i], dot[h]);
#pragma unroll
            for (int i = 0; i < 4; ++i) dot[h] = index_fdot2_u32(kv1[i], q1[i], dot[h]);
          }
          score = 0.0f;
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            dot[h] += index_peer_f<4>(dot[h]);
            dot[h] += index_peer_f<2>(dot[h]);
            dot[h] += index_peer_f<1>(dot[h]);
            score += fmaxf(0.0f, dot[h]) * qw[h];
          }
          score *= kscale;
        }
        if (!lane && p < batch.context) scores[size_t(r + j) * batch.context + p] = score;
      }
    }
    return;
  }
  constexpr int width = paired ? 2 : 1;
  DsaU32x4 qh[width][4][2];
  F32x4 qw[width];
#pragma unroll
  for (int j = 0; j < width; ++j) {
    if (j && !twin) break;
    __builtin_memcpy(&qw[j], query[r + j].weight, 16);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      DsaU32x4 raw;
      __builtin_memcpy(&raw, query[r + j].q[h] + lane * 16, 16);
      qh[j][h][0] = index_group_f16_lo(raw);
      qh[j][h][1] = index_group_f16_hi(raw);
    }
  }
  auto next = read(threadIdx.x >> 3);
#pragma unroll 1
  for (int step = 0; step < 64; step += 16) {
    const int slot = step + (threadIdx.x >> 3), p = blockIdx.x * 64 + slot;
    const auto [raw, bits] = next;
    if (step < 48) next = read(slot + 16);
    const DsaU32x4 kv0 = index_group_f16_lo(raw);
    const DsaU32x4 kv1 = index_group_f16_hi(raw);
    const float kscale = __builtin_bit_cast(float, bits);
#pragma unroll
    for (int j = 0; j < width; ++j) {
      if (j && !twin) break;
      float score = -inf;
      if (p < batch.visible(r + j)) {
        float dot[4] = {};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
#pragma unroll
          for (int i = 0; i < 4; ++i) dot[h] = index_fdot2_u32(kv0[i], qh[j][h][0][i], dot[h]);
#pragma unroll
          for (int i = 0; i < 4; ++i) dot[h] = index_fdot2_u32(kv1[i], qh[j][h][1][i], dot[h]);
        }
        score = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          dot[h] += index_peer_f<4>(dot[h]);
          dot[h] += index_peer_f<2>(dot[h]);
          dot[h] += index_peer_f<1>(dot[h]);
          score += fmaxf(0.0f, dot[h]) * qw[j][h];
        }
        score *= kscale;
      }
      if (!lane && p < batch.context) scores[size_t(r + j) * batch.context + p] = score;
    }
  }
}

}  // namespace crucible::nemochonk::kernels::dsa_detail

namespace crucible::nemochonk::kernels {

template <int CacheHint = 6, bool DraftShift = false>
inline hipError_t launch_dsa_index_scores_f16(const DsaIndexQuery* query, const DsaIndexPage* pages,
                                              float* scores, DsaBatch batch, hipStream_t stream) {
  static_assert(CacheHint == 6 || CacheHint == 0);
  if (!batch.valid()) return hipErrorInvalidValue;
  if (!batch.queries || !batch.context) return hipSuccess;
  if (!query || (!pages && !batch.idx_segs) || !scores) return hipErrorInvalidValue;
  const dim3 grid((batch.context + 63) / 64, batch.queries);
  dsa_detail::index_scores_f16<CacheHint, DsaBatch, DraftShift><<<grid, 128, 0, stream>>>(query, pages, scores, batch);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels
