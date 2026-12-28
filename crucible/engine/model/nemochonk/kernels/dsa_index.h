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
  static_assert(!paired || !DraftShift);
  const int lane = threadIdx.x & 7;
  int r = blockIdx.y;
  bool twin = false;
  if constexpr (paired) {
    const unsigned run = batch.runs[r];
    r = run & 127;
    twin = run >= 128;
  }
  const int visible = batch.visible(r + int(twin));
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
  auto next = read(threadIdx.x >> 3);
#pragma unroll 1
  for (int step = 0; step < 64; step += 16) {
    const int slot = step + (threadIdx.x >> 3), p = blockIdx.x * 64 + slot;
    const auto [raw, bits] = next;
    if (step < 48) next = read(slot + 16);
#pragma unroll
    for (int j = 0; j < width; ++j) {
      if (j && !twin) break;
      float score = -inf;
      if (p < batch.visible(r+j)) {
        // Keep even the smallest product through cancellation in a lane or across lanes.
        int64_t dot[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const I32x4 key = index_group(raw[i]);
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

}  // namespace crucible::nemochonk::kernels::dsa_detail
