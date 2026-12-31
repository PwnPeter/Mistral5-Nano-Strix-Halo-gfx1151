// SPDX-License-Identifier: Apache-2.0
// Long-context exact top-k selection for NemoChonk DSA (gfx1151 Wave32):
// 1. Streaming windowed panel scoring + exact top-k merge for long prefill (zero full-context score buffer).
// 2. Multi-workgroup exact radix top-k selection for small-batch / single-user long-context decode.
#pragma once
#include "wave7.h"

namespace crucible::nemochonk::kernels {

namespace dsa_detail {

// 8,192 keys keeps 512-query window scores (16 MiB) + packed Karatsuba keys (6 MiB) inside the 32 MiB MALL.
// With compact FP16 panels (4 MiB per 16,384 keys), 16,384-key windows halve window merges across long contexts.
inline constexpr int kStreamWindow = 8192;
inline constexpr int kStreamWindowF16 = 16384;
inline constexpr int kStreamMaxQueries = 512;
inline constexpr int kStreamMaxQueriesFast = wave16::prefill_epilogue_100k ? 768 : kStreamMaxQueries;
static_assert(kRetainedKeys % kStreamWindow == 0 && (kStreamWindow & 63) == 0);
static_assert(kRetainedKeysF16 % kStreamWindowF16 == 0 && (kStreamWindowF16 & 63) == 0);

// Scratch needed for streaming windowed prefill top-k selection (two ping-pong kept buffers + window scores).
struct StreamSelectMeta {
  uint32_t cutoff;
  int count;
  int buf;
  int pad;
};
static_assert(sizeof(StreamSelectMeta) == 16);

inline constexpr size_t dsa_stream_select_bytes(int queries, int k = kDsaTopK, int window = kStreamWindow) {
  if (queries <= 0 || k <= 0 || window <= 0) return 0;
  const size_t scores_bytes = size_t(queries) * size_t(window) * sizeof(float);
  const size_t kept_keys_bytes = 2 * size_t(queries) * size_t(k) * sizeof(uint32_t);
  const size_t kept_ids_bytes = 2 * size_t(queries) * size_t(k) * sizeof(int);
  const size_t meta_bytes = size_t(queries) * sizeof(StreamSelectMeta);
  return scores_bytes + kept_keys_bytes + kept_ids_bytes + meta_bytes;
}

inline constexpr int kMwgMaxSplits = 40;
// A fully subscribed native pass still has four groups per query from
// the same 64-group budget. Retain the single-block fallback above it.
inline constexpr int kMwgMaxQueries = 16;
inline constexpr int kMwgMinContext = 16384;

struct alignas(16) MwgQueryState {
  unsigned hist1[2048];
  unsigned hist2[2048];
  unsigned hist3[1024];
  unsigned block_gt[64];
  unsigned block_eq[64];
  unsigned block_saved[64];
  unsigned done1, done2, done3, done4;
  unsigned pivot;
  unsigned need;
  unsigned early_done;
  unsigned pad;
};
static_assert(sizeof(MwgQueryState) % 16 == 0);

struct alignas(16) MwgFastState {
  unsigned hist0[4096];
  unsigned block_gt[64];
  unsigned block_eq[64];
  unsigned block_saved[64];
  unsigned done1, done2;
  unsigned coarse_bucket;
  unsigned gt_total;
  unsigned eq_total;
  unsigned need_in_bucket;
  unsigned early_done;
  unsigned overflow;
};
static_assert(sizeof(MwgFastState) % 16 == 0);

inline constexpr int dsa_mwg_splits(int queries, int context) {
  if (queries <= 0 || queries > kMwgMaxQueries || context < kMwgMinContext) return 1;
  int s = (wave16::fast_select_100k ? 80 : 64) / queries;
  if (s > kMwgMaxSplits) s = kMwgMaxSplits;
  const int by_ctx = (context + 4095) / 4096;
  if (s > by_ctx) s = by_ctx;
  return s < 4 ? 1 : s;
}

inline constexpr size_t dsa_mwg_select_bytes(int queries, int context, int k = kDsaTopK) {
  const int s = dsa_mwg_splits(queries, context);
  if (s <= 1 || k <= 0) return 0;
  if constexpr (wave16::fast_select_100k) {
    const size_t cap = size_t(2) * size_t(k);
    return size_t(queries) * sizeof(MwgFastState) +
           size_t(queries) * size_t(s) * cap * 2u * sizeof(uint32_t);
  }
  return size_t(queries) * sizeof(MwgQueryState) + size_t(queries) * size_t(s) * size_t(k) * sizeof(uint32_t);
}

#if defined(__HIPCC__) || defined(__HIP__)

__device__ __forceinline__ unsigned wave_min_u32(unsigned x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x = min(x, __shfl_xor(x, d, 32));
  return x;
}

__device__ __forceinline__ unsigned block_min_u32(unsigned x, unsigned* tails) {
  const unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  x = wave_min_u32(x);
  if (lane == 0) tails[wave] = x;
  __syncthreads();
  unsigned out = tails[0];
#pragma unroll
  for (unsigned w = 1; w < 8; ++w) out = min(out, tails[w]);
  __syncthreads();
  return out;
}

// Bits of the scores p .. p + 3 of a row with n visible scores. A row can end at the end of its buffer, so
// the load never reads a score at or after n. Those lanes are 0.
__host__ __device__ inline DsaU32x4 LoadScores(const float* scores, int p, int n) {
  DsaU32x4 raw{};
  if (p + 4 <= n) {
    __builtin_memcpy(&raw, scores + p, 16);
  } else {
#pragma unroll
    for (int z = 0; z < 3; ++z)
      if (p + z < n) {
        unsigned bits;
        __builtin_memcpy(&bits, scores + p + z, 4);
        raw[z] = bits;
      }
  }
  return raw;
}

// Final-pass non-temporal score reader for long-context (>= 32K) second-sweep selection:
// avoids leaving dead 100K score lines sticky in Strix Halo's 32 MiB MALL/LLC.
__host__ __device__ inline DsaU32x4 LoadScoresFinal(const float* scores, int p, int n, bool nt) {
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(NEMOCHONK_WAVE18) || (NEMOCHONK_WAVE18 & 32))
  if (nt && p + 4 <= n && ((reinterpret_cast<uintptr_t>(scores + p) & 15u) == 0u)) {
    typedef uint32_t NtU32x4 __attribute__((ext_vector_type(4), may_alias));
    const NtU32x4 v = __builtin_nontemporal_load(reinterpret_cast<const NtU32x4*>(scores + p));
    return DsaU32x4{v[0], v[1], v[2], v[3]};
  }
#else
  (void)nt;
#endif
  return LoadScores(scores, p, n);
}

// A block scores 16 queries against 256 keys. The eight waves share the
// packed query fragments in LDS, and each fragment feeds two key tiles.
// Split each 32-byte fragment into two contiguous 16-byte LDS planes.
static __global__ void __launch_bounds__(256)
    CachedIndexScores(const DsaIndexQuery* __restrict__ query, const IndexPanelF16* __restrict__ keys,
                      const IndexPanelF16* __restrict__ queries, float* __restrict__ scores,
                      DsaBatch batch, int start, int end, int stride) {
  constexpr int tiles = kQueryTilesF16;
  static_assert(tiles == 4);
  __shared__ DsaU32x4 q[tiles][8][2][16];
  __shared__ float weight[16][4];
  const int t = threadIdx.x, first = blockIdx.x * tiles;
  const int lane = t & 15, key = int(blockIdx.y) * 16 + (t >> 5) * 2;
  const int last = (end - start - 1) / 16;
  if constexpr (wave14::causal_tiles) {
    // The uniform test precedes the barrier. A rejected tile defines
    // every score in its rectangle, including the last partial stripe.
    const int row0=first*4, col0=int(blockIdx.y)*256;
    if (start+col0>=batch.visible(min(row0+15,batch.queries-1))) {
      if (start+col0+t<end)
        for (int r=row0;r<min(row0+16,batch.queries);++r)
          scores[size_t(r)*stride+col0+t]=-inf;
      return;
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int panel = i * 2 + t / 128, j = (t / 16) & 7;
    const auto v = queries[min(first + panel, (batch.queries - 1) / 4)].data[j][lane];
    DsaU32x4 halves[2];
    __builtin_memcpy(halves, &v, sizeof(v));
    q[panel][j][0][lane] = halves[0];
    q[panel][j][1][lane] = halves[1];
  }
  if (t < 16 && first * 4 + t < batch.queries)
    __builtin_memcpy(weight[t], query[first * 4 + t].weight, 16);
  panel_barrier();
  if (key > last) return;
  F8 dot[2][tiles] = {};
  // Keep the high/low key pair in flight across the eight independent
  // WMMA instructions. The final panel never fetches beyond the window.
  F16x16 lo{},hi{};
  const auto read = [&](int j) {
    lo = keys[key].data[j][lane];
    hi = keys[min(key + 1, last)].data[j][lane];
  };
  if constexpr (wave7::attention) read(0);
#pragma unroll 1
  for (int j = 0; j < 8; ++j) {
    if constexpr (!wave7::attention) read(j);
    const auto a = lo, b = hi;
    if constexpr (wave7::attention) {
      if (j < 7) read(j + 1);
    }
#pragma unroll
    for (int i = 0; i < tiles; ++i) {
      const DsaU32x4 halves[] = {q[i][j][0][lane], q[i][j][1][lane]};
      const auto x = __builtin_bit_cast(F16x16, halves);
      dot[0][i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, a, dot[0][i]);
      dot[1][i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, b, dot[1][i]);
      // Keep successive fragment pairs out of each other's live ranges.
      if constexpr (wave14::causal_tiles) __builtin_amdgcn_sched_barrier(0);
    }
  }
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int col = (key + side) * 16 + lane;
    if (start + col >= end) continue;
    const float scale = keys[key + side].scale[lane];
#pragma unroll
    for (int i = 0; i < tiles; ++i)
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const int row = i * 4 + pair * 2 + ((t >> 4) & 1), r = first * 4 + row;
        if (r >= batch.queries) continue;
        float score = 0;
#pragma unroll
        for (int h = 0; h < 4; ++h) score += fmaxf(0.f, dot[side][i][pair * 4 + h]) * weight[row][h];
        scores[size_t(r) * stride + col] = start + col < batch.visible(r) ? score * scale : -inf;
      }
  }
}

// Replicate hot high-byte bins across four banks. A 257-word pitch
// rotates equal-bin atomics while keeping clear and reduction contiguous.
inline constexpr int kBinCopies=wave14::striped_bins ? 4 : 1;
inline constexpr int kRegisterBins=(kBinCopies-1)*257+256;

// The row selector and the streaming merge use identical cutoff semantics.
// The current window and the inherited winners stay live through every radix pass.
template<int Blocks, class Column>
__device__ __forceinline__ RadixCut RegisterCut(const Column (&keys)[4], unsigned need,
                                                unsigned* bins, unsigned* tails, RadixCut& cut) {
  const int tid = threadIdx.x;
  // Find the cutoff by up to four high-to-low radix passes.
  unsigned pivot = 0, mask = 0;
#pragma unroll 1
  for (int shift = 24; shift >= 0 && need; shift -= 8) {
#pragma unroll
    for (int i=0;i<kBinCopies;++i) bins[i*257+tid]=0;
    __syncthreads();
    // One range test for a valid key with the prefix 'pivot'. Key 0 is an excluded position.
    const unsigned first = pivot ? pivot : 1u, range = (pivot | ~mask) - first;
#pragma unroll
    for (int b = 0; b < Blocks; ++b)
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const unsigned key = keys[z][b];
        if (key - first <= range)
          atomicAdd(&bins[(tid % kBinCopies)*257 + 255 - ((key >> shift) & 255)], 1u);
      }
    __syncthreads();
    unsigned count=0;
#pragma unroll
    for (int i=0;i<kBinCopies;++i) count+=bins[i*257+tid];
    unsigned total;
    const unsigned prior = exclusive(count, tails, total);
    if (__builtin_amdgcn_readfirstlane(total) < need) {
      // Fewer than k finite scores. Keep every finite score.
      pivot = need = 0;
      break;
    }
    if (prior < need && prior + count >= need)
      cut = radix_cut(pivot | (unsigned(255 - tid) << shift), count, need - prior);
    __syncthreads();
    pivot = __builtin_amdgcn_readfirstlane(cut.pivot);
    need = __builtin_amdgcn_readfirstlane(cut.need);
    mask |= 255u << shift;
  }

  return {pivot, need};
}

// Rank the complete window in (block, wave, lane, element) order.
// Each low half counts strict winners, each high half counts ties. Even
// an all-equal window fits in either half (18,432 < 65,536). Only wave
// totals cross LDS. One workgroup scan replaces up to eighteen scans.
template<int Blocks,class Column>
__device__ __forceinline__ unsigned WindowOffsets(const Column (&keys)[4],unsigned pivot,unsigned tie,
                                                  unsigned* tails,Column& offsets) {
  static_assert(Blocks*8<=256 && Blocks*1024<65536);
  __shared__ unsigned bases[Blocks*8];
  const int t=threadIdx.x, wave=t/32, lane=t%32;
#pragma unroll
  for (int b=0;b<Blocks;++b) {
    unsigned flags=0;
#pragma unroll
    for (int z=0;z<4;++z) {
      const auto k=keys[z][b];
      flags+=unsigned(k>pivot) | (unsigned(k==tie)<<16);
    }
    unsigned sum=flags;
#pragma unroll
    for (int d=1;d<32;d*=2) {
      const unsigned v=__shfl_up(sum,d,32);
      if (lane>=d) sum+=v;
    }
    if (lane==31) bases[8*b+wave]=sum;
    offsets[b]=sum-flags;
  }
  __syncthreads();
  unsigned total;
  const unsigned base=exclusive(t<Blocks*8 ? bases[t] : 0u,tails,total);
  if (t<Blocks*8) bases[t]=base;
  __syncthreads();
#pragma unroll
  for (int b=0;b<Blocks;++b) offsets[b]+=bases[8*b+wave];
  return total;
}

// The native FP16 path has exactly 16,384 scores per window and a 2,048-key carry.
// Each lane reads 64 new scores and eight prior keys once. Prepend the old winners
// so equal keys always keep the lower global ID. Count parity backwards from the
// last window to land directly in ID buffer zero without an in-place scatter.
static __global__ void __launch_bounds__(256)
    RegisterMerge(const float* __restrict__ scores, int stride, int start, int end, DsaBatch batch,
                  uint32_t* __restrict__ kept, int* __restrict__ ids, StreamSelectMeta* meta) {
  constexpr int old = kDsaTopK / 1024, blocks = old + kStreamWindowF16 / 1024;
  static_assert(old == 2 && blocks == 18);
  const int r = blockIdx.x, t = threadIdx.x;
  const int n = max(0, min(batch.visible(r), end) - start);
  const auto previous = start ? meta[r] : StreamSelectMeta{};
  const bool last = end == batch.visible(batch.queries - 1);
  const int src_buf = wave16::prefill_epilogue_100k ? (start ? previous.buf : 0) : 0;
  const int dst = wave16::prefill_epilogue_100k
                      ? (start ? (src_buf ^ 1) : (((batch.visible(batch.queries - 1) - 1) / kStreamWindowF16) & 1))
                      : (((batch.visible(batch.queries - 1) - 1 - start) / kStreamWindowF16) & 1);
  const size_t out = size_t(dst * batch.queries + r) * kDsaTopK;
  const size_t in = size_t((wave16::prefill_epilogue_100k ? src_buf : (dst ^ 1)) * batch.queries + r) * kDsaTopK;
  const unsigned floor = previous.cutoff;
  using Column = unsigned __attribute__((ext_vector_type(blocks)));
  Column keys[4];
  __shared__ unsigned bins[kRegisterBins], tails[8];
  __shared__ RadixCut cut;
  unsigned has_new = 0u;
#pragma unroll
  for (int b = old; b < blocks; ++b) {
    const int at = (b - old) * 1024 + t * 4;
    const auto raw = LoadScores(scores + size_t(r) * stride, at, n);
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const auto key = score_key(__uint_as_float(raw[z]));
      const bool alive = at + z < n && key > floor;
      keys[z][b] = alive ? key : 0;
      if constexpr (wave16::prefill_epilogue_100k) has_new |= unsigned(alive);
    }
  }
  if constexpr (wave16::prefill_epilogue_100k) {
    if (start) {
      const unsigned wave_any = unsigned(__any(has_new != 0u));
      if ((t & 31) == 0) tails[t >> 5] = wave_any;
      __syncthreads();
      unsigned any_new = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) any_new |= tails[w];
      __syncthreads();
      if (!any_new) {
        if (last) {
          const size_t buf0 = size_t(r) * kDsaTopK;
          if (src_buf != 0) {
            for (int i = t; i < previous.count; i += 256) ids[buf0 + i] = ids[in + i];
          }
          for (int i = previous.count + t; i < kDsaTopK; i += 256) ids[buf0 + i] = -1;
        }
        return;
      }
    }
  }
#pragma unroll
  for (int b = 0; b < old; ++b) {
    const int at = b * 1024 + t * 4;
    DsaU32x4 v{};
    if (start) __builtin_memcpy(&v, kept + in + at, 16);
#pragma unroll
    for (int z = 0; z < 4; ++z) keys[z][b] = at + z < previous.count ? v[z] : 0;
  }
  const auto [pivot, need] = RegisterCut<blocks>(keys, kDsaTopK, bins, tails, cut);
  const unsigned tie = pivot ? pivot : ~0u;
  unsigned prior = 0;
  Column offsets{};
  if constexpr (wave7::attention) prior = WindowOffsets<blocks>(keys,pivot,tie,tails,offsets);
#pragma unroll 1
  for (int b = start ? 0 : old; b < blocks; ++b) {
    if ((b - old) * 1024 >= n) break;
    unsigned at;
    if constexpr (wave7::attention) at = offsets[b];
    else {
      unsigned flags = 0, total;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const auto k = keys[z][b];
        flags += unsigned(k > pivot) | (unsigned(k == tie) << 16);
      }
      at = prior + exclusive(flags, tails, total);
      prior += total;
    }
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const unsigned key = keys[z][b], eq = at >> 16;
      const int i = 1024 * b + 4 * t + z;
      if (key > pivot || (key == tie && eq < need)) {
        const size_t dest = out + (at & 65535) + min(eq, need);
        ids[dest] = b < old ? ids[in + i] : start + i - kDsaTopK;
        if (!last) kept[dest] = key;
      }
      at += unsigned(key > pivot) | (unsigned(key == tie) << 16);
    }
  }
  const unsigned count = (prior & 65535) + min(prior >> 16, need);
  if (last) {
    if constexpr (wave16::prefill_epilogue_100k) {
      if (dst != 0) {
        __syncthreads();
        const size_t buf0 = size_t(r) * kDsaTopK;
        for (int i = t; i < int(count); i += 256) ids[buf0 + i] = ids[out + i];
        for (int i = int(count) + t; i < kDsaTopK; i += 256) ids[buf0 + i] = -1;
        return;
      }
    }
    for (int i = int(count) + t; i < kDsaTopK; i += 256) ids[out + i] = -1;
    return;
  }
  // The next window reads complete quads, even if too few finite keys survived.
  for (int i = int(count) + t; i < kDsaTopK; i += 256) kept[out + i] = 0;
  if (!t) {
    // When the whole final bin fits, radix_cut returns a conservative strict
    // lower bound. Either kind of cut safely rejects later keys at or below it.
    meta[r] = {pivot, int(count), dst, 0};
  }
}

// Merge one window [win_start, win_end) of window-local scores into each query's running exact top-k.
// Preserves exact ascending global-ID order and tie-breaking by lower global ID.
__global__ void __launch_bounds__(256)
    select_window_merge(const float* __restrict__ win_scores, int win_stride, int win_start, int win_end,
                        bool last_window, DsaBatch batch, int k, uint32_t* __restrict__ kept_keys_base,
                        int* __restrict__ kept_ids_base, StreamSelectMeta* __restrict__ meta) {
  __shared__ unsigned bins[256], tails[8];
  __shared__ uint32_t new_keys[kDsaTopK];
  __shared__ int new_ids[kDsaTopK];
  __shared__ RadixCut cut;
  const int tid = threadIdx.x, r = blockIdx.x;
  const int visible = batch.visible(r);
  const size_t buf_stride = size_t(batch.queries) * size_t(k);
  int* ids0 = kept_ids_base + size_t(r) * size_t(k);
  int* ids1 = ids0 + buf_stride;
  uint32_t* keys0 = kept_keys_base + size_t(r) * size_t(k);
  uint32_t* keys1 = keys0 + buf_stride;

  int old_count = 0, src_buf = 0;
  uint32_t old_cutoff = 0;
  if (win_start > 0) {
    const StreamSelectMeta m = meta[r];
    old_count = m.count;
    old_cutoff = m.cutoff;
    src_buf = m.buf;
  }

  const int local_end = min(visible, win_end);
  const int local_n = local_end - win_start;
  if (local_n <= 0) {
    if (win_start == 0) {
      for (int i = tid; i < k; i += 256) ids0[i] = -1;
      if (!tid) meta[r] = {0u, 0, 0, 0};
    } else if (last_window && src_buf == 1) {
      for (int i = tid; i < k; i += 256) ids0[i] = ids1[i];
    }
    return;
  }

  const bool full = (old_count == k);
  const float* row_scores = win_scores + size_t(r) * size_t(win_stride);

  // Single pass over the window: count qualifying keys and compact up to kDsaTopK in ascending ID order.
  // Because every earlier kept ID is < win_start <= new ID, a new key == old_cutoff can never displace
  // an earlier kept entry when old_count == k.
  // One workgroup scan per 1024 scores. Once the candidates overflow LDS,
  // the radix path reads the whole score row, so no further compaction is needed.
  auto candidates = [&](int start, unsigned (&keys)[4]) {
    const auto raw=LoadScores(row_scores,start,local_n);
    unsigned count=0;
#pragma unroll
    for (int j=0;j<4;++j) {
      const auto key=start+j<local_n ? score_key(__uint_as_float(raw[j])) : 0u;
      keys[j]=full && key<=old_cutoff ? 0u : key;
      count+=keys[j]!=0;
    }
    return count;
  };
  unsigned cand_count = 0;
  for (int base=0;base<local_n;base+=1024) {
    const int start=base+4*tid;
    unsigned keys[4],total;
    const unsigned n=candidates(start,keys);
    unsigned dest=cand_count+exclusive(n,tails,total);
    cand_count+=total;
    if (cand_count>unsigned(kDsaTopK)) break;
#pragma unroll
    for (int j=0;j<4;++j) if (keys[j]) {
      new_keys[dest]=keys[j];
      new_ids[dest++]=win_start+start+j;
    }
  }

  if (cand_count == 0u) {
    if (win_start == 0) {
      for (int i = tid; i < k; i += 256) ids0[i] = -1;
      if (!tid) meta[r] = {0u, 0, 0, 0};
    } else if (last_window && src_buf == 1) {
      for (int i = tid; i < k; i += 256) ids0[i] = ids1[i];
    }
    return;
  }
  // Ensure every wave's writes to new_keys/new_ids in LDS are visible before Subcase A/B reads them.
  __syncthreads();

  const int dst_buf = (win_start == 0) ? 0 : (src_buf ^ 1);
  const uint32_t* src_keys = src_buf ? keys1 : keys0;
  const int* src_ids = src_buf ? ids1 : ids0;
  uint32_t* dst_keys = dst_buf ? keys1 : keys0;
  int* dst_ids = dst_buf ? ids1 : ids0;

  // Subcase A: all old kept entries plus all qualifying window entries fit within k.
  if (unsigned(old_count) + cand_count <= unsigned(k)) {
    unsigned local_min = 0xffffffffu;
    for (int i = tid; i < old_count; i += 256) {
      const uint32_t kv = src_keys[i];
      dst_keys[i] = kv;
      dst_ids[i] = src_ids[i];
      local_min = min(local_min, kv);
    }
    for (int i = tid; i < int(cand_count); i += 256) {
      const uint32_t kv = new_keys[i];
      dst_keys[old_count + i] = kv;
      dst_ids[old_count + i] = new_ids[i];
      local_min = min(local_min, kv);
    }
    const int new_count = old_count + int(cand_count);
    for (int i = new_count + tid; i < k; i += 256) dst_ids[i] = -1;
    const unsigned min_key = (new_count == k) ? block_min_u32(local_min, tails) : 0u;
    if (last_window && dst_buf == 1) {
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
      __syncthreads();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
      for (int i = tid; i < k; i += 256) ids0[i] = dst_ids[i];
    }
    if (!tid) meta[r] = {min_key, new_count, dst_buf, 0};
    return;
  }

  // Subcase B: select exact top-k over [src (old_count)] ++ [qualifying window items].
  const bool use_lds = (cand_count <= unsigned(kDsaTopK));
  unsigned pivot = 0, mask = 0, need = unsigned(k);
  for (int shift = 24; shift >= 0 && need; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
    for (int i = tid; i < old_count; i += 256) {
      const unsigned key = src_keys[i];
      if (key && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
    }
    if (use_lds) {
      for (int i = tid; i < int(cand_count); i += 256) {
        const unsigned key = new_keys[i];
        if (key && (key & mask) == pivot) atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
      }
    } else {
      for (int i = tid; i < local_n; i += 256) {
        const unsigned key = score_key(row_scores[i]);
        if (key && (!full || key > old_cutoff) && (key & mask) == pivot) {
          atomicAdd(&bins[255 - ((key >> shift) & 255)], 1u);
        }
      }
    }
    __syncthreads();
    const unsigned count = bins[tid];
    unsigned total;
    const unsigned prior = exclusive(count, tails, total);
    if (total < need) {
      pivot = need = 0;
      break;
    }
    if (prior < need && prior + count >= need) {
      cut = radix_cut(pivot | (unsigned(255 - tid) << shift), count, need - prior);
    }
    __syncthreads();
    pivot = cut.pivot;
    need = cut.need;
    mask |= 255u << shift;
  }

  // Scatter winners in strictly ascending global ID order: old kept items first, then new window items.
  unsigned greater = 0, equal = 0, local_min = 0xffffffffu;
  for (int base = 0; base < old_count; base += 256) {
    const int i = base + tid;
    const unsigned key = i < old_count ? src_keys[i] : 0u;
    const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
    unsigned total;
    const unsigned prior = exclusive<true>(flags, tails, total);
    const unsigned eq = equal + (prior >> 16);
    if (key > pivot || (key && key == pivot && eq < need)) {
      const unsigned out_idx = greater + (prior & 65535u) + (eq < need ? eq : need);
      dst_keys[out_idx] = key;
      dst_ids[out_idx] = src_ids[i];
      local_min = min(local_min, key);
    }
    greater += total & 65535u;
    equal += total >> 16;
    if (greater + (equal < need ? equal : need) == unsigned(k)) break;
  }

  if (greater + (equal < need ? equal : need) < unsigned(k)) {
    if (use_lds) {
      for (int base = 0; base < int(cand_count); base += 256) {
        const int i = base + tid;
        const unsigned key = i < int(cand_count) ? new_keys[i] : 0u;
        const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
        unsigned total;
        const unsigned prior = exclusive<true>(flags, tails, total);
        const unsigned eq = equal + (prior >> 16);
        if (key > pivot || (key && key == pivot && eq < need)) {
          const unsigned out_idx = greater + (prior & 65535u) + (eq < need ? eq : need);
          dst_keys[out_idx] = key;
          dst_ids[out_idx] = new_ids[i];
          local_min = min(local_min, key);
        }
        greater += total & 65535u;
        equal += total >> 16;
        if (greater + (equal < need ? equal : need) == unsigned(k)) break;
      }
    } else {
      for (int base=0;base<local_n;base+=1024) {
        const int start=base+4*tid;
        unsigned keys[4],flags=0,total;
        candidates(start,keys);
#pragma unroll
        for (unsigned key:keys) flags+=unsigned(key>pivot)+(unsigned(key && key==pivot)<<16);
        unsigned prior=exclusive(flags,tails,total);
#pragma unroll
        for (int j=0;j<4;++j) {
          const unsigned key=keys[j],eq=equal+(prior>>16);
          if (key>pivot || (key && key==pivot && eq<need)) {
            const unsigned out_idx=greater+(prior&65535u)+min(eq,need);
            dst_keys[out_idx]=key;
            dst_ids[out_idx]=win_start+start+j;
            local_min=min(local_min,key);
          }
          prior+=unsigned(key>pivot)+(unsigned(key && key==pivot)<<16);
        }
        greater+=total&65535u;
        equal+=total>>16;
        if (greater + (equal < need ? equal : need) == unsigned(k)) break;
      }
    }
  }

  const unsigned emitted = greater + (equal < need ? equal : need);
  for (int i = int(emitted) + tid; i < k; i += 256) dst_ids[i] = -1;
  const unsigned min_key = (emitted == unsigned(k)) ? block_min_u32(local_min, tails) : 0u;
  if (last_window && dst_buf == 1) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    for (int i = tid; i < k; i += 256) ids0[i] = dst_ids[i];
  }
  if (!tid) meta[r] = {min_key, int(emitted), dst_buf, 0};
}

inline hipError_t MergePanel(const float* scores, int width, int start, int end, int scan_end,
                             DsaBatch batch, int k, uint32_t* keys, int* ids,
                             StreamSelectMeta* meta, hipStream_t stream) {
  if (width == kStreamWindowF16 && k == kDsaTopK)
    RegisterMerge<<<batch.queries, 256, 0, stream>>>(scores, width, start, end, batch, keys, ids, meta);
  else
    select_window_merge<<<batch.queries, 256, 0, stream>>>(
        scores, width, start, end, end >= scan_end, batch, k, keys, ids, meta);
  return hipGetLastError();
}

// --- Multi-workgroup exact radix top-k selection for small-batch long-context decode ---

// Use identical split boundaries for all three histograms and for emission.
// LoadScores also handles unaligned row starts and the final one to three scores.
__host__ __device__ constexpr int MwgChunk(int n, int splits) {
  const int span = (n + splits - 1) / splits;
  return wave13::fast_mwg_select ? (span + 3) & ~3 : span;
}

__global__ void __launch_bounds__(256)
    select_mwg_init(int* __restrict__ ids, MwgQueryState* __restrict__ states, int k) {
  const int tid = threadIdx.x, r = blockIdx.x;
  int* row_ids = ids + size_t(r) * size_t(k);
  if constexpr (wave13::fast_mwg_select) {
    if ((k & 3) == 0 && (reinterpret_cast<uintptr_t>(row_ids) & 15u) == 0) {
      const DsaU32x4 neg{~0u, ~0u, ~0u, ~0u};
      for (int i = tid; i < (k >> 2); i += 256) __builtin_memcpy(row_ids + 4*i, &neg, 16);
    } else {
      for (int i = tid; i < k; i += 256) row_ids[i] = -1;
    }
    auto* bytes = reinterpret_cast<unsigned char*>(&states[r]);
    constexpr int nvecs = int(sizeof(MwgQueryState) / sizeof(DsaU32x4));
    const DsaU32x4 zero{};
    for (int i = tid; i < nvecs; i += 256) __builtin_memcpy(bytes + 16*i, &zero, 16);
  } else {
    for (int i = tid; i < k; i += 256) row_ids[i] = -1;
    auto* words = reinterpret_cast<unsigned*>(&states[r]);
    constexpr int nwords = int(sizeof(MwgQueryState) / sizeof(unsigned));
    for (int i = tid; i < nwords; i += 256) words[i] = 0u;
  }
}

template <int Pass, class Batch>
__global__ void __launch_bounds__(256)
    select_mwg_radix(const float* __restrict__ scores, MwgQueryState* __restrict__ states, Batch batch, int k,
                     int splits) {
  constexpr int kShift = (Pass == 0) ? 21 : (Pass == 1 ? 10 : 0);
  constexpr int kBins = (Pass == 2) ? 1024 : 2048;
  constexpr unsigned kBinMask = unsigned(kBins - 1);
  constexpr unsigned kPrevMask = (Pass == 0) ? 0u : (Pass == 1 ? 0xffe00000u : 0xfffffc00u);

  __shared__ unsigned bins[kBins], tails[8];
  __shared__ unsigned is_last;
  const int tid = threadIdx.x, s = blockIdx.x, r = blockIdx.y;
  const int n = batch.visible(r);
  if (n <= 0) return;
  MwgQueryState& st = states[r];
  if (n <= k) {
    if constexpr (Pass == 0) {
      if (s == 0 && tid == 0) st.early_done = 1u;
    }
    return;
  }
  if constexpr (Pass > 0) {
    if (st.early_done) return;
  }

  const unsigned prev_pivot = (Pass == 0) ? 0u : st.pivot;
  const unsigned target_need = (Pass == 0) ? unsigned(k) : st.need;
  const int chunk = MwgChunk(n, splits);
  const int lo = min(n, s * chunk);
  const int hi = min(n, lo + chunk);

  for (int b = tid; b < kBins; b += 256) bins[b] = 0u;
  __syncthreads();

  const float* row = scores + size_t(r) * size_t(batch.context);
  if constexpr (wave13::fast_mwg_select) {
    for (int base = lo; base < hi; base += 1024) {
      const int p = base + 4 * tid;
      if (p < hi) {
        const auto raw = LoadScores(row, p, hi);
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          if (p + z < hi) {
            const unsigned key = score_key(__uint_as_float(raw[z]));
            if (key && ((key & kPrevMask) == prev_pivot)) {
              atomicAdd(&bins[kBinMask - ((key >> kShift) & kBinMask)], 1u);
            }
          }
        }
      }
    }
  } else {
    for (int i = lo + tid; i < hi; i += 256) {
      const unsigned key = score_key(row[i]);
      if (key && ((key & kPrevMask) == prev_pivot)) {
        atomicAdd(&bins[kBinMask - ((key >> kShift) & kBinMask)], 1u);
      }
    }
  }
  __syncthreads();

  unsigned* ghist = (Pass == 0) ? st.hist1 : (Pass == 1 ? st.hist2 : st.hist3);
  for (int b = tid; b < kBins; b += 256) {
    const unsigned c = bins[b];
    if (c) atomicAdd(&ghist[b], c);
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    unsigned* counter = (Pass == 0) ? &st.done1 : (Pass == 1 ? &st.done2 : &st.done3);
    is_last = (__hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
               unsigned(splits - 1));
  }
  __syncthreads();
  if (!is_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  if constexpr (wave13::radix_scan) {
    // Each lane owns four or eight adjacent bins, in descending score order.
    // Scan their totals once. Only the lane containing rank k resolves a bin.
    constexpr int width = kBins / 256;
    static_assert(width == 4 || width == 8);
    unsigned counts[width], sum = 0;
    __builtin_memcpy(counts, ghist + tid * width, sizeof(counts));
#pragma unroll
    for (int i = 0; i < width; ++i) sum += counts[i];
    unsigned total;
    const unsigned prior = exclusive(sum, tails, total);
    if (total < target_need) {
      if (!tid) {
        st.pivot = st.need = 0;
        st.early_done = 1;
      }
    } else if (prior < target_need && target_need <= prior + sum) {
      unsigned rank = target_need - prior;
#pragma unroll
      for (int i = 0; i < width; ++i) {
        if (rank <= counts[i]) {
          const unsigned bin = unsigned(tid * width + i);
          const auto cut = radix_cut(prev_pivot | ((kBinMask - bin) << kShift), counts[i], rank);
          st.pivot = cut.pivot;
          st.need = cut.need;
          st.early_done = unsigned(!cut.need);
          break;
        }
        rank -= counts[i];
      }
    }
    return;
  }

  unsigned running = 0u;
  bool found = false;
  for (int base = 0; base < kBins; base += 256) {
    const unsigned count = ghist[base + tid];
    unsigned total;
    const unsigned prior = running + exclusive(count, tails, total);
    if (!found && prior < target_need && prior + count >= target_need) {
      const unsigned bin = unsigned(base + tid);
      const RadixCut c = radix_cut(prev_pivot | ((kBinMask - bin) << kShift), count, target_need - prior);
      st.pivot = c.pivot;
      st.need = c.need;
      st.early_done = (c.need == 0u) ? 1u : 0u;
    }
    running += total;
    if (running >= target_need) {
      found = true;
      break;
    }
  }
  if (!found && tid == 0) {
    // Fewer than k finite scores across the entire visible prefix: emit all finite scores.
    st.pivot = 0u;
    st.need = 0u;
    st.early_done = 1u;
  }
}

template <class Batch>
__global__ void __launch_bounds__(256)
    select_mwg_scatter(const float* __restrict__ scores, int* __restrict__ ids,
                       MwgQueryState* __restrict__ states, uint32_t* __restrict__ cand_base, Batch batch, int k,
                       int splits) {
  __shared__ unsigned tails[8];
  __shared__ unsigned is_last;
  const int tid = threadIdx.x, s = blockIdx.x, r = blockIdx.y;
  const int n = batch.visible(r);
  if (n <= 0) return;

  MwgQueryState& st = states[r];
  const unsigned pivot = st.pivot;
  const unsigned need = st.need;
  const int chunk = MwgChunk(n, splits);
  const int lo = min(n, s * chunk);
  const int hi = min(n, lo + chunk);

  uint32_t* my_cand = cand_base + (size_t(r) * size_t(splits) + size_t(s)) * size_t(k);
  const float* row = scores + size_t(r) * size_t(batch.context);

  unsigned local_gt = 0u, local_eq = 0u;
  if constexpr (wave13::fast_mwg_select) {
    for (int base = lo; base < hi; base += 1024) {
      const int p = base + 4 * tid;
      const auto raw = p < hi ? LoadScores(row, p, hi) : DsaU32x4{};
      unsigned keys[4], gt_flags = 0u, eq_flags = 0u;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const unsigned key = (p + z < hi) ? score_key(__uint_as_float(raw[z])) : 0u;
        keys[z] = key;
        gt_flags += unsigned(key > pivot);
        eq_flags += unsigned(key != 0u && key == pivot);
      }
      unsigned total;
      const unsigned prior = exclusive<false>(gt_flags | (eq_flags << 16), tails, total);
      unsigned cur_gt = local_gt + (prior & 65535u);
      unsigned cur_eq = local_eq + (prior >> 16);
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const unsigned key = keys[z];
        const bool is_gt = key > pivot;
        const bool is_eq = key != 0u && key == pivot;
        if (is_gt || (is_eq && cur_eq < need)) {
          const unsigned out_pos = cur_gt + (cur_eq < need ? cur_eq : need);
          my_cand[out_pos] = uint32_t(p + z) | (is_eq ? 0x80000000u : 0u);
        }
        cur_gt += unsigned(is_gt);
        cur_eq += unsigned(is_eq);
      }
      local_gt += total & 65535u;
      local_eq += total >> 16;
    }
  } else {
    for (int base = lo; base < hi; base += 256) {
      const int p = base + tid;
      const unsigned key = p < hi ? score_key(row[p]) : 0u;
      const unsigned is_gt = unsigned(key > pivot);
      const unsigned is_eq = unsigned(key != 0u && key == pivot);
      unsigned total;
      const unsigned prior = exclusive<true>(is_gt | (is_eq << 16), tails, total);
      const unsigned eq_rank = local_eq + (prior >> 16);
      if (is_gt || (is_eq && eq_rank < need)) {
        const unsigned out_pos = local_gt + (prior & 65535u) + (eq_rank < need ? eq_rank : need);
        my_cand[out_pos] = uint32_t(p) | (is_eq ? 0x80000000u : 0u);
      }
      local_gt += total & 65535u;
      local_eq += total >> 16;
    }
  }

  const unsigned saved_eq = local_eq < need ? local_eq : need;
  if (tid == 0) {
    st.block_gt[s] = local_gt;
    st.block_eq[s] = saved_eq;
    st.block_saved[s] = local_gt + saved_eq;
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    is_last = (__hip_atomic_fetch_add(&st.done4, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
               unsigned(splits - 1));
  }
  __syncthreads();
  if (!is_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  int* out_ids = ids + size_t(r) * size_t(k);
  if constexpr (wave14::parallel_merge) {
    // Every split saved all strict winners and up to need equal keys.
    // When the combined list fits, none of those ties needs trimming.
    // Each wave computes the same prefix and copies disjoint splits.
    if (splits<=32) {
      const int lane=tid&31, wave=tid>>5;
      unsigned end=lane<splits ? st.block_saved[lane] : 0u;
#pragma unroll
      for (int d=1;d<32;d*=2) {
        const unsigned prior=__shfl_up(end,d,32);
        if (lane>=d) end+=prior;
      }
      if (__shfl(end,31,32)<=unsigned(k)) {
        for (int b=wave;b<splits;b+=8) {
          const unsigned begin=b ? __shfl(end,b-1,32) : 0u;
          const unsigned stop=__shfl(end,b,32);
          const auto* src=cand_base+(size_t(r)*splits+b)*k;
          for (unsigned i=lane;i<stop-begin;i+=32)
            out_ids[begin+i]=int(src[i]&0x7fffffffu);
        }
        return;
      }
    }
  }
  // More than k candidates means a boundary tie crosses split ownership.
  unsigned out_pos = 0u, eq_used = 0u;
  for (int b = 0; b < splits && out_pos < unsigned(k); ++b) {
    const unsigned cnt = st.block_saved[b];
    const unsigned b_gt = st.block_gt[b];
    const unsigned b_eq = st.block_eq[b];
    if (!cnt || (b_gt == 0u && eq_used >= need)) continue;
    const uint32_t* src = cand_base + (size_t(r) * size_t(splits) + size_t(b)) * size_t(k);
    if (eq_used + b_eq <= need) {
      for (int i = tid; i < int(cnt); i += 256) {
        out_ids[out_pos + unsigned(i)] = int(src[i] & 0x7fffffffu);
      }
      out_pos += cnt;
      eq_used += b_eq;
    } else {
      unsigned cur_gt = 0u, cur_eq = 0u;
      const unsigned eq_rem = eq_used < need ? (need - eq_used) : 0u;
      for (int base = 0; base < int(cnt); base += 256) {
        const int i = base + tid;
        const uint32_t entry = i < int(cnt) ? src[i] : 0u;
        const bool valid = i < int(cnt);
        const unsigned is_eq = valid ? (entry >> 31) : 0u;
        const unsigned is_gt = valid ? (1u - is_eq) : 0u;
        unsigned total;
        const unsigned prior = exclusive<true>(is_gt | (is_eq << 16), tails, total);
        const unsigned eq_rank = cur_eq + (prior >> 16);
        if (is_gt || (is_eq && eq_rank < eq_rem)) {
          const unsigned dst = out_pos + cur_gt + (prior & 65535u) + (eq_rank < eq_rem ? eq_rank : eq_rem);
          out_ids[dst] = int(entry & 0x7fffffffu);
        }
        cur_gt += total & 65535u;
        cur_eq += total >> 16;
      }
      out_pos += cur_gt + (cur_eq < eq_rem ? cur_eq : eq_rem);
      eq_used += (cur_eq < eq_rem ? cur_eq : eq_rem);
    }
  }
}

// --- Wave 16: 3-kernel, 2-sweep Coarse-12bit + Compact-Finish exact top-k ---
// Halves full-context DRAM sweeps (4 -> 2), launches (5 -> 3), and agent fences (4 -> 2),
// keeps exact 16,384 B and 4,096 B LDS for 100% CU occupancy, and resolves the 20-bit suffix
// in-LDS over only the compacted boundary bucket (with an inline exact overflow fallback).
__global__ void __launch_bounds__(256)
    select_mwg_init_fast(MwgFastState* __restrict__ states) {
  const int tid = threadIdx.x, r = blockIdx.x;
  auto* bytes = reinterpret_cast<unsigned char*>(&states[r]);
  constexpr int nvecs = int(sizeof(MwgFastState) / sizeof(DsaU32x4));
  const DsaU32x4 zero{};
  for (int i = tid; i < nvecs; i += 256) __builtin_memcpy(bytes + 16 * i, &zero, 16);
}

template <class Batch>
__global__ void __launch_bounds__(256)
    select_mwg_coarse(const float* __restrict__ scores, MwgFastState* __restrict__ states,
                      Batch batch, int k, int splits) {
  union CoarseSmem {
    unsigned bins[4096];
    struct { unsigned tails[8]; unsigned is_last; } red;
  };
  static_assert(sizeof(CoarseSmem) == 16384);
  __shared__ CoarseSmem smem;
  const int tid = threadIdx.x, s = blockIdx.x, r = blockIdx.y;
  const int n = batch.visible(r);
  if (n <= 0) return;
  MwgFastState& st = states[r];
  if (n <= k) {
    if (s == 0 && tid == 0) {
      st.coarse_bucket = 0u;
      st.need_in_bucket = 0u;
      st.early_done = 1u;
    }
    return;
  }

  for (int b = tid; b < 4096; b += 256) smem.bins[b] = 0u;
  __syncthreads();

  const int chunk = MwgChunk(n, splits);
  const int lo = min(n, s * chunk);
  const int hi = min(n, lo + chunk);
  const float* row = scores + size_t(r) * size_t(batch.context);
  for (int base = lo; base < hi; base += 1024) {
    const int p = base + 4 * tid;
    if (p < hi) {
      const auto raw = LoadScores(row, p, hi);
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        if (p + z < hi) {
          const unsigned key = score_key(__uint_as_float(raw[z]));
          if (key) atomicAdd(&smem.bins[4095u - (key >> 20)], 1u);
        }
      }
    }
  }
  __syncthreads();

  for (int b = tid; b < 4096; b += 256) {
    const unsigned c = smem.bins[b];
    if (c) atomicAdd(&st.hist0[b], c);
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    smem.red.is_last = (__hip_atomic_fetch_add(&st.done1, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                        unsigned(splits - 1));
  }
  __syncthreads();
  const bool last = smem.red.is_last != 0u;
  __syncthreads();
  if (!last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  unsigned counts[16], sum = 0u;
  __builtin_memcpy(counts, st.hist0 + tid * 16, sizeof(counts));
#pragma unroll
  for (int i = 0; i < 16; ++i) sum += counts[i];
  unsigned total;
  const unsigned prior = exclusive(sum, smem.red.tails, total);
  const unsigned target = unsigned(k);
  if (total < target) {
    if (!tid) {
      st.coarse_bucket = 0u;
      st.need_in_bucket = 0u;
      st.early_done = 1u;
    }
  } else if (prior < target && target <= prior + sum) {
    unsigned rank = target - prior;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (rank <= counts[i]) {
        const unsigned bin = unsigned(tid * 16 + i);
        const unsigned bucket_hi = 4095u - bin;
        if (rank == counts[i]) {
          // Exact bucket boundary: all keys with (key >> 20) > bucket_hi - 1 win with zero ties.
          st.coarse_bucket = bucket_hi ? bucket_hi - 1u : 0u;
          st.gt_total = target;
          st.eq_total = 0u;
          st.need_in_bucket = 0u;
          st.early_done = 1u;
        } else {
          st.coarse_bucket = bucket_hi;
          st.gt_total = target - rank;
          st.eq_total = counts[i];
          st.need_in_bucket = rank;
          st.early_done = 0u;
        }
        break;
      }
      rank -= counts[i];
    }
  }
}

__device__ __forceinline__ void MwgResolve10Bit(unsigned* bins, unsigned* tails, RadixCut& cut,
                                                unsigned& pivot, unsigned& need, unsigned& mask, int shift) {
  const int tid = threadIdx.x;
  unsigned counts[4], sum = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    counts[i] = bins[tid * 4 + i];
    sum += counts[i];
  }
  __syncthreads();
  unsigned total;
  const unsigned prior = exclusive(sum, tails, total);
  if (prior < need && need <= prior + sum) {
    unsigned rank = need - prior;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (rank <= counts[i]) {
        const unsigned bin = unsigned(tid * 4 + i);
        cut = radix_cut(pivot | ((1023u - bin) << shift), counts[i], rank);
        break;
      }
      rank -= counts[i];
    }
  }
  __syncthreads();
  pivot = __builtin_amdgcn_readfirstlane(cut.pivot);
  need = __builtin_amdgcn_readfirstlane(cut.need);
  mask |= 1023u << shift;
  __syncthreads();
}

template <class Batch>
__global__ void __launch_bounds__(256)
    select_mwg_compact_finish(const float* __restrict__ scores, int* __restrict__ ids,
                              MwgFastState* __restrict__ states, uint32_t* __restrict__ cand_base,
                              Batch batch, int k, int splits) {
  union FinishSmem {
    unsigned bins[1024];
    struct { unsigned tails[8]; RadixCut cut; unsigned is_last; } red;
  };
  static_assert(sizeof(FinishSmem) == 4096);
  __shared__ FinishSmem smem;
  const int tid = threadIdx.x, s = blockIdx.x, r = blockIdx.y;
  const int n = batch.visible(r);
  int* out_ids = ids + size_t(r) * size_t(k);
  if (n <= 0) {
    if (s == 0) {
      for (int i = tid; i < k; i += 256) out_ids[i] = -1;
    }
    return;
  }

  MwgFastState& st = states[r];
  const unsigned coarse_hi = st.coarse_bucket;
  const bool collect_eq = (st.early_done == 0u);
  const unsigned split_cap = unsigned(2 * k);
  const int chunk = MwgChunk(n, splits);
  const int lo = min(n, s * chunk);
  const int hi = min(n, lo + chunk);

  const size_t slot_stride = size_t(split_cap) * 2u;
  uint32_t* my_pos = cand_base + (size_t(r) * size_t(splits) + size_t(s)) * slot_stride;
  uint32_t* my_key = my_pos + split_cap;
  const float* row = scores + size_t(r) * size_t(batch.context);

  const bool final_nt = batch.context >= 32768;
  unsigned local_gt = 0u, local_eq = 0u;
  for (int base = lo; base < hi; base += 1024) {
    const int p = base + 4 * tid;
    const auto raw = p < hi ? LoadScoresFinal(row, p, hi, final_nt) : DsaU32x4{};
    unsigned keys[4], gt_flags = 0u, eq_flags = 0u;
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const unsigned key = (p + z < hi) ? score_key(__uint_as_float(raw[z])) : 0u;
      keys[z] = key;
      const unsigned bucket = key >> 20;
      gt_flags += unsigned(bucket > coarse_hi);
      eq_flags += unsigned(collect_eq && bucket == coarse_hi);
    }
    unsigned total;
    const unsigned prior = exclusive<false>(gt_flags | (eq_flags << 16), smem.red.tails, total);
    unsigned cur = local_gt + local_eq + (prior & 65535u) + (prior >> 16);
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const unsigned key = keys[z];
      const unsigned bucket = key >> 20;
      if (bucket > coarse_hi || (collect_eq && bucket == coarse_hi)) {
        if (cur < split_cap) {
          my_pos[cur] = uint32_t(p + z);
          my_key[cur] = key;
        }
        ++cur;
      }
    }
    local_gt += total & 65535u;
    local_eq += total >> 16;
  }

  if (tid == 0) {
    const unsigned saved = local_gt + local_eq;
    if (saved > split_cap) atomicExch(&st.overflow, 1u);
    st.block_gt[s] = local_gt;
    st.block_eq[s] = local_eq;
    st.block_saved[s] = saved;
  }
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    smem.red.is_last = (__hip_atomic_fetch_add(&st.done2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                        unsigned(splits - 1));
  }
  __syncthreads();
  const bool last = smem.red.is_last != 0u;
  __syncthreads();
  if (!last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  // Fast exact path: all splits fit inside split_cap.
  if (!st.overflow) {
    if (st.early_done) {
      // Zero ties: copy up to 64 splits in parallel across 8 waves and pad tail with -1.
      const int lane = tid & 31, wave = tid >> 5;
      unsigned end0 = lane < splits ? st.block_saved[lane] : 0u;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const unsigned p = __shfl_up(end0, d, 32);
        if (lane >= d) end0 += p;
      }
      const unsigned sum0 = __shfl(end0, 31, 32);
      unsigned end1 = (lane + 32) < splits ? st.block_saved[lane + 32] : 0u;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const unsigned p = __shfl_up(end1, d, 32);
        if (lane >= d) end1 += p;
      }
      const unsigned total_emitted = sum0 + __shfl(end1, 31, 32);
      for (int b = wave; b < splits; b += 8) {
        const unsigned stop = b < 32 ? __shfl(end0, b, 32) : (sum0 + __shfl(end1, b - 32, 32));
        const unsigned begin =
            !b ? 0u : (b <= 32 ? __shfl(end0, b - 1, 32) : (sum0 + __shfl(end1, b - 33, 32)));
        const uint32_t* src = cand_base + (size_t(r) * size_t(splits) + size_t(b)) * slot_stride;
        for (unsigned i = unsigned(lane); i < stop - begin; i += 32u) out_ids[begin + i] = int(src[i]);
      }
      for (unsigned i = total_emitted + unsigned(tid); i < unsigned(k); i += 256u) out_ids[i] = -1;
      return;
    }

    // Resolve the remaining 20 bits in LDS over only the compacted boundary entries (~100..1,000 keys).
    unsigned pivot = coarse_hi << 20;
    unsigned mask = 0xfff00000u;
    unsigned need = st.need_in_bucket;
#pragma unroll 1
    for (int shift = 10; shift >= 0 && need; shift -= 10) {
      for (int b = tid; b < 1024; b += 256) smem.bins[b] = 0u;
      __syncthreads();
      for (int b = 0; b < splits; ++b) {
        if (!st.block_eq[b]) continue;
        const unsigned cnt = st.block_saved[b];
        const uint32_t* sk = cand_base + (size_t(r) * size_t(splits) + size_t(b)) * slot_stride + split_cap;
        for (unsigned i = unsigned(tid); i < cnt; i += 256u) {
          const unsigned key = sk[i];
          if ((key & mask) == pivot) atomicAdd(&smem.bins[1023u - ((key >> shift) & 1023u)], 1u);
        }
      }
      __syncthreads();
      MwgResolve10Bit(smem.bins, smem.red.tails, smem.red.cut, pivot, need, mask, shift);
    }

    unsigned out_pos = 0u, eq_used = 0u;
    for (int b = 0; b < splits && out_pos < unsigned(k); ++b) {
      const unsigned cnt = st.block_saved[b];
      if (!cnt) continue;
      const uint32_t* sp = cand_base + (size_t(r) * size_t(splits) + size_t(b)) * slot_stride;
      if (!st.block_eq[b]) {
        for (unsigned i = unsigned(tid); i < cnt; i += 256u) out_ids[out_pos + i] = int(sp[i]);
        out_pos += cnt;
        continue;
      }
      const uint32_t* sk = sp + split_cap;
      for (unsigned base = 0u; base < cnt && out_pos < unsigned(k); base += 256u) {
        const unsigned i = base + unsigned(tid);
        const bool valid = i < cnt;
        const unsigned key = valid ? sk[i] : 0u;
        const unsigned is_gt = valid ? unsigned(key > pivot) : 0u;
        const unsigned is_eq = valid ? unsigned(key == pivot) : 0u;
        unsigned total;
        const unsigned prior = exclusive<true>(is_gt | (is_eq << 16), smem.red.tails, total);
        const unsigned eq_rem = eq_used < need ? (need - eq_used) : 0u;
        const unsigned cur_eq = prior >> 16;
        if (is_gt || (is_eq && cur_eq < eq_rem)) {
          out_ids[out_pos + (prior & 65535u) + (cur_eq < eq_rem ? cur_eq : eq_rem)] = int(sp[i]);
        }
        const unsigned take_eq = min(total >> 16, eq_rem);
        out_pos += (total & 65535u) + take_eq;
        eq_used += take_eq;
      }
    }
    for (unsigned i = out_pos + unsigned(tid); i < unsigned(k); i += 256u) out_ids[i] = -1;
    return;
  }

  // Cold inline exact fallback when an adversarial tie group overflows split_cap.
  unsigned pivot = coarse_hi << 20;
  unsigned mask = 0xfff00000u;
  unsigned need = st.need_in_bucket;
#pragma unroll 1
  for (int shift = 10; shift >= 0 && need; shift -= 10) {
    for (int b = tid; b < 1024; b += 256) smem.bins[b] = 0u;
    __syncthreads();
    for (int base = 0; base < n; base += 1024) {
      const int p = base + 4 * tid;
      if (p < n) {
        const auto raw = LoadScores(row, p, n);
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          if (p + z < n) {
            const unsigned key = score_key(__uint_as_float(raw[z]));
            if (key && (key & mask) == pivot) atomicAdd(&smem.bins[1023u - ((key >> shift) & 1023u)], 1u);
          }
        }
      }
    }
    __syncthreads();
    MwgResolve10Bit(smem.bins, smem.red.tails, smem.red.cut, pivot, need, mask, shift);
  }
  unsigned greater = 0u, equal = 0u;
  for (int base = 0; base < n; base += 256) {
    const int p = base + tid;
    const unsigned key = p < n ? score_key(row[p]) : 0u;
    const unsigned flags = unsigned(key > pivot) | (unsigned(key && key == pivot) << 16);
    unsigned total;
    const unsigned prior = exclusive<true>(flags, smem.red.tails, total);
    const unsigned eq = equal + (prior >> 16);
    if (key > pivot || (key && key == pivot && eq < need)) {
      out_ids[greater + (prior & 65535u) + (eq < need ? eq : need)] = p;
    }
    greater += total & 65535u;
    equal += total >> 16;
    if (greater + (equal < need ? equal : need) == unsigned(k)) break;
  }
  const unsigned emitted = greater + (equal < need ? equal : need);
  for (unsigned i = emitted + unsigned(tid); i < unsigned(k); i += 256u) out_ids[i] = -1;
}

#endif  // __HIPCC__ || __HIP__

}  // namespace dsa_detail

#if defined(__HIPCC__) || defined(__HIP__)

// Multi-workgroup exact top-k selection when queries are few and context is long.
// Falls back cleanly to single-workgroup select_ids when scratch is null/too small or queries > 16.
template <class Batch = DsaBatch>
inline hipError_t launch_dsa_select_fast(const float* scores, int* ids, Batch batch, int queries, int k,
                                         void* scratch, size_t scratch_bytes, hipStream_t stream) {
  if (queries <= 0 || k <= 0) return hipSuccess;
  const int splits = dsa_detail::dsa_mwg_splits(queries, batch.context);
  const size_t need_bytes = dsa_detail::dsa_mwg_select_bytes(queries, batch.context, k);
  if (splits <= 1 || !scratch || (reinterpret_cast<uintptr_t>(scratch) & 15u) || scratch_bytes < need_bytes) {
    dsa_detail::select_ids<Batch><<<queries, 256, 0, stream>>>(scores, ids, batch, k);
    return hipGetLastError();
  }
  if constexpr (wave16::fast_select_100k) {
    auto* states = static_cast<dsa_detail::MwgFastState*>(scratch);
    auto* cand_base = reinterpret_cast<uint32_t*>(states + queries);
    dsa_detail::select_mwg_init_fast<<<queries, 256, 0, stream>>>(states);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    const dim3 grid(splits, queries);
    dsa_detail::select_mwg_coarse<Batch><<<grid, 256, 0, stream>>>(scores, states, batch, k, splits);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    dsa_detail::select_mwg_compact_finish<Batch><<<grid, 256, 0, stream>>>(
        scores, ids, states, cand_base, batch, k, splits);
    return hipGetLastError();
  } else {
    auto* states = static_cast<dsa_detail::MwgQueryState*>(scratch);
    auto* cand_base = reinterpret_cast<uint32_t*>(states + queries);
    dsa_detail::select_mwg_init<<<queries, 256, 0, stream>>>(ids, states, k);
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    const dim3 grid(splits, queries);
    dsa_detail::select_mwg_radix<0, Batch><<<grid, 256, 0, stream>>>(scores, states, batch, k, splits);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    dsa_detail::select_mwg_radix<1, Batch><<<grid, 256, 0, stream>>>(scores, states, batch, k, splits);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    dsa_detail::select_mwg_radix<2, Batch><<<grid, 256, 0, stream>>>(scores, states, batch, k, splits);
    status = hipGetLastError();
    if (status != hipSuccess) return status;
    dsa_detail::select_mwg_scatter<Batch><<<grid, 256, 0, stream>>>(scores, ids, states, cand_base, batch, k, splits);
    return hipGetLastError();
  }
}

#endif  // __HIPCC__ || __HIP__

}  // namespace crucible::nemochonk::kernels
