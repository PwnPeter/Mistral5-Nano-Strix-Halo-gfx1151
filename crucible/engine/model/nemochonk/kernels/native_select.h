// SPDX-License-Identifier: Apache-2.0
// Native prefill DSA row selection: index scores for the visible keys only, and a top-k select that
// holds a whole score row in the registers of one workgroup. Both give the same IDs as dsa.h.
#pragma once

#include "dsa.h"

#include <algorithm>

namespace crucible::nemochonk::kernels::native_select {

inline constexpr int kSelectContext = dsa_detail::kPanelLimit;

namespace detail {

using dsa_detail::DsaU32x4;

using dsa_detail::LoadScores;

// Same winners and order as dsa_detail::select_ids. That kernel reads the score row from memory in each of
// its five passes. Here, thread t loads scores 4 t .. 4 t + 3 of each 1,024-score block once.
template <int Blocks>
static __global__ void __launch_bounds__(256)
    SelectRow(const float* __restrict__ scores, int* __restrict__ ids, DsaBatch batch, int k) {
  __shared__ unsigned bins[dsa_detail::kRegisterBins], tails[8];
  __shared__ dsa_detail::RadixCut cut;
  const int tid = threadIdx.x, r = blockIdx.x, n = batch.visible(r);
  scores += size_t(r) * batch.context;
  ids += size_t(r) * k;
  DsaU32x4 raw[Blocks];
#pragma unroll
  for (int b = 0; b < Blocks; ++b) raw[b] = LoadScores(scores, 1024 * b + 4 * tid, n);
  // One vector for each z, so that the uniform run-time index b below stays in registers.
  using Column = unsigned __attribute__((ext_vector_type(Blocks)));
  Column keys[4];
#pragma unroll
  for (int b = 0; b < Blocks; ++b)
#pragma unroll
    for (int z = 0; z < 4; ++z)
      keys[z][b] = 1024 * b + 4 * tid + z < n ? dsa_detail::score_key(__uint_as_float(raw[b][z])) : 0;

  const auto [pivot, need] = dsa_detail::RegisterCut<Blocks>(keys, n > k ? unsigned(k) : 0, bins, tails, cut);

  // Scatter the winners in cache order. At the cutoff, take only the first 'need' equal scores.
  const unsigned tie_key = pivot ? pivot : ~0u;  // No score has the key ~0.
  if constexpr (wave13::panel_offsets) {
    // A wave sees at most 128 strict winners or ties. Its two local
    // offsets therefore fit in a byte each. Keep four membership bits
    // per class in the low byte, then discard the four original keys.
    static_assert(Blocks*8<=256 && Blocks*1024<65536);
    __shared__ unsigned bases[Blocks*8];
    const int wave=tid/32, lane=tid%32;
    Column rank{};
#pragma unroll 1
    for (int b=0;b<Blocks;++b) {
      unsigned flags=0, mask=0;
#pragma unroll
      for (int z=0;z<4;++z) {
        const auto key=keys[z][b];
        const unsigned win=key>pivot, tie=key==tie_key;
        mask|=(win | (tie<<4))<<z;
        flags+=win | (tie<<16);
      }
      unsigned sum=flags;
#pragma unroll
      for (int d=1;d<32;d*=2) {
        const unsigned v=__shfl_up(sum,d,32);
        if (lane>=d) sum+=v;
      }
      if (lane==31) bases[8*b+wave]=sum;
      rank[b]=((sum-flags)<<8) | mask;
    }
    __syncthreads();
    unsigned total;
    const unsigned start=dsa_detail::exclusive(tid<Blocks*8 ? bases[tid] : 0u,tails,total);
    if (tid<Blocks*8) bases[tid]=start;
    __syncthreads();
#pragma unroll 1
    for (int b=0;b<Blocks;++b) {
      const unsigned mask=rank[b];
      unsigned at=bases[8*b+wave]+(mask>>8);
#pragma unroll
      for (int z=0;z<4;++z) {
        const unsigned win=(mask>>z)&1, tie=(mask>>(4+z))&1, eq=at>>16;
        if (win || (tie && eq<need)) ids[(at&65535u)+min(eq,need)]=1024*b+4*tid+z;
        at+=win | (tie<<16);
      }
    }
    const unsigned used = (total & 65535u) + min(total >> 16, need);
    for (unsigned i = used + tid; i < unsigned(k); i += 256) ids[i] = -1;
    return;
  }
  unsigned greater = 0, equal = 0;
#pragma unroll 1
  for (int b = 0; b < Blocks; ++b) {
    unsigned flags = 0, total;
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const unsigned key = keys[z][b];
      flags += unsigned(key > pivot) | (unsigned(key == tie_key) << 16);
    }
    const unsigned prior = dsa_detail::exclusive(flags, tails, total);
    unsigned above = greater + (prior & 65535u), ties = equal + (prior >> 16);
#pragma unroll
    for (int z = 0; z < 4; ++z) {
      const unsigned key = keys[z][b];
      const bool wins = key > pivot, tie = key == tie_key;
      if (wins || (tie && ties < need)) ids[above + (ties < need ? ties : need)] = 1024 * b + 4 * tid + z;
      above += wins;
      ties += tie;
    }
    greater += total & 65535u;
    equal += total >> 16;
  }
  const unsigned used = greater + (equal < need ? equal : need);
  for (unsigned i = used + tid; i < unsigned(k); i += 256) ids[i] = -1;
}

}  // namespace detail

// Same contract as launch_dsa_select, for a context of 4 to kSelectContext rows.
inline hipError_t LaunchSelect(const float* scores, int* ids, DsaBatch batch, int k, hipStream_t stream) {
  if (!batch.valid() || batch.queries <= 0 || batch.context < 4 || batch.context > kSelectContext || k <= 0 ||
      k > kDsaTopK || !scores || !ids)
    return hipErrorInvalidValue;
  if (batch.context <= kSelectContext / 2)
    detail::SelectRow<kSelectContext / 2048><<<batch.queries, 256, 0, stream>>>(scores, ids, batch, k);
  else
    detail::SelectRow<kSelectContext / 1024><<<batch.queries, 256, 0, stream>>>(scores, ids, batch, k);
  return hipGetLastError();
}

// The part of the cache that some query of the batch can see. Every query keeps its visible(r).
inline DsaBatch CausalBatch(DsaBatch batch) {
  batch.context = std::min(batch.context, batch.first + batch.queries);
  return batch;
}

// Index scores for CausalBatch(batch), with its context as the row stride. The first call of a pass
// packs the keys of the full context, and the packed queries stay behind them.
inline hipError_t LaunchCausalScores(const DsaIndexQuery* query, const DsaIndexPage* pages, float* scores,
                                     DsaBatch batch, dsa_detail::IndexPanelF16* panels, bool pack_keys,
                                     hipStream_t stream) {
  if (!batch.valid() || batch.first < 0 || batch.queries <= 0 || batch.context <= 0) return hipErrorInvalidValue;
  if (!query || !scores || !panels || (!pages && (!batch.idx_segs || !batch.page_ids))) return hipErrorInvalidValue;
  constexpr int tiles = dsa_detail::kQueryTilesF16;
  const int all_keys = (batch.context + 15) / 16, query_tiles = (batch.queries + 3) / 4;
  const int packed = pack_keys ? all_keys : 0;
  auto* packed_queries = panels + all_keys;
  dsa_detail::PackIndexPanelsF16<<<packed + query_tiles, 128, 0, stream>>>(query, pages, panels, packed_queries, batch,
                                                                         packed, 0, batch.context);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  const DsaBatch seen = CausalBatch(batch);
  const dim3 grid((query_tiles + tiles - 1) / tiles, (seen.context + 255) / 256);
  dsa_detail::CachedIndexScores<<<grid, 256, 0, stream>>>(query, panels, packed_queries, scores, seen, 0,
                                                         seen.context, seen.context);
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels::native_select
