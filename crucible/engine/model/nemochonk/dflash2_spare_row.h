// SPDX-License-Identifier: Apache-2.0
// Zero-extra-DRAM spare-row 2nd-choice candidate packing for NemoChonk DFlash-2.
// Native DecodeWidth<R> only instantiates R in {1, 2, 3, 4, 5, 6, 8, 10, 12, 16}, so
// adaptive verify counts M in {7, 9, 11, 13, 14, 15} already launch the next hardware bucket
// with 1..3 idle verify rows. Packing high-reach 2nd-choice candidates into those spare rows
// adds free lateral branches inside the exact same DecodeWidth bucket (0 extra weight reads,
// exact greedy/sampled parity via TreeFork/DFlashTreeFork).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "../../runtime/dflash_tree.h"

#if defined(__HIPCC__) || defined(__HIP__)
#define NEMO_SPARE_HD __host__ __device__
#define NEMO_SPARE_INLINE __forceinline__
#else
#define NEMO_SPARE_HD
#define NEMO_SPARE_INLINE inline
#endif

namespace crucible::nemochonk::dflash2_gpu {

inline constexpr int kDFlashSpareMaxAlts = 3;
inline constexpr float kDFlashSpareMinReach = 0.10f;

struct DraftLinearOut {
  int count = 0;                                 // Number of primary drafted tokens (0..15)
  int tokens[dflash::kBlockRows - 1] = {};       // Primary drafted token IDs
  float probs[dflash::kBlockRows - 1] = {};      // Per-step selector confidence p(tokens[e]) for ragged batch planning
  int alt_count = 0;                             // Spare-row 2nd-choice alternates in same DecodeWidth bucket (0..3)
  int alt_tokens[kDFlashSpareMaxAlts] = {};      // Alternate token IDs
  int8_t alt_parents[kDFlashSpareMaxAlts] = {};  // Parent verify row in [0..count-1] for each alternate
};

// Smallest instantiated DecodeWidth<R> bucket covering `rows` verify rows.
NEMO_SPARE_HD constexpr int DFlashSpareRowBucket(int rows) noexcept {
  if (rows <= 6) return rows;
  if (rows <= 8) return 8;
  if (rows <= 10) return 10;
  if (rows <= 12) return 12;
  return rows <= 16 ? 16 : rows;
}

// Number of free spare rows available inside the same DecodeWidth bucket without exceeding
// `max_total_rows` (which bounds context capacity and the M <= 8 narrow-verify ceiling).
NEMO_SPARE_HD constexpr int DFlashSpareRowRoom(int primary_rows, int max_total_rows) noexcept {
  if (primary_rows < 2 || max_total_rows <= primary_rows) return 0;
  const int bucket = DFlashSpareRowBucket(primary_rows);
  const int target = bucket < max_total_rows ? bucket : max_total_rows;
  const int room = target - primary_rows;
  if (room <= 0) return 0;
  return room > kDFlashSpareMaxAlts ? kDFlashSpareMaxAlts : room;
}

// Greedily pick up to DFlashSpareRowRoom(primary_drafts + 1, max_total_rows) highest-reach
// 2nd-choice alternates from the primary chain steps [0..primary_drafts-1].
// Step `e` corresponds to primary verify row `e + 1`, so its alternate attaches to parent row `e`.
NEMO_SPARE_HD NEMO_SPARE_INLINE void SelectSpareRowAlternates(
    int primary_drafts, int max_total_rows, const int* primary_tokens, const int* second_tokens,
    const float* second_reach, int* alt_tokens, int8_t* alt_parents, int* alt_count_out,
    float min_reach = kDFlashSpareMinReach) noexcept {
  for (int i = 0; i < kDFlashSpareMaxAlts; ++i) {
    alt_tokens[i] = 0;
    alt_parents[i] = -1;
  }
  const int room = DFlashSpareRowRoom(primary_drafts + 1, max_total_rows);
  if (room <= 0 || primary_drafts <= 0) {
    *alt_count_out = 0;
    return;
  }
  uint32_t picked_mask = 0u;
  const int limit = primary_drafts < 15 ? primary_drafts : 15;
  int count = 0;
  for (int k = 0; k < room; ++k) {
    int best_e = -1;
    float best_r = min_reach;
    for (int e = 0; e < limit; ++e) {
      if ((picked_mask & (1u << e)) != 0u) continue;
      const int tok = second_tokens[e];
      if (tok < 0 || tok == primary_tokens[e]) continue;
      const float r = second_reach[e];
      if (r >= best_r && (best_e < 0 || r > best_r)) {
        best_r = r;
        best_e = e;
      }
    }
    if (best_e < 0) break;
    picked_mask |= (1u << best_e);
    alt_tokens[count] = second_tokens[best_e];
    alt_parents[count] = int8_t(best_e);
    ++count;
  }
  *alt_count_out = count;
}

// For best-first --dflash-tree truncation: when adaptive curve stops inside a padded DecodeWidth
// bucket, keep already-built frontier branches in (best_m, min(bucket, tree_count)] whose
// marginal acceptance probability meets `min_reach`.
NEMO_SPARE_HD inline int ExtendTreeToSpareBucket(int best_m, int tree_count, const float* prefix_e_acc,
                                                 float min_reach = kDFlashSpareMinReach) noexcept {
  if (best_m < 2 || best_m >= tree_count) return best_m;
  const int bucket = DFlashSpareRowBucket(best_m);
  const int limit = bucket < tree_count ? bucket : tree_count;
  int m = best_m;
  while (m < limit) {
    const float marginal = prefix_e_acc[m + 1] - prefix_e_acc[m];
    if (marginal < min_reach) break;
    ++m;
  }
  return m;
}

// Materialize primary chain + validated spare-row 2nd-choice branches into (out_input, out_fork).
template <class LinearOutT, class ForkT>
inline void ApplyLinearWithSpareAlts(int anchor_token, int max_d, const LinearOutT& lin_out, bool allow_alts,
                                     std::vector<int>& out_input, ForkT& out_fork) {
  const int d = std::clamp(lin_out.count, 0, std::max(0, max_d));
  out_fork = {};
  out_input.resize(size_t(d + 1));
  out_input[0] = anchor_token;
  for (int j = 0; j < d; ++j) out_input[size_t(1 + j)] = lin_out.tokens[j];
  if (!allow_alts || d <= 0 || lin_out.alt_count <= 0) return;

  const int max_fork_rows = int(std::size(out_fork.parent));
  const int max_total = std::min(1 + max_d, max_fork_rows);
  const int room = DFlashSpareRowRoom(1 + d, max_total);
  const int n_alts = std::min({lin_out.alt_count, room, kDFlashSpareMaxAlts});
  for (int j = 0; j < n_alts; ++j) {
    const int p = int(lin_out.alt_parents[j]);
    const int tok = lin_out.alt_tokens[j];
    if (p < 0 || p >= d || tok < 0 || tok == out_input[size_t(p + 1)]) continue;
    bool dup = false;
    for (int r = d + 1; r < int(out_input.size()); ++r) {
      if (int(out_fork.parent[size_t(r)]) == p && out_input[size_t(r)] == tok) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    const int row = int(out_input.size());
    out_input.push_back(tok);
    out_fork.parent[size_t(row)] = int8_t(p);
    out_fork.branched = true;
  }
}

}  // namespace crucible::nemochonk::dflash2_gpu
