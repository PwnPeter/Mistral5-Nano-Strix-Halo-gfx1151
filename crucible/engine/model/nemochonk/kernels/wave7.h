// SPDX-License-Identifier: Apache-2.0
#pragma once

// Compile-time ablations. The loader and every consumer of its layouts
// must see the same mask. No extra branches in the hot device loops.
#ifndef NEMOCHONK_WAVE7
#define NEMOCHONK_WAVE7 239
#endif
namespace crucible::nemochonk::wave7 {
inline constexpr bool budget = NEMOCHONK_WAVE7 & 1;
inline constexpr bool vectors = NEMOCHONK_WAVE7 & 2;
inline constexpr bool dispatch = NEMOCHONK_WAVE7 & 4;
inline constexpr bool shared_gdp = NEMOCHONK_WAVE7 & 8;
// Bit 4 retired. The 16-wave tile regressed prefill on gfx1151.
inline constexpr bool experts = NEMOCHONK_WAVE7 & 32;
inline constexpr bool attention = NEMOCHONK_WAVE7 & 64;
inline constexpr bool resident_vision = NEMOCHONK_WAVE7 & 128;
}  // namespace crucible::nemochonk::wave7

#ifndef NEMOCHONK_WAVE8
#define NEMOCHONK_WAVE8 255
#endif
namespace crucible::nemochonk::wave8 {
inline constexpr bool redistribute = NEMOCHONK_WAVE8 & 1;
inline constexpr bool lazy_tree = NEMOCHONK_WAVE8 & 2;
inline constexpr bool gdp = NEMOCHONK_WAVE8 & 4;
inline constexpr bool gather = NEMOCHONK_WAVE8 & 8;
inline constexpr bool experts = NEMOCHONK_WAVE8 & 16;
inline constexpr bool decode = NEMOCHONK_WAVE8 & 32;
inline constexpr bool load = NEMOCHONK_WAVE8 & 64;
inline constexpr bool dispatch = NEMOCHONK_WAVE8 & 128;
}  // namespace crucible::nemochonk::wave8

#ifndef NEMOCHONK_WAVE9
#define NEMOCHONK_WAVE9 255
#endif
namespace crucible::nemochonk::wave9 {
inline constexpr bool lead = NEMOCHONK_WAVE9 & 1;
inline constexpr bool ten = NEMOCHONK_WAVE9 & 2;
inline constexpr bool ahead = NEMOCHONK_WAVE9 & 4;
inline constexpr bool gdp = NEMOCHONK_WAVE9 & 8;
inline constexpr bool experts = NEMOCHONK_WAVE9 & 16;
inline constexpr bool gather = NEMOCHONK_WAVE9 & 32;
inline constexpr bool route = NEMOCHONK_WAVE9 & 64;
inline constexpr bool vision_pipeline = NEMOCHONK_WAVE9 & 128;
}  // namespace crucible::nemochonk::wave9

#ifndef NEMOCHONK_WAVE10
#define NEMOCHONK_WAVE10 255
#endif
namespace crucible::nemochonk::wave10 {
inline constexpr bool lead = NEMOCHONK_WAVE10 & 1;
inline constexpr bool compact_eight = NEMOCHONK_WAVE10 & 2;
inline constexpr bool routes = NEMOCHONK_WAVE10 & 4;
inline constexpr bool indexed = NEMOCHONK_WAVE10 & 8;
inline constexpr bool restore = NEMOCHONK_WAVE10 & 16;
inline constexpr bool scales = NEMOCHONK_WAVE10 & 32;
inline constexpr bool reuse_vision = NEMOCHONK_WAVE10 & 64;
inline constexpr bool encode = NEMOCHONK_WAVE10 & 128;
}  // namespace crucible::nemochonk::wave10

#ifndef NEMOCHONK_WAVE11
#define NEMOCHONK_WAVE11 255
#endif
namespace crucible::nemochonk::wave11 {
inline constexpr bool slot_bar = NEMOCHONK_WAVE11 & 1;
inline constexpr bool prime_both = NEMOCHONK_WAVE11 & 2;
inline constexpr bool shared_key = NEMOCHONK_WAVE11 & 4;
inline constexpr bool head_encode = NEMOCHONK_WAVE11 & 8;
inline constexpr bool ready_first = NEMOCHONK_WAVE11 & 16;
inline constexpr bool gather_keys = NEMOCHONK_WAVE11 & 32;
inline constexpr bool attention_queue = NEMOCHONK_WAVE11 & 64;
inline constexpr bool sparse_tail = NEMOCHONK_WAVE11 & 128;
}  // namespace crucible::nemochonk::wave11

#ifndef NEMOCHONK_WAVE12
#define NEMOCHONK_WAVE12 255
#endif
namespace crucible::nemochonk::wave12 {
inline constexpr bool multi_index = NEMOCHONK_WAVE12 & 1;
inline constexpr bool pack_mx8 = NEMOCHONK_WAVE12 & 2;
inline constexpr bool shard_order = NEMOCHONK_WAVE12 & 4;
inline constexpr bool early_vision = NEMOCHONK_WAVE12 & 8;
inline constexpr bool compact_work = NEMOCHONK_WAVE12 & 16;
inline constexpr bool teacher = NEMOCHONK_WAVE12 & 32;
inline constexpr bool compact_queue = NEMOCHONK_WAVE12 & 64;
inline constexpr bool expand_pair = NEMOCHONK_WAVE12 & 128;
}  // namespace crucible::nemochonk::wave12

#ifndef NEMOCHONK_WAVE13
#define NEMOCHONK_WAVE13 255
#endif
namespace crucible::nemochonk::wave13 {
inline constexpr bool compact_outputs = NEMOCHONK_WAVE13 & 1;
inline constexpr bool fast_mwg_select = NEMOCHONK_WAVE13 & 2;
inline constexpr bool fixed_mx8 = NEMOCHONK_WAVE13 & 4;
inline constexpr bool overwrite_mx8 = NEMOCHONK_WAVE13 & 8;
inline constexpr bool vision_ahead = NEMOCHONK_WAVE13 & 16;
inline constexpr bool radix_scan = NEMOCHONK_WAVE13 & 32;
inline constexpr bool panel_offsets = NEMOCHONK_WAVE13 & 64;
inline constexpr bool run_visibility = NEMOCHONK_WAVE13 & 128;
}  // namespace crucible::nemochonk::wave13

#ifndef NEMOCHONK_WAVE14
#define NEMOCHONK_WAVE14 255
#endif
namespace crucible::nemochonk::wave14 {
inline constexpr bool fast_vision_pool = NEMOCHONK_WAVE14 & 1;
inline constexpr bool trim_heap = NEMOCHONK_WAVE14 & 2;
inline constexpr bool fast_boot_pack = NEMOCHONK_WAVE14 & 4;
inline constexpr bool sparse_rescore = NEMOCHONK_WAVE14 & 8;
inline constexpr bool causal_tiles = NEMOCHONK_WAVE14 & 16;
inline constexpr bool parallel_merge = NEMOCHONK_WAVE14 & 32;
inline constexpr bool index_weights = NEMOCHONK_WAVE14 & 64;
inline constexpr bool striped_bins = NEMOCHONK_WAVE14 & 128;
}  // namespace crucible::nemochonk::wave14

#ifndef NEMOCHONK_WAVE15
#define NEMOCHONK_WAVE15 255
#endif
static_assert(NEMOCHONK_WAVE15 >= 0 && NEMOCHONK_WAVE15 <= 255);
namespace crucible::nemochonk::wave15 {
inline constexpr bool early_advice = NEMOCHONK_WAVE15 & 1;
inline constexpr bool compact_codes = NEMOCHONK_WAVE15 & 2;
inline constexpr bool small_outputs = NEMOCHONK_WAVE15 & 4;
inline constexpr bool draft_lds = NEMOCHONK_WAVE15 & 8;
inline constexpr bool full_screen = NEMOCHONK_WAVE15 & 16;
inline constexpr bool sorted_merge = NEMOCHONK_WAVE15 & 32;
inline constexpr bool think_mtp = NEMOCHONK_WAVE15 & 64;
inline constexpr bool defer_taps = NEMOCHONK_WAVE15 & 128;
}  // namespace crucible::nemochonk::wave15

#ifndef NEMOCHONK_WAVE16
#define NEMOCHONK_WAVE16 255
#endif
static_assert(NEMOCHONK_WAVE16 >= 0 && NEMOCHONK_WAVE16 <= 255);
namespace crucible::nemochonk::wave16 {
inline constexpr bool fast_index_100k = NEMOCHONK_WAVE16 & 1;
inline constexpr bool fast_select_100k = NEMOCHONK_WAVE16 & 2;
inline constexpr bool fast_mqa_100k = NEMOCHONK_WAVE16 & 4;
inline constexpr bool prefill_no_128_fallback = NEMOCHONK_WAVE16 & 8;
inline constexpr bool prefill_overlap = NEMOCHONK_WAVE16 & 16;
inline constexpr bool prefill_epilogue_100k = NEMOCHONK_WAVE16 & 32;
inline constexpr bool fast_vision_pool = NEMOCHONK_WAVE16 & 64;
inline constexpr bool fast_boot_stream = NEMOCHONK_WAVE16 & 128;
inline constexpr bool dmtp_seed = NEMOCHONK_WAVE16 & 1;
inline constexpr bool batch_mtp_gate = NEMOCHONK_WAVE16 & 2;
inline constexpr bool ewma_arbiter = NEMOCHONK_WAVE16 & 4;
inline constexpr bool q2_screen = NEMOCHONK_WAVE16 & 8;
inline constexpr bool l4_short8 = NEMOCHONK_WAVE16 & 16;
inline constexpr bool fused_swiglu = NEMOCHONK_WAVE16 & 32;
inline constexpr bool bf16_draft_act = NEMOCHONK_WAVE16 & 64;
inline constexpr bool cu40_waves = NEMOCHONK_WAVE16 & 128;
}  // namespace crucible::nemochonk::wave16

#ifndef NEMOCHONK_WAVE17
#define NEMOCHONK_WAVE17 255
#endif
static_assert(NEMOCHONK_WAVE17 >= 0 && NEMOCHONK_WAVE17 <= 255);
namespace crucible::nemochonk::wave17 {
inline constexpr bool rabitq_head = NEMOCHONK_WAVE17 & 1;
}  // namespace crucible::nemochonk::wave17

#ifndef NEMOCHONK_WAVE18
#define NEMOCHONK_WAVE18 255
#endif
static_assert(NEMOCHONK_WAVE18 >= 0 && NEMOCHONK_WAVE18 <= 255);
namespace crucible::nemochonk::wave18 {
inline constexpr bool load_once = NEMOCHONK_WAVE18 & 1;
inline constexpr bool screen_bound_topp = NEMOCHONK_WAVE18 & 2;
inline constexpr bool draft_sign_shortlist = NEMOCHONK_WAVE18 & 4;
inline constexpr bool dense12_lossless = NEMOCHONK_WAVE18 & 8;
inline constexpr bool long_ctx_arbiter = NEMOCHONK_WAVE18 & 16;
inline constexpr bool select_100k_nt = NEMOCHONK_WAVE18 & 32;
inline constexpr bool heap_align_2m = NEMOCHONK_WAVE18 & 64;
inline constexpr bool verify_plan_v2 = NEMOCHONK_WAVE18 & 128;
}  // namespace crucible::nemochonk::wave18
