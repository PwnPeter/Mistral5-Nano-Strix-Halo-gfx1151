// SPDX-License-Identifier: Apache-2.0
// GPU data structures and external HIP kernel launch API for NemoChonk DFlash 2 drafters.
// All __global__ kernels live in the separate TU dflash2_kernels.hip so nemochonk_backend.o
// kernel register counts and scratch remain bit-identical to stock main.
#pragma once

#include "dflash2_pack.h"
#include "dflash2_spare_row.h"
#include "kernels/gdp.h"
#include "kernels/huffman.h"
#include "kernels/wave7.h"
#include "long_ctx_arbiter.h"
#include "model.h"
#include "tree.h"
#include "verify_plan.h"
#include "../../gfx1151/heap_align.h"
#include "../../switches.h"

#ifdef __HIPCC__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "../../gfx1151/graph.h"
#include "../../gfx1151/hip_checks.h"
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace crucible::nemochonk::dflash2_gpu {

inline constexpr int kWideGdpRows = dflash::kBlockRows;  // 16
inline constexpr int kPrefixTopKChunks = 160;            // 4 WGs/CU across 40 CUs (zero tail imbalance!)
inline constexpr int kTailTopKChunks = 40;               // 1 WG/CU across 40 CUs
inline constexpr int kMaxTopKChunks = kPrefixTopKChunks + kTailTopKChunks;
inline constexpr int kAttnSplits = kDFlashAttnSplits;        // Base split-K partitions (5)
inline constexpr int kAttnMaxSplits = kDFlashAttnMaxSplits;  // Long-window split-K cap (15, adapted from SGLang #58863)
inline constexpr int kPendingTapCap = 64;                // Deferred BF16 tap ring capacity per slot (~1.9 MiB, matches commit_chunk)
inline constexpr size_t kWideGdpWindowFloats =
    size_t(kWideGdpRows) * size_t(kernels::kGdpMatrix) + size_t(kWideGdpRows + 2) * size_t(kernels::kGdpChannels);
inline constexpr size_t kWideGdpSavedBytes = size_t(kGdp) * kWideGdpWindowFloats * sizeof(float);

enum class LinearStorage : uint8_t {
  kBf16 = 0,       // Row-major BF16 (exact GEMV / small projections)
  kQ8G64 = 1,      // Coalesced tile-major Q8_G64: [N/16, K/16, 32_lanes] uint2 + scales [N/16, K/64, 16_lanes]
  kQ4G64 = 2,      // Q4 blocks of 64 outputs by 64 inputs: [N/64, K/64] 2 KB + 64 scales. N rounds up.
  kExl3 = 3,       // EXL3 mul1 Crucible tiles + F16 suh/svh
  kBf16Tiled = 4,  // Coalesced tile-major BF16: [N/16, K/16, 32_lanes] U32x4 (fast WMMA)
};

enum class DFlashHeadMode : uint8_t {
  kFusedQ4Full = 0,        // Zero-copy coalesced 262K Q4 Screen + fused wave-32 register TopK
  kFusedQ4Band64 = 1,      // 64K prefix + 1-per-32 tail-prior Q4 Screen + fused TopK
  kFusedQ4Band32 = 2,      // 32K prefix + 1-per-32 tail-prior Q4 Screen + fused TopK
  kFusedQ4Band64Only = 3,  // 64K prefix only (no tail-prior)
  kFusedQ4Band32Only = 4,  // 32K prefix only (no tail-prior)
  kQ8Readout = 5,          // Full target Q8/Q6 Readout + TopK32
  kFusedQ2Full = 6,        // Wave 16: 2-bit Lloyd-Max 262K Q2 Screen (226 MB) + 32-row exact native BF16 rescore!
};

struct NativeHeadRef {
  const uint32_t* words = nullptr;
  const kernels::huffman::Row* index = nullptr;
  const uint32_t* table = nullptr;
  unsigned word_count = 0;
  unsigned rows = 0;
  unsigned escape_bits = 0;
  bool Valid() const noexcept { return words != nullptr && index != nullptr && table != nullptr && rows > 0; }
};

struct GpuLinearRef {
  LinearStorage storage = LinearStorage::kBf16;
  int in_dim = 0;
  int out_dim = 0;
  int exl3_k = 0;
  const void* data = nullptr;        // BF16 weights, tiled Q8/Q4/BF16 codes, or EXL3 Crucible tiles
  const uint16_t* scales = nullptr;  // G64 BF16 scales (Q4/Q8) or EXL3 suh (F16)
  const uint16_t* svh = nullptr;     // EXL3 svh (F16)
};

struct GpuLayerRef {
  const uint16_t* input_norm = nullptr;      // BF16 [hidden]
  const uint16_t* post_attn_norm = nullptr;  // BF16 [hidden]
  const uint16_t* q_norm = nullptr;          // BF16 [head_dim]
  const uint16_t* k_norm = nullptr;          // BF16 [head_dim]
  const uint16_t* attn_conv_base = nullptr;  // BF16 [2, conv_taps, hidden]
  const uint16_t* mlp_conv_base = nullptr;   // BF16 [2, conv_taps, hidden]
  GpuLinearRef attn_conv_proj{};
  GpuLinearRef mlp_conv_proj{};
  bool fused_qkv = false;
  GpuLinearRef qkv_proj{};  // [Q + 2*KV, hidden] when fused_qkv
  GpuLinearRef kv_proj{};   // Zero-copy [2*KV, hidden] view into qkv_proj (tile offset Q/16)
  GpuLinearRef q_proj{};    // Unfused (EXL3)
  GpuLinearRef k_proj{};
  GpuLinearRef v_proj{};
  GpuLinearRef o_proj{};
  bool fused_gate_up = false;
  bool gate_up_interleaved = false;
  GpuLinearRef gate_up_proj{};  // [2*I, hidden] (interleaved [gate32, up32] blocks when gate_up_interleaved)
  GpuLinearRef gate_proj{};     // Unfused (EXL3)
  GpuLinearRef up_proj{};
  GpuLinearRef down_proj{};
};

struct GpuWeightsRef {
  NemoDFlashGeometry geom{};
  GpuLinearRef fc{};
  const uint16_t* hidden_norm = nullptr;  // BF16 [hidden]
  const uint16_t* norm = nullptr;         // BF16 [hidden]
  GpuLinearRef sel_hidden_proj{};
  const uint16_t* sel_pred = nullptr;     // BF16 [vocab, rank]
  const uint16_t* sel_succ = nullptr;     // BF16 [vocab, rank]
  std::array<GpuLayerRef, kDFlashMaxLayers> layers{};
};

struct GpuKvSlotRef {
  std::array<uint16_t*, kDFlashMaxLayers> k_ring = {};
  std::array<uint16_t*, kDFlashMaxLayers> v_ring = {};
  std::array<int, kDFlashMaxLayers> layer_valid = {};
  int end = 0;
  int valid = 0;

  int RowsAtLayer(const NemoDFlashGeometry& g, int layer, int pos) const noexcept {
    if (end != pos || layer < 0 || layer >= g.layers) return 0;
    return std::min(layer_valid[size_t(layer)], g.LayerWindow(layer));
  }
};

struct AdaptiveVerifyCurve {
  bool enabled = false;
  int min_d = 2;              // Minimum drafted tokens (verify width M >= min_d + 1)
  float draft_ms = 2.5f;      // Expected draft + commit overhead per round (ms)
  float verify_ms[17] = {};   // Measured target verify latency (ms) for M = 1..16
  float temp_scale = 1.0f;    // Softmax inverse-temperature calibration when T == 0
};

struct BatchSlotDesc {
  int anchor_token = 0;
  int pos = 0;
  int max_d = 0;
  int dmtp_mode = 0;  // 0=off, 1=seed, 2=tree, 3=inject
  double temperature = 0.0;
  uint64_t seed = 0;
  int ctx_rows[kDFlashMaxLayers] = {};
  const uint16_t* k_ring[kDFlashMaxLayers] = {};
  const uint16_t* v_ring[kDFlashMaxLayers] = {};
  const float* prior = nullptr;
  const int* t1_mtp_dev = nullptr;
  const float* t1_mtp_prob_dev = nullptr;
};

struct GpuTreePlanParams {
  int anchor = 0;
  int max_nodes = 15;
  int root_branch = 4;
  int deep_branch = 2;
  float min_prob = 0.03f;
  double temperature = 0.0;
  uint64_t seed = 0;
  int pos = 0;
  bool couple_noise = true;
  int dmtp_mode = 0;
  const int* t1_mtp_dev = nullptr;
  const float* t1_mtp_prob_dev = nullptr;
  AdaptiveVerifyCurve curve{};
};

struct SingleStepArgs {
  BatchSlotDesc slot{};
  GpuTreePlanParams tree{};
  AdaptiveVerifyCurve curve{};
};

struct GpuWorkspaceRef {
  uint16_t* taps_bf16 = nullptr;      // [max_tap_rows, feature_width] BF16
  int max_tap_rows = 0;
  float* commit_feats = nullptr;      // [commit_chunk, feature_width] FP32
  float* commit_ctx = nullptr;        // [commit_chunk, hidden] FP32
  float* commit_kv = nullptr;         // [commit_chunk, 2 * max_kv_dim] FP32
  int commit_chunk = 64;

  // Block draft buffers (sized for max_draft_rows = kMaxSlots * block_size = 128)
  int max_draft_rows = 0;
  float* residual = nullptr;          // [max_draft_rows, hidden]
  float* h = nullptr;                 // [max_draft_rows, hidden]
  float* y = nullptr;                 // [max_draft_rows, hidden]
  float* m = nullptr;                 // [max_draft_rows, hidden]
  float* draft_out = nullptr;         // [max_draft_rows, hidden] (contiguous P rows per active slot)
  uint16_t* draft_out_bf16 = nullptr; // [max_draft_rows, hidden] BF16 for fused WMMA screen head
  float* conv_proj = nullptr;         // [max_draft_rows, max_conv_proj]
  float* mlp_conv_proj = nullptr;     // [max_draft_rows, max_conv_proj]
  float* qkv = nullptr;               // [max_draft_rows, max_q_dim + 2 * max_kv_dim]
  float* att = nullptr;               // [max_draft_rows, max_q_dim]
  float* attn_partial_out = nullptr;  // [max_draft_rows, q_heads, kAttnMaxSplits, head_dim]
  float* attn_partial_ml = nullptr;   // [max_draft_rows, q_heads, kAttnMaxSplits, 2]
  float* gate_up = nullptr;           // [max_draft_rows, 2 * max_intermediate]
  float* gate = nullptr;              // [max_draft_rows, max_intermediate]
  float* q4_split_buf = nullptr;      // [kMaxSplitK, 16, max(D, NC)] L2-resident 40-CU exact-wave scratch
  size_t q4_split_buf_elems = 0;

  // EXL3 input transform scratch: [max(commit_chunk, max_draft_rows), max_in_dim] F16
  uint16_t* exl3_xh = nullptr;
  size_t exl3_xh_elems = 0;

  // Selector buffers (sized for max_draft_rows proposal rows)
  float* logits = nullptr;            // [16, vocab] FP32 (ONLY allocated for exact or Q8 readout!)
  int* topk_tmp_ids = nullptr;        // [max_draft_rows, kMaxTopKChunks, 32]
  float* topk_tmp_vals = nullptr;     // [max_draft_rows, kMaxTopKChunks, 32]
  int* cand_ids = nullptr;            // [max_draft_rows, 32]
  float* unary = nullptr;             // [max_draft_rows, 32]
  float* hproj = nullptr;             // [max_draft_rows, 256]
  DraftLinearOut* sel_linear_out = nullptr;  // [kMaxSlots]
  void* sel_tree_out = nullptr;              // sizeof(dflash::TreeWindow<16, 15>)
  SingleStepArgs* step_args = nullptr;       // [1] device-side dynamic args for HIP Graph replay
  BatchSlotDesc* batch_descs = nullptr;      // [kMaxSlots] device-side batch slot descriptors
  int* pack_bad = nullptr;                   // [1] for load-time G64 packing check
  int* gather_idx = nullptr;                 // [16] device indices for tree-path tap gather
};

// ---- External HIP kernel launch entrypoints (defined in dflash2_kernels.hip) ------------------

void LaunchPackG64Tiled(const uint16_t* src_bf16, uint8_t* dst_codes, uint16_t* dst_scales, int out_dim, int in_dim,
                        bool four_bit, int* bad_flag, void* stream);

void LaunchPackBf16Tiled(const uint16_t* src_bf16, uint16_t* dst_tiled, int out_dim, int in_dim, void* stream);

void LaunchPackQ2G64FromBf16(const uint16_t* src_bf16, int row_offset, int num_rows, int width, uint32_t* dst_codes,
                             uint16_t* dst_scales, void* stream);

void LaunchPackQ2G64FromQ4(const uint8_t* q4_codes, const uint16_t* q4_scales, int vocab, int width,
                           uint32_t* dst_codes, uint16_t* dst_scales, void* stream);

void LaunchFusedQ2ScreenTopK(const uint32_t* q2_codes, const uint16_t* q2_scales, int vocab, int width,
                             const float* x_fp32, const uint16_t* x_bf16, int rows, int top_k, float output_multiplier,
                             float softcap, const NativeHeadRef* native_head, const uint16_t* bf16_head, int* tmp_ids,
                             float* tmp_vals, int* cand_ids, float* unary, void* stream);

void LaunchLinear(const GpuLinearRef& lin, const float* x, int rows, float* out, int out_stride,
                  uint16_t* exl3_xh, size_t exl3_xh_elems, bool force_exact, void* stream);

// Zero-copy coalesced Q4 ScreenHead + fused wave-32 TopK-32 (0 full-vocab DRAM logit writes!).
// Supports full 262K, 64K/32K prefix, and optional 1-per-32 tail-prior screening from anchor logits.
void LaunchFusedQ4ScreenTopK(const uint8_t* codes, const uint16_t* scales, int vocab, int width,
                             const float* x_fp32, uint16_t* x_bf16_scratch, int rows, int top_k,
                             float output_multiplier, float softcap, DFlashHeadMode head_mode,
                             const BatchSlotDesc* descs_dev, int num_slots, int proposals_per_slot,
                             int* tmp_ids, float* tmp_vals, int* cand_ids, float* unary, void* stream);

void LaunchScaleSoftcapLogits(float* logits, int rows, int vocab, float output_multiplier, float softcap,
                              void* stream);

void LaunchScatterTap(const float* src_fp32, uint16_t* dst_taps_bf16, int rows, int width, int num_taps, int tap_slot,
                      int dst_row_offset, void* stream);

void LaunchGatherTapsBf16ToFp32(const uint16_t* src_taps_bf16, int src_row_offset, const int* row_indices,
                                float* dst_fp32, int count, int feat_width, void* stream);

void LaunchCommitContext(const GpuWeightsRef& w, const uint16_t* taps_bf16, int first_row, int count, int pos0,
                         GpuKvSlotRef& slot, const GpuWorkspaceRef& ws, bool force_exact, void* stream);

void LaunchCommitContextFp32(const GpuWeightsRef& w, const float* feats_fp32, int count, int pos0, GpuKvSlotRef& slot,
                             const GpuWorkspaceRef& ws, bool force_exact, void* stream);

// Single-slot wrapper (convenience for unit tests / exact path).
void LaunchDraftBlock(const GpuWeightsRef& w, const GpuKvSlotRef& slot, const uint16_t* target_embedding,
                      int anchor_token, int pos, const GpuWorkspaceRef& ws, bool force_exact, void* stream);

// Batched multi-slot DraftBlock (num_slots in 1..8; also used by C=1 HIP Graph with descs_dev = &step_args->slot!).
// active_q_rows in (0, block_size) activates Wave 16 L4 16->8 truncation while preserving full 16-row self-KV.
void LaunchDraftBlockBatch(const GpuWeightsRef& w, const BatchSlotDesc* descs_dev, int num_slots,
                           const uint16_t* target_embedding, const GpuWorkspaceRef& ws, bool force_exact,
                           void* stream, int active_q_rows = 0);

void LaunchTopK32(const float* logits, int rows, int vocab, int k, int* tmp_ids, float* tmp_vals, int* cand_ids,
                  float* unary, void* stream);

void LaunchLinearWalk(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                      int proposals, int anchor, double temperature, uint64_t seed, int pos,
                      const AdaptiveVerifyCurve& curve, DraftLinearOut* out_dev, void* stream, int dmtp_mode = 0,
                      const int* t1_mtp_dev = nullptr, const float* t1_mtp_prob_dev = nullptr, int row_offset = 0);

void LaunchLinearWalkBatch(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                           const BatchSlotDesc* descs_dev, int num_slots, const AdaptiveVerifyCurve& curve,
                           DraftLinearOut* out_dev, void* stream, bool ragged_batch = false);

void LaunchLinearWalkStep(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                          const SingleStepArgs* args_dev, DraftLinearOut* out_dev, void* stream, int row_offset = 0);

void LaunchPlanTree(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                    const GpuTreePlanParams& params, void* out_tree_window_dev, void* stream);

void LaunchPlanTreeStep(const GpuWeightsRef& w, const float* hproj, const int* cand_ids, const float* unary,
                        const SingleStepArgs* args_dev, void* out_tree_window_dev, void* stream);

// Wide-verify (m in 9..16) target helpers (isolated from stock Nemochonk kernels).
void LaunchWideGdpScan(int rows, kernels::GdpWeights weights, kernels::GdpRows io, float* live_base,
                       float* wide_saved_base, int layer, DFlashTreeFork fork, void* stream);

void LaunchWideGdpAccept(float* live_base, const float* wide_saved_base, int last, DFlashTreeFork fork, void* stream);

void LaunchTreeIds16(int* ids, int count, int pos, int m, DFlashTreeFork fork, void* stream);

void LaunchMaskSiblings16(float* scores, int context, int pos, int row_offset, int q_batch, DFlashTreeFork fork,
                          void* stream);

// ---- Device memory RAII manager (compiled only under __HIPCC__) -------------------------------
#ifdef __HIPCC__

inline void CheckHip(hipError_t err, const char* what) {
  CheckHipDevice(err, "nemochonk dflash2 HIP error", what);
}

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;

  DevBuf() = default;
  ~DevBuf() { Reset(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      Reset();
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }

  void Alloc(size_t n) {
    Reset();
    if (n == 0) return;
    const size_t alloc_n = kWave18HeapAlign2M ? crucible::DeviceHeapBytes(n) : n;
    CheckHip(hipMalloc(&ptr, alloc_n), "hipMalloc");
    bytes = n;
  }
  void Zero() {
    if (ptr && bytes) CheckHip(hipMemsetAsync(ptr, 0, bytes, nullptr), "hipMemsetAsync");
  }
  void Upload(const void* src, size_t n) {
    if (n > bytes) Alloc(n);
    if (n > 0) CheckHip(hipMemcpy(ptr, src, n, hipMemcpyHostToDevice), "hipMemcpy H2D");
  }
  void Reset() noexcept {
    if (ptr) {
      HIP_OK_CLEANUP(hipFree(ptr));
      ptr = nullptr;
      bytes = 0;
    }
  }
  template <class T>
  T* As() const noexcept {
    return reinterpret_cast<T*>(ptr);
  }
};

struct OwnedGpuLinear {
  DevBuf data;
  DevBuf scales;
  DevBuf svh;
  GpuLinearRef ref{};
};

struct OwnedGpuLayer {
  DevBuf input_norm, post_attn_norm, q_norm, k_norm, attn_conv_base, mlp_conv_base;
  OwnedGpuLinear attn_conv_proj, mlp_conv_proj;
  OwnedGpuLinear qkv_proj, q_proj, k_proj, v_proj, o_proj;
  OwnedGpuLinear gate_up_proj, gate_proj, up_proj, down_proj;
};

struct OwnedGpuSlot {
  DevBuf k_arena;
  DevBuf v_arena;
  DevBuf pending_taps;  // [kPendingTapCap, feature_width] BF16 when hybrid arbiter is enabled
  int pending_pos0 = 0;
  int pending_count = 0;
  bool stale = false;   // Set when C>=2 native DecodeBatch advances slot without DFlash taps
  DFlashHybridArbiter arbiter{};
  NemoDraftHistory width_history{};
  NemoDFlashCalibration ragged_cal{};
  GpuKvSlotRef ref{};

  void Init(const NemoDFlashGeometry& g, bool alloc_pending = false) {
    size_t total_elems = 0;
    std::array<size_t, kDFlashMaxLayers> offs = {};
    for (int l = 0; l < g.layers; ++l) {
      offs[size_t(l)] = total_elems;
      total_elems += size_t(g.LayerWindow(l)) * size_t(g.KvDim());
    }
    k_arena.Alloc(total_elems * sizeof(uint16_t));
    v_arena.Alloc(total_elems * sizeof(uint16_t));
    if (alloc_pending) {
      pending_taps.Alloc(size_t(kPendingTapCap) * size_t(g.FeatureWidth()) * sizeof(uint16_t));
    }
    for (int l = 0; l < g.layers; ++l) {
      ref.k_ring[size_t(l)] = k_arena.As<uint16_t>() + offs[size_t(l)];
      ref.v_ring[size_t(l)] = v_arena.As<uint16_t>() + offs[size_t(l)];
    }
    Reset();
  }

  void Reset() noexcept {
    ref.layer_valid.fill(0);
    ref.end = 0;
    ref.valid = 0;
    pending_pos0 = 0;
    pending_count = 0;
    stale = false;
    arbiter.Reset();
    width_history.Reset();
    ragged_cal.Reset();
  }
};

inline bool ParseDraftChainOption(const char* raw, const char* key, std::string& val_out) {
  if (!raw || !raw[0]) return false;
  const size_t klen = std::strlen(key);
  const char* p = raw;
  while (*p) {
    while (*p == ',' || *p == ' ') ++p;
    if (!*p) break;
    const char* end = p;
    while (*end && *end != ',') ++end;
    const size_t tlen = size_t(end - p);
    if (tlen > klen + 1 && std::strncmp(p, key, klen) == 0 && p[klen] == '=') {
      val_out.assign(p + klen + 1, tlen - klen - 1);
      return true;
    }
    p = end;
  }
  return false;
}

inline LinearStorage ResolveDFlashBitsMode(bool exact) {
  if (exact) return LinearStorage::kBf16;
  std::string val;
  if (!ParseDraftChainOption(crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN"), "bits", val) || val.empty()) {
    return LinearStorage::kQ4G64;
  }
  if (val == "4" || val == "q4") return LinearStorage::kQ4G64;
  if (val == "8" || val == "q8") return LinearStorage::kQ8G64;
  if (val == "16" || val == "bf16") return LinearStorage::kBf16Tiled;
  throw std::invalid_argument("nemochonk dflash2: CRUCIBLE_DRAFT_CHAIN bits must be 4, 8, or bf16, got " + val);
}

inline DFlashHeadMode ResolveDFlashHeadMode() {
  const char* env = crucible::SwitchText("CRUCIBLE_DRAFT_HEAD");
  if (!env || !env[0]) {
    if (wave16::q2_screen) return DFlashHeadMode::kFusedQ2Full;
    return wave15::full_screen ? DFlashHeadMode::kFusedQ4Full : DFlashHeadMode::kFusedQ4Band64;
  }
  if (std::strcmp(env, "q2") == 0 || std::strcmp(env, "q2_full") == 0) return DFlashHeadMode::kFusedQ2Full;
  if (std::strcmp(env, "band64") == 0) return DFlashHeadMode::kFusedQ4Band64;
  if (std::strcmp(env, "q4") == 0 || std::strcmp(env, "full") == 0 || std::strcmp(env, "screen") == 0) {
    return DFlashHeadMode::kFusedQ4Full;
  }
  if (std::strcmp(env, "band32") == 0) return DFlashHeadMode::kFusedQ4Band32;
  if (std::strcmp(env, "band64_only") == 0) return DFlashHeadMode::kFusedQ4Band64Only;
  if (std::strcmp(env, "band32_only") == 0) return DFlashHeadMode::kFusedQ4Band32Only;
  if (std::strcmp(env, "q8") == 0 || std::strcmp(env, "readout") == 0) return DFlashHeadMode::kQ8Readout;
  throw std::invalid_argument(
      std::string("nemochonk dflash2: CRUCIBLE_DRAFT_HEAD must be q2, full, q4, band64, band32, band64_only, band32_only, or q8, got ") +
      env);
}

inline int ResolveDFlashDmtpMode(bool exact, bool tree) {
  if (exact || !wave16::dmtp_seed) return 0;
  std::string val;
  if (!ParseDraftChainOption(crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN"), "dmtp", val) || val.empty() || val == "auto") {
    return tree ? 2 : 1;
  }
  if (val == "0" || val == "off" || val == "false") return 0;
  if (val == "1" || val == "seed") return 1;
  if (val == "2" || val == "tree") return 2;
  if (val == "3" || val == "inject") return 3;
  throw std::invalid_argument("nemochonk dflash2: CRUCIBLE_DRAFT_CHAIN dmtp must be off|seed|tree|inject, got " + val);
}

inline int ResolveDFlashBatchMtpMin(bool exact) {
  if (exact || !wave16::batch_mtp_gate) return 0;
  std::string val;
  if (!ParseDraftChainOption(crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN"), "batch_mtp_min", val) || val.empty()) return 2;
  if (val == "0" || val == "off" || val == "false") return 0;
  const int n = std::atoi(val.c_str());
  if (n < 2 || n > kMaxSlots) throw std::invalid_argument("nemochonk dflash2: batch_mtp_min must be 0 or 2..16, got " + val);
  return n;
}

inline bool ResolveDFlashEwmaArbiter(bool exact) {
  if (exact || !wave16::ewma_arbiter) return false;
  std::string val;
  if (!ParseDraftChainOption(crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN"), "ewma_arbiter", val) || val.empty()) return true;
  if (val == "1" || val == "on" || val == "true") return true;
  if (val == "0" || val == "off" || val == "false") return false;
  throw std::invalid_argument("nemochonk dflash2: ewma_arbiter must be 0 or 1, got " + val);
}

inline bool ResolveDFlashGraphEnabled(bool exact, DFlashHeadMode head_mode) {
  if (exact || head_mode == DFlashHeadMode::kQ8Readout) return false;
  std::string val;
  if (!ParseDraftChainOption(crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN"), "graph", val) || val.empty()) return true;
  if (val == "1" || val == "on" || val == "true") return true;
  if (val == "0" || val == "off" || val == "false") return false;
  throw std::invalid_argument("nemochonk dflash2: CRUCIBLE_DRAFT_CHAIN graph must be 0 or 1, got " + val);
}

inline bool ResolveDFlashRaggedEnabled(bool exact) {
  if (exact) return false;
  std::string val;
  if (!ParseDraftChainOption(crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN"), "ragged", val) || val.empty()) return true;
  if (val == "1" || val == "on" || val == "true") return true;
  if (val == "0" || val == "off" || val == "false") return false;
  throw std::invalid_argument("nemochonk dflash2: CRUCIBLE_DRAFT_CHAIN ragged must be 0 or 1, got " + val);
}

inline bool ResolveDFlashHybridEnabled(bool exact) {
  if (exact || !wave15::think_mtp) return false;
  std::string val;
  if (!ParseDraftChainOption(crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN"), "hybrid", val) || val.empty()) return true;
  if (val == "1" || val == "on" || val == "true") return true;
  if (val == "0" || val == "off" || val == "false") return false;
  throw std::invalid_argument("nemochonk dflash2: CRUCIBLE_DRAFT_CHAIN hybrid must be 0 or 1, got " + val);
}

inline AdaptiveVerifyCurve ResolveAdaptiveCurve(int route_k, bool exact, float est_draft_ms = 4.4f, bool native = false) {
  AdaptiveVerifyCurve c{};
  if (exact) return c;
  const char* raw = crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN");
  std::string val;
  if (ParseDraftChainOption(raw, "adaptive", val) && !val.empty()) {
    if (val == "0" || val == "off" || val == "false") return c;
    if (val != "1" && val != "on" && val != "true") {
      throw std::invalid_argument("nemochonk dflash2: CRUCIBLE_DRAFT_CHAIN adaptive must be 0 or 1, got " + val);
    }
  }
  c.enabled = true;
  c.min_d = 2;
  c.temp_scale = 1.0f;
  // Measured Radeon 8060S full-k54 t_verify(m) curves (ms) for stock (k=10) and -prime (k=14),
  // capturing the sharp +12.3 ms (k=10) / +13.9 ms (k=14) cliff at M=9 (wide verify + 16-row MoE + Q8 readout).
  const bool prime = route_k > 10;
  c.draft_ms = std::max(0.5f, est_draft_ms);
  static constexpr float kVerifyK10[17] = {
      0.0f,  16.60f, 18.53f, 20.40f, 22.52f, 24.02f, 25.86f, 27.65f, 29.15f,
      41.46f, 42.96f, 44.30f, 45.60f, 46.95f, 48.30f, 49.65f, 51.04f};
  static constexpr float kVerifyK14[17] = {
      0.0f,  18.07f, 20.88f, 23.06f, 25.46f, 28.73f, 31.07f, 33.62f, 35.51f,
      49.43f, 51.47f, 53.30f, 55.07f, 56.85f, 58.63f, 60.41f, 62.20f};
  const float* src = prime ? kVerifyK14 : kVerifyK10;
  for (int m = 1; m <= 16; ++m) c.verify_ms[m] = src[m];
  // Wave 15: calibrated gfx1151 native Strands verify curve capturing exact DecodeWidth<1..6,8,10..16>
  // tiers and the M=9 wide-verify cliff (gdp_mapped_verify + AttendIndexed -> WideGdpScan + Scores).
  if (native) {
    if constexpr (wave16::ewma_arbiter) {
      static constexpr float kVerifyNative[17] = {
          0.0f,  22.80f, 24.40f, 26.00f, 27.60f, 29.30f, 30.90f, 33.80f, 35.20f,
          44.80f, 46.50f, 48.20f, 50.00f, 51.80f, 53.60f, 55.40f, 57.20f};
      for (int m = 1; m <= 16; ++m) c.verify_ms[m] = kVerifyNative[m];
    } else {
      for (int m = 1; m <= 16; ++m) c.verify_ms[m] = 23.3f + 1.5f * float(m - 1) + (m > 8 ? 2.0f : 0.0f);
    }
  }
  if (ParseDraftChainOption(raw, "tscale", val) && !val.empty()) {
    c.temp_scale = std::max(0.05f, std::strtof(val.c_str(), nullptr));
  }
  if (ParseDraftChainOption(raw, "min_d", val) && !val.empty()) {
    c.min_d = std::clamp(std::atoi(val.c_str()), 1, dflash::kBlockRows - 1);
  }
  const char* curve_key = (prime && ParseDraftChainOption(raw, "curve14", val) && !val.empty()) ? "curve14" : "curve";
  if (ParseDraftChainOption(raw, curve_key, val) && !val.empty()) {
    // Format: draft_ms:v1:v2:...:v16
    std::vector<float> vals;
    const char* p = val.c_str();
    while (*p) {
      char* end = nullptr;
      float v = std::strtof(p, &end);
      if (end == p) break;
      vals.push_back(v);
      p = end;
      while (*p == ':' || *p == ';' || *p == ' ') ++p;
    }
    if (vals.size() == 17) {
      c.draft_ms = std::max(0.1f, vals[0]);
      for (int m = 1; m <= 16; ++m) c.verify_ms[m] = std::max(0.1f, vals[size_t(m)]);
    }
  }
  return c;
}

class GpuRuntime {
 public:
  ~GpuRuntime() { DestroyGraphs(); }

  void Init(const NemoDFlashHostWeights& hw, int max_tap_rows, bool exact, bool tree,
            bool allocate_wide_gdp_saved = true) {
    DestroyGraphs();
    geom_ = hw.geom;
    exact_ = exact;
    tree_ = tree;
    head_mode_ = ResolveDFlashHeadMode();
    graph_enabled_ = ResolveDFlashGraphEnabled(exact, head_mode_);
    hybrid_enabled_ = ResolveDFlashHybridEnabled(exact);
    dmtp_mode_ = ResolveDFlashDmtpMode(exact, tree);
    batch_mtp_min_ = ResolveDFlashBatchMtpMin(exact);
    ewma_arbiter_ = ResolveDFlashEwmaArbiter(exact);
    ragged_enabled_ = ResolveDFlashRaggedEnabled(exact);
    long_ctx_mtp_min_ = ResolveLongCtxMtpMin(exact, crucible::SwitchText("CRUCIBLE_DRAFT_CHAIN"));
    const LinearStorage dense_mode = ResolveDFlashBitsMode(exact);

    pack_bad_.Alloc(sizeof(int));
    pack_bad_.Zero();
    bool packed_g64 = false, packed_bf16_tiled = false;
    const size_t max_stage_elems = std::max<size_t>({
        size_t(geom_.hidden) * size_t(geom_.FeatureWidth()),
        size_t(geom_.hidden) * size_t(geom_.QDim() + 2 * geom_.KvDim()),
        size_t(geom_.hidden) * size_t(2 * geom_.intermediate),
        size_t(geom_.hidden) * size_t(geom_.ConvProjOut()),
    });
    DevBuf stage_bf16;
    if (!exact && dense_mode != LinearStorage::kBf16 && max_stage_elems > 0)
      stage_bf16.Alloc(max_stage_elems * sizeof(uint16_t));
    std::vector<uint16_t> host_bf16_scratch, gate_up_interleaved_buf;

    auto upload_bf16_vec = [](DevBuf& dst, const std::vector<float>& src) {
      std::vector<uint16_t> b(src.size());
      for (size_t i = 0; i < src.size(); ++i) b[i] = NemoDFlashF32ToBf16(src[i]);
      dst.Upload(b.data(), b.size() * sizeof(uint16_t));
    };
    auto finish_staged = [&](OwnedGpuLinear& dst, int in_dim, int out_dim, size_t elems) {
      if (dense_mode == LinearStorage::kBf16Tiled) {
        dst.data.Alloc(elems * sizeof(uint16_t));
        LaunchPackBf16Tiled(stage_bf16.As<uint16_t>(), dst.data.As<uint16_t>(), out_dim, in_dim, nullptr);
        dst.ref.storage = LinearStorage::kBf16Tiled;
        dst.ref.data = dst.data.ptr;
        packed_bf16_tiled = true;
        return;
      }
      const bool four = (dense_mode == LinearStorage::kQ4G64);
      const size_t stored = four ? size_t((out_dim + 63) & ~63) * size_t(in_dim) : elems;
      dst.data.Alloc(four ? stored / 2 : stored);
      dst.scales.Alloc((stored / 64) * sizeof(uint16_t));
      LaunchPackG64Tiled(stage_bf16.As<uint16_t>(), dst.data.As<uint8_t>(), dst.scales.As<uint16_t>(), out_dim,
                         in_dim, four, pack_bad_.As<int>(), nullptr);
      packed_g64 = true;
      dst.ref.storage = dense_mode;
      dst.ref.data = dst.data.ptr;
      dst.ref.scales = dst.scales.As<uint16_t>();
    };
    auto upload_dense_bf16 = [&](OwnedGpuLinear& dst, int in_dim, int out_dim, const uint16_t* bf16, bool quant_body) {
      dst.ref = {.in_dim = in_dim, .out_dim = out_dim};
      const size_t elems = size_t(out_dim) * size_t(in_dim);
      if (!quant_body || exact || (in_dim % 64) != 0 || (out_dim % 16) != 0 || dense_mode == LinearStorage::kBf16) {
        dst.ref.storage = LinearStorage::kBf16;
        dst.data.Upload(bf16, elems * sizeof(uint16_t));
        dst.ref.data = dst.data.ptr;
        return;
      }
      stage_bf16.Upload(bf16, elems * sizeof(uint16_t));
      finish_staged(dst, in_dim, out_dim, elems);
    };
    auto upload_slices = [&](OwnedGpuLinear& dst, int in_dim, int out_dim,
                             std::initializer_list<const NemoDFlashHostLinear*> slices) {
      dst.ref = {.in_dim = in_dim, .out_dim = out_dim};
      const size_t elems = size_t(out_dim) * size_t(in_dim);
      const bool tile = !exact && (in_dim % 64) == 0 && (out_dim % 16) == 0 && dense_mode != LinearStorage::kBf16;
      DevBuf* tgt = tile ? &stage_bf16 : &dst.data;
      if (tgt->bytes < elems * sizeof(uint16_t)) tgt->Alloc(elems * sizeof(uint16_t));
      size_t off = 0;
      for (const NemoDFlashHostLinear* s : slices) {
        const size_t n = size_t(s->out_dim) * size_t(s->in_dim);
        if (n > 0) CheckHip(hipMemcpy(tgt->As<uint16_t>() + off, NemoDFlashLinearBf16Ptr(*s, host_bf16_scratch),
                                      n * sizeof(uint16_t), hipMemcpyHostToDevice), "hipMemcpy H2D slice");
        off += n;
      }
      if (tile) finish_staged(dst, in_dim, out_dim, elems);
      else { dst.ref.storage = LinearStorage::kBf16; dst.ref.data = dst.data.ptr; }
    };
    auto upload_linear = [&](OwnedGpuLinear& dst, const NemoDFlashHostLinear& src, bool quant_body) {
      if (src.IsExl3()) {
        dst.ref = {.storage = LinearStorage::kExl3, .in_dim = src.in_dim, .out_dim = src.out_dim, .exl3_k = src.k};
        dst.data.Upload(src.tiles.data(), src.tiles.size() * sizeof(uint32_t));
        dst.scales.Upload(src.suh.data(), src.suh.size() * sizeof(uint16_t));
        dst.svh.Upload(src.svh.data(), src.svh.size() * sizeof(uint16_t));
        dst.ref.data = dst.data.ptr;
        dst.ref.scales = dst.scales.As<uint16_t>();
        dst.ref.svh = dst.svh.As<uint16_t>();
        return;
      }
      upload_dense_bf16(dst, src.in_dim, src.out_dim, NemoDFlashLinearBf16Ptr(src, host_bf16_scratch), quant_body);
    };

    auto make_sub_row_view = [](const GpuLinearRef& parent, int row_offset, int out_rows) -> GpuLinearRef {
      GpuLinearRef v = parent;
      v.out_dim = out_rows;
      const size_t in_d = size_t(parent.in_dim);
      if (parent.storage == LinearStorage::kBf16) {
        v.data = reinterpret_cast<const uint16_t*>(parent.data) + size_t(row_offset) * in_d;
      } else if (parent.storage == LinearStorage::kBf16Tiled) {
        v.data = reinterpret_cast<const uint16_t*>(parent.data) + size_t(row_offset / 16) * (in_d / 16) * 256u;
      } else if (parent.storage == LinearStorage::kQ4G64) {
        v.data = reinterpret_cast<const uint8_t*>(parent.data) + size_t(row_offset / 64) * (in_d / 64) * 2048u;
        v.scales = parent.scales + size_t(row_offset / 64) * (in_d / 64) * 64u;
      } else if (parent.storage == LinearStorage::kQ8G64) {
        v.data = reinterpret_cast<const uint8_t*>(parent.data) + size_t(row_offset / 16) * (in_d / 16) * 32u * 8u;
        v.scales = parent.scales + size_t(row_offset / 16) * (in_d / 64) * 16u;
      }
      return v;
    };

    upload_linear(fc_, hw.fc, /*quantize_body=*/true);
    upload_bf16_vec(hidden_norm_, hw.hidden_norm);
    upload_bf16_vec(norm_, hw.norm);
    upload_linear(sel_hidden_proj_, hw.sel_hidden_proj, /*quantize_body=*/false);
    sel_pred_.Upload(hw.sel_pred.data(), hw.sel_pred.size() * sizeof(uint16_t));
    sel_succ_.Upload(hw.sel_succ.data(), hw.sel_succ.size() * sizeof(uint16_t));

    wref_ = {.geom = geom_, .fc = fc_.ref, .hidden_norm = hidden_norm_.As<uint16_t>(), .norm = norm_.As<uint16_t>(),
             .sel_hidden_proj = sel_hidden_proj_.ref, .sel_pred = sel_pred_.As<uint16_t>(),
             .sel_succ = sel_succ_.As<uint16_t>()};

    layers_.resize(size_t(geom_.layers));
    for (int l = 0; l < geom_.layers; ++l) {
      const auto& src = hw.layers[size_t(l)];
      auto& dst = layers_[size_t(l)];
      upload_bf16_vec(dst.input_norm, src.input_norm);
      upload_bf16_vec(dst.post_attn_norm, src.post_attn_norm);
      upload_bf16_vec(dst.q_norm, src.q_norm);
      upload_bf16_vec(dst.k_norm, src.k_norm);
      dst.attn_conv_base.Upload(src.attn_conv_base.data(), src.attn_conv_base.size() * sizeof(uint16_t));
      dst.mlp_conv_base.Upload(src.mlp_conv_base.data(), src.mlp_conv_base.size() * sizeof(uint16_t));
      upload_linear(dst.attn_conv_proj, src.attn_conv_proj, true);
      upload_linear(dst.mlp_conv_proj, src.mlp_conv_proj, true);

      auto& lr = wref_.layers[size_t(l)];
      lr.input_norm = dst.input_norm.As<uint16_t>();
      lr.post_attn_norm = dst.post_attn_norm.As<uint16_t>();
      lr.q_norm = dst.q_norm.As<uint16_t>();
      lr.k_norm = dst.k_norm.As<uint16_t>();
      lr.attn_conv_base = dst.attn_conv_base.As<uint16_t>();
      lr.mlp_conv_base = dst.mlp_conv_base.As<uint16_t>();
      lr.attn_conv_proj = dst.attn_conv_proj.ref;
      lr.mlp_conv_proj = dst.mlp_conv_proj.ref;

      if (!src.q_proj.IsExl3() && !src.k_proj.IsExl3() && !src.v_proj.IsExl3() &&
          (geom_.QDim() % 64) == 0 && (geom_.KvDim() % 16) == 0) {
        upload_slices(dst.qkv_proj, geom_.hidden, geom_.QDim() + 2 * geom_.KvDim(),
                      {&src.q_proj, &src.k_proj, &src.v_proj});
        lr.fused_qkv = true;
        lr.qkv_proj = dst.qkv_proj.ref;
        lr.kv_proj = make_sub_row_view(dst.qkv_proj.ref, geom_.QDim(), 2 * geom_.KvDim());
      } else {
        upload_linear(dst.q_proj, src.q_proj, true);
        upload_linear(dst.k_proj, src.k_proj, true);
        upload_linear(dst.v_proj, src.v_proj, true);
        lr.fused_qkv = false;
        lr.q_proj = dst.q_proj.ref;
        lr.k_proj = dst.k_proj.ref;
        lr.v_proj = dst.v_proj.ref;
      }

      upload_linear(dst.o_proj, src.o_proj, true);
      lr.o_proj = dst.o_proj.ref;

      if (!src.gate_proj.IsExl3() && !src.up_proj.IsExl3() && (geom_.intermediate % 16) == 0) {
        const bool interleave = wave16::fused_swiglu && !exact && dense_mode == LinearStorage::kQ4G64 &&
                                (geom_.intermediate % 32) == 0;
        if (interleave) {
          NemoDFlashInterleaveGateUpBf16(src.gate_proj, src.up_proj, geom_.intermediate, geom_.hidden,
                                         gate_up_interleaved_buf);
          upload_dense_bf16(dst.gate_up_proj, geom_.hidden, 2 * geom_.intermediate, gate_up_interleaved_buf.data(), true);
        } else {
          upload_slices(dst.gate_up_proj, geom_.hidden, 2 * geom_.intermediate, {&src.gate_proj, &src.up_proj});
        }
        lr.fused_gate_up = true;
        lr.gate_up_interleaved = interleave;
        lr.gate_up_proj = dst.gate_up_proj.ref;
      } else {
        upload_linear(dst.gate_proj, src.gate_proj, true);
        upload_linear(dst.up_proj, src.up_proj, true);
        lr.fused_gate_up = false;
        lr.gate_proj = dst.gate_proj.ref;
        lr.up_proj = dst.up_proj.ref;
      }

      upload_linear(dst.down_proj, src.down_proj, true);
      lr.down_proj = dst.down_proj.ref;
    }
    if (packed_g64) {
      int bad = 0;
      CheckHip(hipMemcpy(&bad, pack_bad_.ptr, sizeof(int), hipMemcpyDeviceToHost), "pack_bad check");
      if (bad != 0) throw std::runtime_error("nemochonk dflash2: non-finite weight during tiled G64 pack");
    } else if (packed_bf16_tiled) {
      CheckHip(hipStreamSynchronize(nullptr), "pack_bf16_tiled sync");
    }
    stage_bf16.Reset();

    // Allocate workspace buffers (sized for C = 1..kMaxSlots batched drafting!).
    const int D = geom_.hidden, Q = geom_.QDim(), KV = geom_.KvDim(), I = geom_.intermediate;
    const int NC = geom_.ConvProjOut(), FW = geom_.FeatureWidth(), B = geom_.block_size;
    const int commit_chunk = 64;
    const int max_draft_rows = kMaxSlots * B;
    ws_ = {};
    ws_.max_tap_rows = std::max(max_tap_rows, B) + kPackedRows;
    ws_.commit_chunk = commit_chunk;
    ws_.max_draft_rows = max_draft_rows;

    taps_bf16_.Alloc(size_t(ws_.max_tap_rows) * size_t(FW) * sizeof(uint16_t));
    commit_feats_.Alloc(size_t(commit_chunk) * size_t(FW) * sizeof(float));
    commit_ctx_.Alloc(size_t(commit_chunk) * size_t(D) * sizeof(float));
    commit_kv_.Alloc(size_t(commit_chunk) * size_t(2 * KV) * sizeof(float));

    residual_.Alloc(size_t(max_draft_rows) * size_t(D) * sizeof(float));
    h_.Alloc(size_t(max_draft_rows) * size_t(D) * sizeof(float));
    y_.Alloc(size_t(max_draft_rows) * size_t(D) * sizeof(float));
    m_.Alloc(size_t(max_draft_rows) * size_t(D) * sizeof(float));
    draft_out_.Alloc(size_t(max_draft_rows) * size_t(D) * sizeof(float));
    draft_out_bf16_.Alloc(size_t(max_draft_rows) * size_t(D) * sizeof(uint16_t));
    conv_proj_.Alloc(size_t(max_draft_rows) * size_t(NC) * sizeof(float));
    mlp_conv_proj_.Alloc(size_t(max_draft_rows) * size_t(NC) * sizeof(float));
    qkv_.Alloc(size_t(max_draft_rows) * size_t(Q + 2 * KV) * sizeof(float));
    att_.Alloc(size_t(max_draft_rows) * size_t(Q) * sizeof(float));
    if constexpr (wave16::cu40_waves || wave16::bf16_draft_act) {
      attn_partial_out_.Alloc(size_t(max_draft_rows) * size_t(geom_.q_heads) * size_t(kAttnMaxSplits) *
                              size_t(geom_.head_dim) * sizeof(float));
      attn_partial_ml_.Alloc(size_t(max_draft_rows) * size_t(geom_.q_heads) * size_t(kAttnMaxSplits) * 2u * sizeof(float));
    }
    gate_up_.Alloc(size_t(max_draft_rows) * size_t(2 * I) * sizeof(float));
    gate_.Alloc(size_t(max_draft_rows) * size_t(I) * sizeof(float));
    const size_t split_elems = size_t(5) * size_t(B) * size_t(std::max(D, NC));
    q4_split_buf_.Alloc(split_elems * sizeof(float));

    const int max_in = std::max({FW, D, Q, I});
    const size_t xh_elems = size_t(std::max(commit_chunk, max_draft_rows)) * size_t(max_in);
    exl3_xh_.Alloc(xh_elems * sizeof(uint16_t));

    // Zero full-vocab logit buffer in fast fused Q4 Screen+TopK mode!
    if (exact_ || head_mode_ == DFlashHeadMode::kQ8Readout) {
      logits_.Alloc(size_t(B) * size_t(geom_.vocab) * sizeof(float));
    }
    topk_tmp_ids_.Alloc(size_t(max_draft_rows) * size_t(kMaxTopKChunks) * size_t(kDFlashMaxTopK) * sizeof(int));
    topk_tmp_vals_.Alloc(size_t(max_draft_rows) * size_t(kMaxTopKChunks) * size_t(kDFlashMaxTopK) * sizeof(float));
    cand_ids_.Alloc(size_t(max_draft_rows) * size_t(kDFlashMaxTopK) * sizeof(int));
    unary_.Alloc(size_t(max_draft_rows) * size_t(kDFlashMaxTopK) * sizeof(float));
    hproj_.Alloc(size_t(max_draft_rows) * size_t(geom_.selector_rank) * sizeof(float));
    sel_linear_out_.Alloc(size_t(kMaxSlots) * sizeof(DraftLinearOut));
    sel_linear_out_.Zero();
    sel_tree_out_.Alloc(sizeof(dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1>));
    sel_tree_out_.Zero();
    step_args_.Alloc(sizeof(SingleStepArgs));
    batch_descs_.Alloc(size_t(kMaxSlots) * sizeof(BatchSlotDesc));
    gather_idx_.Alloc(size_t(B) * sizeof(int));

    ws_.taps_bf16 = taps_bf16_.As<uint16_t>();
    ws_.commit_feats = commit_feats_.As<float>();
    ws_.commit_ctx = commit_ctx_.As<float>();
    ws_.commit_kv = commit_kv_.As<float>();
    ws_.residual = residual_.As<float>();
    ws_.h = h_.As<float>();
    ws_.y = y_.As<float>();
    ws_.m = m_.As<float>();
    ws_.draft_out = draft_out_.As<float>();
    ws_.draft_out_bf16 = draft_out_bf16_.As<uint16_t>();
    ws_.conv_proj = conv_proj_.As<float>();
    ws_.mlp_conv_proj = mlp_conv_proj_.As<float>();
    ws_.qkv = qkv_.As<float>();
    ws_.att = att_.As<float>();
    ws_.attn_partial_out = attn_partial_out_.As<float>();
    ws_.attn_partial_ml = attn_partial_ml_.As<float>();
    ws_.gate_up = gate_up_.As<float>();
    ws_.gate = gate_.As<float>();
    ws_.q4_split_buf = q4_split_buf_.As<float>();
    ws_.q4_split_buf_elems = split_elems;
    ws_.exl3_xh = exl3_xh_.As<uint16_t>();
    ws_.exl3_xh_elems = xh_elems;
    ws_.logits = logits_.As<float>();
    ws_.topk_tmp_ids = topk_tmp_ids_.As<int>();
    ws_.topk_tmp_vals = topk_tmp_vals_.As<float>();
    ws_.cand_ids = cand_ids_.As<int>();
    ws_.unary = unary_.As<float>();
    ws_.hproj = hproj_.As<float>();
    ws_.sel_linear_out = sel_linear_out_.As<DraftLinearOut>();
    ws_.sel_tree_out = sel_tree_out_.ptr;
    ws_.step_args = step_args_.As<SingleStepArgs>();
    ws_.batch_descs = batch_descs_.As<BatchSlotDesc>();
    ws_.pack_bad = pack_bad_.As<int>();
    ws_.gather_idx = gather_idx_.As<int>();

    if (allocate_wide_gdp_saved) {
      wide_gdp_saved_.Alloc(kWideGdpSavedBytes);
    }
    CheckHip(hipStreamCreateWithFlags(&draft_stream_, hipStreamNonBlocking), "hipStreamCreateWithFlags");
    CheckHip(hipEventCreateWithFlags(&sync_event_, hipEventDisableTiming), "hipEventCreateWithFlags");
    EnsureSlot(0);
  }

  void EnsureSlot(int slot) {
    if (slot < 0 || slot >= kMaxSlots) throw std::out_of_range("nemochonk dflash2: slot index out of range");
    if (!slots_[size_t(slot)]) {
      slots_[size_t(slot)] = std::make_unique<OwnedGpuSlot>();
      slots_[size_t(slot)]->Init(geom_, hybrid_enabled_);
    }
  }

  DFlashHybridArbiter& Arbiter(int slot) {
    EnsureSlot(slot);
    return slots_[size_t(slot)]->arbiter;
  }

  bool HybridEnabled() const noexcept { return hybrid_enabled_; }
  int DmtpMode() const noexcept { return dmtp_mode_; }
  int BatchMtpMin() const noexcept { return batch_mtp_min_; }
  int LongCtxMtpMin() const noexcept { return long_ctx_mtp_min_; }
  bool EwmaArbiterEnabled() const noexcept { return ewma_arbiter_; }
  bool RaggedEnabled() const noexcept { return ragged_enabled_; }
  NemoDFlashCalibration& RaggedCal(int slot) { EnsureSlot(slot); return slots_[size_t(slot)]->ragged_cal; }

  void MarkStale(int slot) noexcept {
    if (slot < 0 || slot >= kMaxSlots || !slots_[size_t(slot)]) return;
    slots_[size_t(slot)]->pending_count = 0;
    slots_[size_t(slot)]->pending_pos0 = 0;
    slots_[size_t(slot)]->stale = true;
  }

  bool IsStale(int slot) const noexcept {
    return slot >= 0 && slot < kMaxSlots && slots_[size_t(slot)] && slots_[size_t(slot)]->stale;
  }

  void AllocQ2Screen(int vocab, int width) {
    if (vocab <= 0 || width <= 0 || (width % 128) != 0) {
      throw std::invalid_argument("nemochonk dflash2: Q2 screen requires width % 128 == 0");
    }
    const size_t v_pad = size_t((vocab + 127) & ~127);
    q2_codes_.Alloc(v_pad * size_t(width >> 2));
    q2_scales_.Alloc(v_pad * size_t(width >> 6) * sizeof(uint16_t));
    q2_codes_.Zero();
    q2_scales_.Zero();
    q2_vocab_ = vocab;
    q2_width_ = width;
  }

  void PackQ2ScreenChunk(const uint16_t* src_bf16, int row_offset, int num_rows) {
    if (num_rows <= 0 || !q2_codes_.ptr) return;
    LaunchPackQ2G64FromBf16(src_bf16, row_offset, num_rows, q2_width_, q2_codes_.As<uint32_t>(),
                            q2_scales_.As<uint16_t>(), nullptr);
  }

  void BuildQ2ScreenFromQ4(const uint8_t* q4_codes, const uint16_t* q4_scales, int vocab, int width) {
    AllocQ2Screen(vocab, width);
    LaunchPackQ2G64FromQ4(q4_codes, q4_scales, vocab, width, q2_codes_.As<uint32_t>(), q2_scales_.As<uint16_t>(),
                          nullptr);
  }

  bool HasQ2Screen() const noexcept { return q2_codes_.ptr != nullptr && q2_scales_.ptr != nullptr; }
  const uint32_t* Q2Codes() const noexcept { return q2_codes_.As<uint32_t>(); }
  const uint16_t* Q2Scales() const noexcept { return q2_scales_.As<uint16_t>(); }

  void FlushPending(int slot) {
    if (slot < 0 || slot >= kMaxSlots || !slots_[size_t(slot)]) return;
    auto& s = *slots_[size_t(slot)];
    if (s.pending_count <= 0) return;
    const int count = s.pending_count;
    const int pos0 = s.pending_pos0;
    s.pending_count = 0;
    s.pending_pos0 = 0;
    const int max_w = geom_.MaxLayerWindow();
    const int skip = count > max_w ? (count - max_w) : 0;
    LaunchCommitContext(wref_, s.pending_taps.As<uint16_t>(), skip, count - skip, pos0 + skip, s.ref, ws_, exact_,
                        nullptr);
  }

  void StagePendingLinear(int slot, int first_row, int count, int pos0) {
    if (count <= 0) return;
    EnsureSlot(slot);
    auto& s = *slots_[size_t(slot)];
    if (!s.pending_taps.ptr || count > kPendingTapCap) {
      FlushPending(slot);
      CommitCapturedLinear(slot, first_row, count, pos0);
      return;
    }
    if (s.pending_count > 0 && (s.pending_pos0 + s.pending_count != pos0 || s.pending_count + count > kPendingTapCap)) {
      FlushPending(slot);
    }
    if (s.pending_count == 0) s.pending_pos0 = pos0;
    const size_t row_bytes = size_t(geom_.FeatureWidth()) * sizeof(uint16_t);
    CheckHip(hipMemcpyAsync(s.pending_taps.As<uint16_t>() + size_t(s.pending_count) * size_t(geom_.FeatureWidth()),
                            ws_.taps_bf16 + size_t(first_row) * size_t(geom_.FeatureWidth()),
                            size_t(count) * row_bytes, hipMemcpyDeviceToDevice, nullptr),
             "StagePendingLinear D2D");
    s.pending_count += count;
    if (!wave15::defer_taps || s.pending_count >= kPendingTapCap) FlushPending(slot);
  }

  void StagePendingPath(int slot, int src_row_offset, const int8_t* path, int count, int pos0) {
    if (count <= 0) return;
    bool contiguous = true;
    for (int i = 0; i < count; ++i) {
      if (path[i] != i) {
        contiguous = false;
        break;
      }
    }
    if (contiguous) {
      StagePendingLinear(slot, src_row_offset, count, pos0);
      return;
    }
    EnsureSlot(slot);
    auto& s = *slots_[size_t(slot)];
    if (!s.pending_taps.ptr || count > kPendingTapCap) {
      FlushPending(slot);
      CommitCapturedPath(slot, src_row_offset, path, count, pos0);
      return;
    }
    if (s.pending_count > 0 && (s.pending_pos0 + s.pending_count != pos0 || s.pending_count + count > kPendingTapCap)) {
      FlushPending(slot);
    }
    if (s.pending_count == 0) s.pending_pos0 = pos0;
    const size_t fw = size_t(geom_.FeatureWidth());
    const size_t row_bytes = fw * sizeof(uint16_t);
    for (int i = 0; i < count; ++i) {
      CheckHip(hipMemcpyAsync(s.pending_taps.As<uint16_t>() + size_t(s.pending_count + i) * fw,
                              ws_.taps_bf16 + size_t(src_row_offset + int(path[i])) * fw, row_bytes,
                              hipMemcpyDeviceToDevice, nullptr),
               "StagePendingPath D2D");
    }
    s.pending_count += count;
    if (!wave15::defer_taps || s.pending_count >= kPendingTapCap) FlushPending(slot);
  }

  void ResetSlot(int slot) noexcept {
    if (slot >= 0 && slot < kMaxSlots && slots_[size_t(slot)]) slots_[size_t(slot)]->Reset();
  }

  bool RewindSlot(int slot, int target_end) noexcept {
    if (slot < 0 || slot >= kMaxSlots || !slots_[size_t(slot)] || target_end < 0) return false;
    auto& s = *slots_[size_t(slot)];
    if (s.pending_count > 0) {
      if (target_end >= s.pending_pos0 && target_end <= s.pending_pos0 + s.pending_count) {
        s.pending_count = target_end - s.pending_pos0;
        s.ragged_cal.Reset();
        return true;
      }
      s.pending_count = 0;
      s.pending_pos0 = 0;
    }
    auto& ref = s.ref;
    if (target_end == ref.end) {
      s.stale = false; s.ragged_cal.Reset();
      return true;
    }
    if (target_end > ref.end) return false;
    if (target_end == 0) {
      slots_[size_t(slot)]->Reset();
      return true;
    }
    std::array<int, kDFlashMaxLayers> next_valid = {};
    int max_v = 0;
    for (int l = 0; l < geom_.layers; ++l) {
      const int oldest = ref.end - ref.layer_valid[size_t(l)];
      if (target_end <= oldest) return false;
      next_valid[size_t(l)] = target_end - oldest;
      if (next_valid[size_t(l)] > max_v) max_v = next_valid[size_t(l)];
    }
    ref.layer_valid = next_valid;
    ref.end = target_end;
    ref.valid = max_v;
    s.stale = false; s.ragged_cal.Reset();
    return true;
  }

  size_t ExpectedSnapshotBytes(int slot) const noexcept {
    if (slot < 0 || slot >= kMaxSlots || !slots_[size_t(slot)]) return 0;
    const auto& s = *slots_[size_t(slot)];
    const auto& ref = s.ref;
    const int eff_end = s.pending_count > 0 ? (s.pending_pos0 + s.pending_count) : ref.end;
    if (eff_end <= 0) return 0;
    size_t total_elems = 0;
    for (int l = 0; l < geom_.layers; ++l) {
      const int prev = (s.pending_count > 0 && ref.end == s.pending_pos0) ? ref.layer_valid[size_t(l)] : 0;
      const int lv = s.pending_count > 0 ? std::min(geom_.LayerWindow(l), prev + s.pending_count)
                                         : std::min(ref.layer_valid[size_t(l)], geom_.LayerWindow(l));
      total_elems += size_t(lv) * size_t(geom_.KvDim());
    }
    return total_elems * 2u * sizeof(uint16_t);
  }

  bool CopySlot(int dst, int src) {
    if (dst < 0 || dst >= kMaxSlots || src < 0 || src >= kMaxSlots) return false;
    if (dst == src) return true;
    FlushPending(src);
    if (!slots_[size_t(src)] || slots_[size_t(src)]->ref.valid <= 0 || slots_[size_t(src)]->ref.end <= 0) {
      ResetSlot(dst);
      return true;
    }
    EnsureSlot(dst);
    const auto& s = *slots_[size_t(src)];
    auto& d = *slots_[size_t(dst)];
    if (s.k_arena.bytes > 0) {
      CheckHip(hipMemcpyAsync(d.k_arena.ptr, s.k_arena.ptr, s.k_arena.bytes, hipMemcpyDeviceToDevice, nullptr),
               "CopySlot K");
    }
    if (s.v_arena.bytes > 0) {
      CheckHip(hipMemcpyAsync(d.v_arena.ptr, s.v_arena.ptr, s.v_arena.bytes, hipMemcpyDeviceToDevice, nullptr),
               "CopySlot V");
    }
    d.ref.layer_valid = s.ref.layer_valid;
    d.ref.end = s.ref.end;
    d.ref.valid = s.ref.valid;
    d.pending_count = 0;
    d.pending_pos0 = 0;
    d.stale = s.stale;
    d.arbiter = s.arbiter; d.ragged_cal.Reset();
    return true;
  }

  bool SaveSlot(int slot, DFlashKvSnapshot& out) {
    if (slot < 0 || slot >= kMaxSlots || !slots_[size_t(slot)]) return false;
    FlushPending(slot);
    const auto& ref = slots_[size_t(slot)]->ref;
    if (ref.valid <= 0 || ref.end <= 0) return false;
    out = {};
    out.end = ref.end;
    out.valid = ref.valid;
    out.layers = geom_.layers;
    out.kv_dim = geom_.KvDim();
    size_t total_elems = 0;
    for (int l = 0; l < geom_.layers; ++l) {
      const int rows = std::min(ref.layer_valid[size_t(l)], geom_.LayerWindow(l));
      out.layer_rows[size_t(l)] = rows;
      total_elems += size_t(rows) * size_t(out.kv_dim);
    }
    out.k.resize(total_elems);
    out.v.resize(total_elems);
    size_t dst_off = 0;
    for (int l = 0; l < geom_.layers; ++l) {
      const int win = geom_.LayerWindow(l);
      const int rows = out.layer_rows[size_t(l)];
      if (rows <= 0) continue;
      const int first_pos = ref.end - rows;
      const int ring_start = first_pos % win;
      const int n1 = std::min(rows, win - ring_start);
      const int n2 = rows - n1;
      const size_t row_bytes = size_t(out.kv_dim) * sizeof(uint16_t);
      CheckHip(hipMemcpy(out.k.data() + dst_off, ref.k_ring[size_t(l)] + size_t(ring_start) * size_t(out.kv_dim),
                         size_t(n1) * row_bytes, hipMemcpyDeviceToHost),
               "SaveSlot K1");
      CheckHip(hipMemcpy(out.v.data() + dst_off, ref.v_ring[size_t(l)] + size_t(ring_start) * size_t(out.kv_dim),
                         size_t(n1) * row_bytes, hipMemcpyDeviceToHost),
               "SaveSlot V1");
      dst_off += size_t(n1) * size_t(out.kv_dim);
      if (n2 > 0) {
        CheckHip(hipMemcpy(out.k.data() + dst_off, ref.k_ring[size_t(l)], size_t(n2) * row_bytes,
                           hipMemcpyDeviceToHost),
                 "SaveSlot K2");
        CheckHip(hipMemcpy(out.v.data() + dst_off, ref.v_ring[size_t(l)], size_t(n2) * row_bytes,
                           hipMemcpyDeviceToHost),
                 "SaveSlot V2");
        dst_off += size_t(n2) * size_t(out.kv_dim);
      }
    }
    return true;
  }

  bool RestoreSlot(int slot, const DFlashKvSnapshot& snap, int target_end) {
    if (slot < 0 || slot >= kMaxSlots || target_end <= 0 || target_end > snap.end) return false;
    if (snap.layers != geom_.layers || snap.kv_dim != geom_.KvDim() || snap.valid <= 0) return false;
    // Validate ALL layers and backing payload sizes atomically BEFORE mutating any slot ring.
    size_t expected_elems = 0;
    std::array<int, kDFlashMaxLayers> next_valid = {};
    int max_v = 0;
    for (int l = 0; l < geom_.layers; ++l) {
      const int saved_rows = snap.layer_rows[size_t(l)];
      if (saved_rows <= 0 || saved_rows > snap.end) return false;
      const int layer_oldest = snap.end - saved_rows;
      if (target_end <= layer_oldest) return false;
      const int n_keep = std::min(geom_.LayerWindow(l), target_end - layer_oldest);
      next_valid[size_t(l)] = n_keep;
      if (n_keep > max_v) max_v = n_keep;
      expected_elems += size_t(saved_rows) * size_t(snap.kv_dim);
    }
    if (snap.k.size() != expected_elems || snap.v.size() != expected_elems) return false;

    EnsureSlot(slot);
    auto& ref = slots_[size_t(slot)]->ref;
    size_t layer_base = 0;
    for (int l = 0; l < geom_.layers; ++l) {
      const int saved_rows = snap.layer_rows[size_t(l)];
      const int layer_oldest = snap.end - saved_rows;
      const int win = geom_.LayerWindow(l);
      const int n_keep = next_valid[size_t(l)];
      const int first_pos = target_end - n_keep;
      const size_t src_off = layer_base + size_t(first_pos - layer_oldest) * size_t(snap.kv_dim);
      const int ring_start = first_pos % win;
      const int n1 = std::min(n_keep, win - ring_start);
      const int n2 = n_keep - n1;
      const size_t row_bytes = size_t(snap.kv_dim) * sizeof(uint16_t);
      // Synchronous H2D so pageable snapshot vectors in dflash_snaps_ can be safely evicted on return.
      CheckHip(hipMemcpy(ref.k_ring[size_t(l)] + size_t(ring_start) * size_t(snap.kv_dim),
                         snap.k.data() + src_off, size_t(n1) * row_bytes, hipMemcpyHostToDevice),
               "RestoreSlot K1");
      CheckHip(hipMemcpy(ref.v_ring[size_t(l)] + size_t(ring_start) * size_t(snap.kv_dim),
                         snap.v.data() + src_off, size_t(n1) * row_bytes, hipMemcpyHostToDevice),
               "RestoreSlot V1");
      if (n2 > 0) {
        const size_t src2 = src_off + size_t(n1) * size_t(snap.kv_dim);
        CheckHip(hipMemcpy(ref.k_ring[size_t(l)], snap.k.data() + src2, size_t(n2) * row_bytes,
                           hipMemcpyHostToDevice),
                 "RestoreSlot K2");
        CheckHip(hipMemcpy(ref.v_ring[size_t(l)], snap.v.data() + src2, size_t(n2) * row_bytes,
                           hipMemcpyHostToDevice),
                 "RestoreSlot V2");
      }
      layer_base += size_t(saved_rows) * size_t(snap.kv_dim);
    }
    slots_[size_t(slot)]->pending_count = 0;
    slots_[size_t(slot)]->pending_pos0 = 0;
    slots_[size_t(slot)]->stale = false;
    slots_[size_t(slot)]->arbiter.Reset(); slots_[size_t(slot)]->ragged_cal.Reset();
    ref.layer_valid = next_valid;
    ref.end = target_end;
    ref.valid = max_v;
    return true;
  }

  float EstimatedDraftMs() const noexcept {
    const bool is_exl3 = (wref_.fc.storage == LinearStorage::kExl3);
    const bool is_q4 = wref_.fc.storage == LinearStorage::kQ4G64, is_wide = geom_.intermediate > 8192;
    const bool fast_w16 = wave16::fused_swiglu && wave16::bf16_draft_act && wave16::cu40_waves;
    const float body_ms = is_exl3 ? 10.0f : is_q4 ? (is_wide ? (fast_w16 ? 1.75f : wave16::cu40_waves ? 2.1f : 2.6f) : 1.5f)
                                                  : (is_wide ? 4.7f : 3.1f);
    const float head_ms = (head_mode_ == DFlashHeadMode::kFusedQ2Full && HasQ2Screen()) ? 0.98f
                          : (head_mode_ == DFlashHeadMode::kFusedQ4Full) ? 2.4f
                          : (head_mode_ == DFlashHeadMode::kQ8Readout) ? 4.2f
                          : 0.9f;
    return body_ms + head_ms + (is_exl3 ? 2.2f : 0.25f);
  }

  GpuKvSlotRef& Slot(int slot) {
    EnsureSlot(slot);
    return slots_[size_t(slot)]->ref;
  }

  BatchSlotDesc MakeSlotDesc(int slot_idx, int anchor_token, int pos, int max_d, double temperature, uint64_t seed,
                             const float* prior) {
    FlushPending(slot_idx);
    const auto& st = Slot(slot_idx);
    BatchSlotDesc d{};
    d.anchor_token = anchor_token;
    d.pos = pos;
    d.max_d = max_d;
    d.temperature = temperature;
    d.seed = seed;
    d.prior = prior;
    for (int l = 0; l < geom_.layers; ++l) {
      d.ctx_rows[l] = st.RowsAtLayer(geom_, l, pos);
      d.k_ring[l] = st.k_ring[size_t(l)];
      d.v_ring[l] = st.v_ring[size_t(l)];
    }
    return d;
  }

  // Runs C=1 fast fused draft (DraftBlock + Q2/Q4 ScreenTopK + Rescore + SelHiddenProj + Linear/Tree selector),
  // using cached HIP Graph replay when graph_enabled_ is true (zero recapture across pos/slot/anchor/t1_mtp!).
  void RunSingleFastDraft(const uint16_t* target_embedding, const uint8_t* screen_codes, const uint16_t* screen_scales,
                          const SingleStepArgs& host_args, bool run_tree, DraftLinearOut* out_linear,
                          dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1>* out_tree,
                          const NativeHeadRef* native_head = nullptr, const uint16_t* bf16_head = nullptr) {
    const int P = geom_.Proposals();
    const int requested = run_tree ? host_args.tree.max_nodes : host_args.slot.max_d;
    const bool narrow = (wave15::full_screen || wave16::l4_short8) && requested > 0 && requested <= kLookupRows - 1;
    const int P_active = narrow ? std::min(P, kLookupRows - 1) : P;
    const int active_q = (narrow && wave16::l4_short8 && geom_.block_size > kLookupRows) ? kLookupRows : 0;
    const bool skip_row0 = !run_tree && (host_args.slot.dmtp_mode == 1 || host_args.slot.dmtp_mode == 3) &&
                           host_args.slot.t1_mtp_dev != nullptr && P_active > 1;
    const int row_off = skip_row0 ? 1 : 0;
    const int P_screen = P_active - row_off;
    const bool use_q2 = (head_mode_ == DFlashHeadMode::kFusedQ2Full) && HasQ2Screen();
    const DFlashHeadMode q4_mode = use_q2 ? DFlashHeadMode::kFusedQ4Full : head_mode_;
    const int D = geom_.hidden;

    auto emit_sequence = [&](hipStream_t st) {
      LaunchDraftBlockBatch(wref_, &ws_.step_args->slot, 1, target_embedding, ws_, /*force_exact=*/false, st, active_q);
      const float* x_fp32 = ws_.draft_out + size_t(row_off) * size_t(D);
      const uint16_t* x_bf16 = ws_.draft_out_bf16 + size_t(row_off) * size_t(D);
      if (use_q2) {
        LaunchFusedQ2ScreenTopK(Q2Codes(), Q2Scales(), geom_.vocab, D, x_fp32, x_bf16, P_screen, geom_.selector_top_k,
                                geom_.output_multiplier, geom_.final_logit_softcap, native_head, bf16_head,
                                ws_.topk_tmp_ids, ws_.topk_tmp_vals, ws_.cand_ids, ws_.unary, st);
      } else {
        LaunchFusedQ4ScreenTopK(screen_codes, screen_scales, geom_.vocab, D, x_fp32, ws_.draft_out_bf16, P_screen,
                                geom_.selector_top_k, geom_.output_multiplier, geom_.final_logit_softcap, q4_mode,
                                &ws_.step_args->slot, 1, P_screen, ws_.topk_tmp_ids, ws_.topk_tmp_vals, ws_.cand_ids,
                                ws_.unary, st);
      }
      LaunchLinear(wref_.sel_hidden_proj, x_fp32, P_screen, ws_.hproj, geom_.selector_rank, ws_.exl3_xh,
                   ws_.exl3_xh_elems, /*force_exact=*/false, st);
      if (run_tree) {
        LaunchPlanTreeStep(wref_, ws_.hproj, ws_.cand_ids, ws_.unary, ws_.step_args, ws_.sel_tree_out, st);
      } else {
        LaunchLinearWalkStep(wref_, ws_.hproj, ws_.cand_ids, ws_.unary, ws_.step_args, ws_.sel_linear_out, st, row_off);
      }
    };

    if (!graph_enabled_) {
      CheckHip(hipMemcpyAsync(ws_.step_args, &host_args, sizeof(host_args), hipMemcpyHostToDevice, nullptr),
               "step_args H2D");
      emit_sequence(nullptr);
      if (run_tree) CheckHip(hipMemcpy(out_tree, ws_.sel_tree_out, sizeof(*out_tree), hipMemcpyDeviceToHost), "tree D2H");
      else CheckHip(hipMemcpy(out_linear, ws_.sel_linear_out, sizeof(*out_linear), hipMemcpyDeviceToHost), "linear D2H");
      return;
    }

    const uint32_t* n_words = native_head ? native_head->words : nullptr;
    if (graph_emb_ != target_embedding || graph_codes_ != screen_codes || graph_scales_ != screen_scales ||
        graph_q2_codes_ != Q2Codes() || graph_native_words_ != n_words || graph_bf16_head_ != bf16_head) {
      DestroyGraphExecsOnly();
      graph_emb_ = target_embedding;
      graph_codes_ = screen_codes;
      graph_scales_ = screen_scales;
      graph_q2_codes_ = Q2Codes();
      graph_native_words_ = n_words;
      graph_bf16_head_ = bf16_head;
    }

    const int gidx = (run_tree ? 4 : 0) + (narrow ? 2 : 0) + (skip_row0 ? 1 : 0);
    hipGraphExec_t& exec = graphs_[size_t(gidx)];
    if (!exec) {
      crucible::HipGraphCapture capture(draft_stream_);
      emit_sequence(draft_stream_);
      hipGraph_t graph = capture.Finish();
      CheckHip(crucible::InstantiateGraph(&exec, graph), "hipGraphInstantiate");
    }

    // Order draft_stream_ after default stream (Target / CommitContext / MTP-1) via zero-sync device event.
    CheckHip(hipEventRecord(sync_event_, nullptr), "hipEventRecord");
    CheckHip(hipStreamWaitEvent(draft_stream_, sync_event_, 0), "hipStreamWaitEvent");
    CheckHip(hipMemcpyAsync(ws_.step_args, &host_args, sizeof(host_args), hipMemcpyHostToDevice, draft_stream_),
             "step_args H2D graph");
    CheckHip(hipGraphLaunch(exec, draft_stream_), "hipGraphLaunch");
    if (run_tree) {
      CheckHip(hipMemcpyAsync(out_tree, ws_.sel_tree_out, sizeof(*out_tree), hipMemcpyDeviceToHost, draft_stream_),
               "tree D2H graph");
    } else {
      CheckHip(hipMemcpyAsync(out_linear, ws_.sel_linear_out, sizeof(*out_linear), hipMemcpyDeviceToHost,
                              draft_stream_),
               "linear D2H graph");
    }
    CheckHip(hipStreamSynchronize(draft_stream_), "draft_stream_ sync");
  }

  const NemoDFlashGeometry& Geom() const noexcept { return geom_; }
  const GpuWeightsRef& Weights() const noexcept { return wref_; }
  const GpuWorkspaceRef& Ws() const noexcept { return ws_; }
  float* WideGdpSaved() const noexcept { return wide_gdp_saved_.As<float>(); }
  bool Exact() const noexcept { return exact_; }
  bool Tree() const noexcept { return tree_; }
  DFlashHeadMode HeadMode() const noexcept { return head_mode_; }
  bool UseQ8Head() const noexcept { return head_mode_ == DFlashHeadMode::kQ8Readout; }
  bool GraphEnabled() const noexcept { return graph_enabled_; }

  void CaptureTap(const float* src_fp32, int rows, int tap_slot, int dst_row_offset = 0) {
    if (rows <= 0 || tap_slot < 0) return;
    if (dst_row_offset < 0 || dst_row_offset + rows > ws_.max_tap_rows) {
      throw std::out_of_range("nemochonk dflash2: tap rows exceed buffer");
    }
    LaunchScatterTap(src_fp32, ws_.taps_bf16, rows, geom_.hidden, geom_.num_taps, tap_slot, dst_row_offset, nullptr);
  }

  void CommitCapturedLinear(int slot, int first_row, int count, int pos0) {
    if (count <= 0) return;
    FlushPending(slot);
    const int max_w = geom_.MaxLayerWindow();
    const int skip = count > max_w ? (count - max_w) : 0;
    LaunchCommitContext(wref_, ws_.taps_bf16, first_row + skip, count - skip, pos0 + skip, Slot(slot), ws_, exact_,
                        nullptr);
  }

  void CommitCapturedPath(int slot, int src_row_offset, const int8_t* path, int count, int pos0) {
    if (count <= 0) return;
    bool contiguous = true;
    for (int i = 0; i < count; ++i) {
      if (path[i] != i) {
        contiguous = false;
        break;
      }
    }
    if (contiguous) {
      CommitCapturedLinear(slot, src_row_offset, count, pos0);
      return;
    }
    int host_idx[dflash::kBlockRows]{};
    for (int i = 0; i < count; ++i) host_idx[i] = int(path[i]);
    CheckHip(hipMemcpyAsync(ws_.gather_idx, host_idx, size_t(count) * sizeof(int), hipMemcpyHostToDevice, nullptr),
             "gather_idx H2D");
    LaunchGatherTapsBf16ToFp32(ws_.taps_bf16, src_row_offset, ws_.gather_idx, ws_.commit_feats, count,
                               geom_.FeatureWidth(), nullptr);
    CommitFromFp32(slot, count, pos0);
  }

  void CommitFromFp32(int slot, int count, int pos0) {
    if (count <= 0) return;
    FlushPending(slot);
    LaunchCommitContextFp32(wref_, ws_.commit_feats, count, pos0, Slot(slot), ws_, exact_, nullptr);
  }

  int PlanAdaptiveDFlashWidth(std::span<const int> active_slots, std::span<const int> limits) const noexcept {
    return PlanSlotDraftWidth(exact_, active_slots, limits, width_costs_, [&](int s) -> const NemoDraftHistory* {
      return (s >= 0 && s < kMaxSlots && slots_[size_t(s)]) ? &slots_[size_t(s)]->width_history : nullptr;
    });
  }
  void ObserveAdaptiveDFlashWidth(int active_count, int slot, int accepted, int used_cap, int max_cap,
                                  double elapsed_sec) noexcept {
    auto* h = (slot >= 0 && slot < kMaxSlots && slots_[size_t(slot)]) ? &slots_[size_t(slot)]->width_history : nullptr;
    ObserveSlotDraftWidth(exact_, active_count, h, width_costs_, accepted, used_cap, max_cap, elapsed_sec);
  }

 private:
  void DestroyGraphExecsOnly() noexcept {
    for (auto& g : graphs_) {
      if (g) HIP_OK_CLEANUP(hipGraphExecDestroy(g));
      g = nullptr;
    }
  }

  void DestroyGraphs() noexcept {
    DestroyGraphExecsOnly();
    if (sync_event_) {
      HIP_OK_CLEANUP(hipEventDestroy(sync_event_));
      sync_event_ = nullptr;
    }
    if (draft_stream_) {
      HIP_OK_CLEANUP(hipStreamDestroy(draft_stream_));
      draft_stream_ = nullptr;
    }
    graph_emb_ = nullptr;
    graph_codes_ = nullptr;
    graph_scales_ = nullptr;
    graph_q2_codes_ = nullptr;
    graph_native_words_ = nullptr;
    graph_bf16_head_ = nullptr;
  }

  NemoDFlashGeometry geom_{};
  bool exact_ = false;
  bool tree_ = false;
  DFlashHeadMode head_mode_ = DFlashHeadMode::kFusedQ4Full;
  bool graph_enabled_ = false;
  bool hybrid_enabled_ = false;
  int dmtp_mode_ = 0;
  int batch_mtp_min_ = 0;
  int long_ctx_mtp_min_ = 0;
  bool ewma_arbiter_ = false, ragged_enabled_ = false;

  OwnedGpuLinear fc_, sel_hidden_proj_;
  DevBuf hidden_norm_, norm_, sel_pred_, sel_succ_;
  DevBuf q2_codes_, q2_scales_;
  int q2_vocab_ = 0, q2_width_ = 0;
  std::vector<OwnedGpuLayer> layers_;
  GpuWeightsRef wref_{};

  DevBuf taps_bf16_, commit_feats_, commit_ctx_, commit_kv_;
  DevBuf residual_, h_, y_, m_, draft_out_, draft_out_bf16_, conv_proj_, mlp_conv_proj_;
  DevBuf qkv_, att_, attn_partial_out_, attn_partial_ml_, gate_up_, gate_, q4_split_buf_, exl3_xh_;
  DevBuf logits_, topk_tmp_ids_, topk_tmp_vals_, cand_ids_, unary_, hproj_;
  DevBuf sel_linear_out_, sel_tree_out_, step_args_, batch_descs_;
  DevBuf pack_bad_, gather_idx_, wide_gdp_saved_;
  GpuWorkspaceRef ws_{};
  std::array<std::unique_ptr<OwnedGpuSlot>, kMaxSlots> slots_{};
  std::array<NemoDraftCosts, kMaxSlots> width_costs_{};

  hipStream_t draft_stream_ = nullptr;
  hipEvent_t sync_event_ = nullptr;
  std::array<hipGraphExec_t, 8> graphs_{};
  const uint16_t* graph_emb_ = nullptr;
  const uint8_t* graph_codes_ = nullptr;
  const uint16_t* graph_scales_ = nullptr;
  const uint32_t* graph_q2_codes_ = nullptr;
  const uint32_t* graph_native_words_ = nullptr;
  const uint16_t* graph_bf16_head_ = nullptr;
};

#endif  // __HIPCC__

}  // namespace crucible::nemochonk::dflash2_gpu
