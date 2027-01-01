// SPDX-License-Identifier: Apache-2.0
// Pure-host DFlash 2 drafter geometry, config.json parser, tap-sublayer mapping, KV sizing, and
// BF16/RoPE helpers for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
//
// Verified against all four real Hugging Face drafters:
//   1. tlwu/NemoChonk-Nano-95B-A7B-DFlash2:
//        560M BF16, 16Q/2KV, d_ff=6144, 5x SWA-2048, conv_kernel_size=2, is_causal=true,
//        tap_mode="readout", num_target_layers=72, target_layer_ids=[5, 21, 39, 57, 72]
//        -> tap_sublayer_ids=[5, 21, 39, 57, 72] (normalized mixer input of sublayers 5/21/39/57 + final readout 72).
//   2. sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code, TensorFold/NemoChonk-Nano-95B-A7B-DFlash2,
//      and abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw:
//        921.7M BF16 / 8bpw EXL3 mul1, 24Q/8KV, d_ff=12288, 4x SWA-4096 + 1x full_attention (no_rope_layers=[4]),
//        conv_kernel_size=4, is_causal=false, tap_mode="block_readout", num_target_layers=40,
//        target_layer_ids=[0, 10, 19, 29, 39]
//        -> tap_sublayer_ids=[2, 20, 36, 54, 72] (post-block normalized input of next block's mixer + final readout 72).
#pragma once

#include "../../exl3/safetensors.h"
#include "../../runtime/dflash_tree.h"
#include "ablation.h"
#include "schema.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define NEMO_DFLASH_HD __host__ __device__
#else
#define NEMO_DFLASH_HD
#endif

namespace crucible::nemochonk {

inline constexpr int kDFlashMaxLayers = 8;
inline constexpr int kDFlashMaxTaps = 8;
inline constexpr int kDFlashMaxBlock = dflash::kBlockRows;  // 16
inline constexpr int kDFlashMaxTopK = 32;
inline constexpr int kDFlashMaxSelectorRank = 256;
inline constexpr int kDFlashDefaultGlobalWindow = 4096;
inline constexpr int kDFlashMaxGlobalWindow = 32768;

// Wave 16 ArbiterV2 (extends Wave 15 DFlashHybridArbiter):
//   - Signal 1 (Reasoning): immediate 0-tax switch to native MTP on [THINK] (34) or Thinking phase;
//     immediate switch back to DFlash-2/dmtp on [/THINK] (35) or exit from Thinking phase.
//   - Signal 2 (Concurrency): handled by NemoSession/Network (C >= batch_mtp_min routes to native DecodeBatch + BudgetC4).
//   - Signal 3 (Live EWMA code/prose auto-switching): tracks ema_df_tps vs ema_mtp_tps (tok/ms, alpha=0.20, 0 GPU sync),
//     enters MtpHighPredict on high-predictability code bursts (df_acc >= 0.88 & full_streak >= 3), uses 2-cycle fast
//     entropy escape (emitted <= 2 twice -> immediate return to DFlash-2/dmtp) and exponential-backoff periodic probes
//     (32 -> 64 -> 128 cycles, 3% hysteresis band) to prevent oscillation.
struct DFlashHybridArbiter {
  enum class Regime : uint8_t {
    kDFlash = 0,
    kMtpThink = 1,
    kMtpLowYield = 2,
    kMtpHighPredict = 3,
    kProbeDFlash = 4,
  };
  static constexpr int kEndInst = 4;
  static constexpr int kThinkOpen = 34;
  static constexpr int kThinkClose = 35;
  static constexpr unsigned kDefaultProbeInterval = 32u;
  static constexpr unsigned kMaxProbeInterval = 128u;
  static constexpr unsigned kMinDwell = 8u;
  static constexpr unsigned kProbeCycles = 2u;

  Regime regime = Regime::kDFlash;
  bool thinking = false;
  unsigned samples = 0;
  unsigned cooldown = 0;
  unsigned strong = 0;
  unsigned dwell = 0;
  unsigned probe_rem = 0;
  unsigned probe_int = kDefaultProbeInterval;
  unsigned full_streak = 0;
  unsigned low_mtp_streak = 0;
  float yield = 2.75f;
  float df_acc = 0.65f;
  float ema_df_tps = 0.0f;
  float ema_mtp_tps = 0.0f;
  float probe_tps_sum = 0.0f;

  void Reset() noexcept { *this = {}; }

  void Prompt(const int* tokens, size_t n) noexcept {
    Reset();
    for (size_t i = 0; i < n; ++i) {
      if (tokens[i] == kThinkOpen) {
        thinking = true;
        regime = Regime::kMtpThink;
      } else if (tokens[i] == kThinkClose || tokens[i] == kEndInst) {
        thinking = false;
        regime = Regime::kDFlash;
      }
    }
  }

  void OnMarker(int token) noexcept {
    if (token != kThinkOpen && token != kThinkClose) return;
    Reset();
    thinking = (token == kThinkOpen);
    regime = thinking ? Regime::kMtpThink : Regime::kDFlash;
  }

  void ObservePhase(int anchor_token, bool row_thinking) noexcept {
    if (anchor_token == kThinkOpen || anchor_token == kThinkClose) {
      OnMarker(anchor_token);
      return;
    }
    if (row_thinking != thinking) {
      Reset();
      thinking = row_thinking;
      regime = thinking ? Regime::kMtpThink : Regime::kDFlash;
    }
  }

  bool UseMtp() const noexcept {
    return thinking || regime == Regime::kMtpThink || regime == Regime::kMtpLowYield ||
           regime == Regime::kMtpHighPredict || cooldown > 0u;
  }

  void ObserveOutcome(bool used_dflash, int emitted) noexcept {
    if (emitted <= 0 || thinking) return;
    if (used_dflash) {
      yield += (float(emitted) - yield) * 0.125f;
      if (++samples >= 8u && yield < 2.25f) {
        regime = Regime::kMtpLowYield;
        cooldown = 24u;
        strong = 0u;
      }
    } else if (cooldown > 0u) {
      strong = (emitted >= 4) ? (strong + 1u) : 0u;
      if (--cooldown == 0u || strong >= 3u) Reset();
    }
  }

  void ObserveTimed(bool used_dflash, int proposed, int accepted, int emitted, float dt_ms,
                    bool ewma_enabled = true) noexcept {
    if (emitted <= 0 || thinking) return;
    const float tps = (dt_ms > 0.01f) ? (float(emitted) / dt_ms) : 0.0f;
    if (tps > 0.0f) {
      float& ema = used_dflash ? ema_df_tps : ema_mtp_tps;
      ema = (ema <= 0.0f) ? tps : (ema + (tps - ema) * 0.20f);
    }
    if (!ewma_enabled) {
      ObserveOutcome(used_dflash, emitted);
      return;
    }
    if (regime == Regime::kProbeDFlash && used_dflash) {
      probe_tps_sum += tps;
      if (probe_rem > 0u) --probe_rem;
      if (probe_rem == 0u) {
        const float probe_avg = probe_tps_sum / float(kProbeCycles);
        if (ema_mtp_tps <= 0.0f || probe_avg > ema_mtp_tps * 1.03f) {
          regime = Regime::kDFlash;
          probe_int = kDefaultProbeInterval;
          samples = 0u;
          full_streak = 0u;
          dwell = 0u;
        } else {
          regime = Regime::kMtpHighPredict;
          probe_int = std::min(probe_int * 2u, kMaxProbeInterval);
          dwell = 0u;
          low_mtp_streak = 0u;
        }
      }
      return;
    }
    if (used_dflash) {
      yield += (float(emitted) - yield) * 0.125f;
      ++samples;
      if (proposed > 0) {
        const float acc_rate = float(std::clamp(accepted, 0, proposed)) / float(proposed);
        df_acc += (acc_rate - df_acc) * 0.20f;
        full_streak = (accepted >= proposed && proposed >= 4) ? (full_streak + 1u) : 0u;
      } else {
        full_streak = 0u;
      }
      if (samples >= 8u && yield < 2.10f) {
        regime = Regime::kMtpLowYield;
        cooldown = 24u;
        dwell = 0u;
        strong = 0u;
        low_mtp_streak = 0u;
      } else if (samples >= 6u && df_acc >= 0.88f && full_streak >= 3u &&
                 (ema_mtp_tps <= 0.0f || ema_mtp_tps > ema_df_tps * 1.03f)) {
        regime = Regime::kMtpHighPredict;
        dwell = 0u;
        low_mtp_streak = 0u;
        probe_rem = 0u;
      }
      return;
    }
    // MTP turn outside [THINK]
    ++dwell;
    low_mtp_streak = (emitted <= 2) ? (low_mtp_streak + 1u) : 0u;
    if (regime == Regime::kMtpHighPredict) {
      if (low_mtp_streak >= 2u && dwell >= 2u) {
        regime = Regime::kDFlash;
        samples = 0u;
        full_streak = 0u;
        low_mtp_streak = 0u;
        dwell = 0u;
        probe_int = kDefaultProbeInterval;
      } else if (dwell >= std::max(kMinDwell, probe_int)) {
        regime = Regime::kProbeDFlash;
        probe_rem = kProbeCycles;
        probe_tps_sum = 0.0f;
      }
      return;
    }
    if (regime == Regime::kMtpLowYield) {
      strong = (emitted >= 4) ? (strong + 1u) : 0u;
      if (strong >= 3u && (ema_df_tps <= 0.0f || ema_mtp_tps >= ema_df_tps * 1.03f)) {
        regime = Regime::kMtpHighPredict;
        cooldown = 0u;
        dwell = 0u;
        low_mtp_streak = 0u;
      } else if (cooldown > 0u && --cooldown == 0u) {
        regime = Regime::kDFlash;
        samples = 0u;
        yield = 2.75f;
        strong = 0u;
        dwell = 0u;
      }
    }
  }
};
using ArbiterV2 = DFlashHybridArbiter;

enum class NemoDFlashTapMode {
  kReadout = 0,       // target_layer_ids index kPattern sublayers [0..71] or 72 (final readout)
  kBlockReadout = 1,  // target_layer_ids index logical blocks [0..39]; taps next block's mixer input or 72
};

// Maps a logical NemoChonk block index b in [0, 40] to its first sublayer index in kPattern (0..72).
// b == 40 returns kPattern.size() == 72 (final readout before lm_head).
constexpr int FirstSublayerOfBlock(int block) noexcept {
  if (block < 0) return -1;
  if (block == kNemoBlocks) return int(kPattern.size());
  int cur = -1;
  for (size_t i = 0; i < kPattern.size(); ++i) {
    if (kPattern[i] == 'M' || kPattern[i] == '*') {
      ++cur;
      if (cur == block) return int(i);
    }
  }
  return -1;
}

static_assert(FirstSublayerOfBlock(0) == 0);
static_assert(FirstSublayerOfBlock(1) == 2);
static_assert(FirstSublayerOfBlock(11) == 20);
static_assert(FirstSublayerOfBlock(20) == 36);
static_assert(FirstSublayerOfBlock(30) == 54);
static_assert(FirstSublayerOfBlock(40) == 72);

struct NemoDFlashGeometry {
  int hidden = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int intermediate = 0;
  int vocab = 0;
  int block_size = 0;       // anchor + (block_size - 1) proposals (16 for NemoChonk)
  int conv_taps = 0;        // 2 (tlwu) or 4 (sh0wie/TensorFold/abliter8-ai)
  int conv_group_size = 0;  // 16
  int selector_rank = 0;    // 256
  int selector_top_k = 0;   // 32
  int mask_token_id = 0;    // 999
  bool is_causal = false;   // true for tlwu (causal within block), false for block_readout (bidirectional)
  int sliding_window = 0;   // 2048 (tlwu) or 4096 (block_readout)
  int global_window = 0;    // bounded ring window for full_attention layers (default 4096)
  std::array<bool, kDFlashMaxLayers> layer_is_full = {};
  std::array<bool, kDFlashMaxLayers> layer_no_rope = {};
  NemoDFlashTapMode tap_mode = NemoDFlashTapMode::kBlockReadout;
  int num_taps = 0;
  std::array<int, kDFlashMaxTaps> target_layer_ids = {};   // raw config ids (sorted)
  std::array<int, kDFlashMaxTaps> tap_sublayer_ids = {};   // resolved kPattern sublayer indices in [0..72]
  float rms_norm_eps = 0.0f;
  float rope_theta = 0.0f;
  float output_multiplier = 1.0f;
  float final_logit_softcap = 0.0f;
  int max_context = 0;

  constexpr int ConvGroups() const noexcept { return conv_group_size > 0 ? hidden / conv_group_size : 0; }
  constexpr int ConvProjOut() const noexcept { return 2 * conv_taps * ConvGroups(); }
  constexpr int QDim() const noexcept { return q_heads * head_dim; }
  constexpr int KvDim() const noexcept { return kv_heads * head_dim; }
  constexpr int GqaRatio() const noexcept { return kv_heads > 0 ? q_heads / kv_heads : 0; }
  constexpr int FeatureWidth() const noexcept { return num_taps * hidden; }
  constexpr int Proposals() const noexcept { return block_size - 1; }

  constexpr int LayerWindow(int layer) const noexcept {
    if (layer < 0 || layer >= layers) return 0;
    return layer_is_full[size_t(layer)] ? global_window : sliding_window;
  }

  constexpr int MaxLayerWindow() const noexcept {
    int w = 0;
    for (int l = 0; l < layers; ++l) {
      const int lw = LayerWindow(l);
      if (lw > w) w = lw;
    }
    return w;
  }

  constexpr int TapSlotForSublayer(int sublayer) const noexcept {
    for (int k = 0; k < num_taps; ++k) {
      if (tap_sublayer_ids[size_t(k)] == sublayer) return k;
    }
    return -1;
  }

  constexpr uint64_t RingKvBytesPerSlot() const noexcept {
    uint64_t total_rows = 0;
    for (int l = 0; l < layers; ++l) total_rows += uint64_t(LayerWindow(l));
    // K + V in BF16 (2 bytes each)
    return total_rows * 2ULL * uint64_t(KvDim()) * 2ULL;
  }

  constexpr bool ResolveTapSublayers() noexcept {
    tap_sublayer_ids = {};
    if (num_taps <= 0 || num_taps > kDFlashMaxTaps) return false;
    for (int i = 0; i < num_taps; ++i) {
      const int id = target_layer_ids[size_t(i)];
      if (i > 0 && id <= target_layer_ids[size_t(i - 1)]) return false;
      if (tap_mode == NemoDFlashTapMode::kReadout) {
        if (id < 0 || id > int(kPattern.size())) return false;
        tap_sublayer_ids[size_t(i)] = id;
      } else {
        if (id < 0 || id >= kNemoBlocks) return false;
        const int sub = FirstSublayerOfBlock(id + 1);
        if (sub < 0 || sub > int(kPattern.size())) return false;
        tap_sublayer_ids[size_t(i)] = sub;
      }
    }
    return true;
  }

  constexpr bool IsValid(bool allow_synthetic_target = false) const noexcept {
    if (hidden <= 0 || layers <= 0 || layers > kDFlashMaxLayers) return false;
    if (q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 || intermediate <= 0) return false;
    if (head_dim < 32 || head_dim > 128 || (head_dim % 32) != 0 || (q_heads % kv_heads) != 0) return false;
    if (vocab <= 0 || block_size < 2 || block_size > kDFlashMaxBlock) return false;
    if (conv_taps < 1 || conv_taps > block_size) return false;
    if (conv_group_size <= 0 || (hidden % conv_group_size) != 0) return false;
    if (selector_rank <= 0 || selector_rank > kDFlashMaxSelectorRank || selector_top_k <= 0 ||
        selector_top_k > kDFlashMaxTopK)
      return false;
    if (selector_top_k > vocab || mask_token_id < 0 || mask_token_id >= vocab) return false;
    if (sliding_window < block_size) return false;
    if (global_window < block_size) return false;
    for (int l = layers; l < kDFlashMaxLayers; ++l) {
      if (layer_is_full[size_t(l)] || layer_no_rope[size_t(l)]) return false;
    }
    if (num_taps <= 0 || num_taps > kDFlashMaxTaps) return false;
    for (int i = 0; i < num_taps; ++i) {
      const int id = target_layer_ids[size_t(i)];
      const int expected =
          (tap_mode == NemoDFlashTapMode::kReadout) ? id : FirstSublayerOfBlock(id + 1);
      if (id < 0 || (i > 0 && id <= target_layer_ids[size_t(i - 1)])) return false;
      if (tap_mode == NemoDFlashTapMode::kReadout && id > int(kPattern.size())) return false;
      if (tap_mode == NemoDFlashTapMode::kBlockReadout && id >= kNemoBlocks) return false;
      if (tap_sublayer_ids[size_t(i)] != expected) return false;
    }
    for (int i = num_taps; i < kDFlashMaxTaps; ++i) {
      if (target_layer_ids[size_t(i)] != 0 || tap_sublayer_ids[size_t(i)] != 0) return false;
    }
    constexpr float kInf = std::numeric_limits<float>::infinity();
    if (!(rms_norm_eps > 0.0f && rms_norm_eps < kInf) || !(rope_theta > 0.0f && rope_theta < kInf)) return false;
    if (!(output_multiplier > 0.0f && output_multiplier < kInf)) return false;
    if (!(final_logit_softcap >= 0.0f && final_logit_softcap < kInf)) return false;
    if (max_context < block_size) return false;
    if (!allow_synthetic_target) {
      if (hidden != kWidth || vocab != kVocab || max_context > kNemoContext) return false;
    }
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    if (int64_t(q_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(kv_heads) * int64_t(head_dim) > kMaxInt) return false;
    if (int64_t(num_taps) * int64_t(hidden) > kMaxInt) return false;
    if (int64_t(2) * int64_t(conv_taps) * int64_t(hidden / conv_group_size) > kMaxInt) return false;
    return true;
  }

  constexpr bool operator==(const NemoDFlashGeometry&) const = default;
};

// Verified preset 1: tlwu/NemoChonk-Nano-95B-A7B-DFlash2 (560M BF16, readout, causal within block).
inline constexpr NemoDFlashGeometry kNemoDFlashTlwu = {
    .hidden = 3072,
    .layers = 5,
    .q_heads = 16,
    .kv_heads = 2,
    .head_dim = 128,
    .intermediate = 6144,
    .vocab = 262144,
    .block_size = 16,
    .conv_taps = 2,
    .conv_group_size = 16,
    .selector_rank = 256,
    .selector_top_k = 32,
    .mask_token_id = 999,
    .is_causal = true,
    .sliding_window = 2048,
    .global_window = 4096,
    .layer_is_full = {false, false, false, false, false, false, false, false},
    .layer_no_rope = {false, false, false, false, false, false, false, false},
    .tap_mode = NemoDFlashTapMode::kReadout,
    .num_taps = 5,
    .target_layer_ids = {5, 21, 39, 57, 72, 0, 0, 0},
    .tap_sublayer_ids = {5, 21, 39, 57, 72, 0, 0, 0},
    .rms_norm_eps = 1e-6f,
    .rope_theta = 10000.0f,
    .output_multiplier = 1.0f,
    .final_logit_softcap = 0.0f,
    .max_context = 1048576,
};

// Verified preset 2: sh0wie / TensorFold / abliter8-ai (921.7M BF16 or EXL3-8bpw, block_readout, bidirectional).
inline constexpr NemoDFlashGeometry kNemoDFlashBlockReadout = {
    .hidden = 3072,
    .layers = 5,
    .q_heads = 24,
    .kv_heads = 8,
    .head_dim = 128,
    .intermediate = 12288,
    .vocab = 262144,
    .block_size = 16,
    .conv_taps = 4,
    .conv_group_size = 16,
    .selector_rank = 256,
    .selector_top_k = 32,
    .mask_token_id = 999,
    .is_causal = false,
    .sliding_window = 4096,
    .global_window = 4096,
    .layer_is_full = {false, false, false, false, true, false, false, false},
    .layer_no_rope = {false, false, false, false, true, false, false, false},
    .tap_mode = NemoDFlashTapMode::kBlockReadout,
    .num_taps = 5,
    .target_layer_ids = {0, 10, 19, 29, 39, 0, 0, 0},
    .tap_sublayer_ids = {2, 20, 36, 54, 72, 0, 0, 0},
    .rms_norm_eps = 1e-6f,
    .rope_theta = 10000.0f,
    .output_multiplier = 1.0f,
    .final_logit_softcap = 0.0f,
    .max_context = 1048576,
};

static_assert(kNemoDFlashTlwu.IsValid());
static_assert(kNemoDFlashBlockReadout.IsValid());

// ---- Host + device numeric helpers ----------------------------------------------------------------

NEMO_DFLASH_HD inline uint32_t NemoDFlashF32Bits(float x) {
#ifdef __HIP_DEVICE_COMPILE__
  return __float_as_uint(x);
#else
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

NEMO_DFLASH_HD inline float NemoDFlashBitsF32(uint32_t u) {
#ifdef __HIP_DEVICE_COMPILE__
  return __uint_as_float(u);
#else
  float y = 0.0f;
  std::memcpy(&y, &u, sizeof(y));
  return y;
#endif
}

NEMO_DFLASH_HD inline uint16_t NemoDFlashF32ToBf16(float x) {
  uint32_t u = NemoDFlashF32Bits(x);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) return uint16_t((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

NEMO_DFLASH_HD inline float NemoDFlashBf16ToF32(uint16_t b) { return NemoDFlashBitsF32(uint32_t(b) << 16); }

NEMO_DFLASH_HD inline float NemoDFlashRoundBf16(float x) { return NemoDFlashBf16ToF32(NemoDFlashF32ToBf16(x)); }

inline float NemoDFlashRopeInvFreq(float theta, int i, int head_dim) {
  return 1.0f / std::pow(theta, float(2 * i) / float(head_dim));
}

// ---- config.json parser ---------------------------------------------------------------------------

namespace dflash2_detail {

inline int JsonInt(st::Scanner& s, const char* field) {
  const double v = s.Real();
  if (!(v >= double(std::numeric_limits<int>::min()) && v <= double(std::numeric_limits<int>::max())) ||
      v != std::floor(v)) {
    throw std::runtime_error(std::string("nemochonk dflash2: field ") + field + " is not a 32-bit integer");
  }
  return int(v);
}

inline bool JsonBool(st::Scanner& s) {
  const bool t = s.Peek('t');
  if (!t && !s.Peek('f')) throw std::runtime_error("nemochonk dflash2: expected a JSON boolean");
  s.Skip();
  return t;
}

}  // namespace dflash2_detail

inline NemoDFlashGeometry ParseNemoDFlashConfigText(const std::string& text,
                                                    const std::string& origin = "config.json",
                                                    bool allow_synthetic_target = false,
                                                    int global_window_override = 0) {
  NemoDFlashGeometry g{};
  g.output_multiplier = 1.0f;
  g.final_logit_softcap = 0.0f;
  std::set<std::string> seen;

  bool arch_ok = false, act_silu = false, no_bias = false, untied = false;
  bool rope_default = false, have_tap_mode = false, have_layer_types = false;
  bool have_is_causal = false;
  int num_target_layers = -1;
  int draft_vocab_size = -1;
  std::vector<std::string> layer_types;
  std::vector<int64_t> no_rope_layers;

  auto parse_dflash = [&](st::Scanner& sc) {
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str();
      sc.Expect(':');
      if (!seen.insert("dflash." + key).second) {
        throw std::runtime_error("nemochonk dflash2: duplicate dflash_config field " + key);
      }
      if (key == "block_size") g.block_size = dflash2_detail::JsonInt(sc, "block_size");
      else if (key == "conv_group_size") g.conv_group_size = dflash2_detail::JsonInt(sc, "conv_group_size");
      else if (key == "conv_kernel_size") g.conv_taps = dflash2_detail::JsonInt(sc, "conv_kernel_size");
      else if (key == "output_multiplier") g.output_multiplier = float(sc.Real());
      else if (key == "final_logit_softcapping") g.final_logit_softcap = float(sc.Real());
      else if (key == "mask_token_id") g.mask_token_id = dflash2_detail::JsonInt(sc, "mask_token_id");
      else if (key == "selector_rank") g.selector_rank = dflash2_detail::JsonInt(sc, "selector_rank");
      else if (key == "selector_top_k") g.selector_top_k = dflash2_detail::JsonInt(sc, "selector_top_k");
      else if (key == "is_causal") {
        g.is_causal = dflash2_detail::JsonBool(sc);
        have_is_causal = true;
      } else if (key == "tap_mode") {
        const std::string tm = sc.Str();
        if (tm == "readout") g.tap_mode = NemoDFlashTapMode::kReadout;
        else if (tm == "block_readout") g.tap_mode = NemoDFlashTapMode::kBlockReadout;
        else throw std::runtime_error("nemochonk dflash2: unsupported tap_mode: " + tm);
        have_tap_mode = true;
      } else if (key == "target_layer_ids") {
        const auto arr = sc.IntArray();
        if (arr.empty() || arr.size() > size_t(kDFlashMaxTaps)) {
          throw std::runtime_error("nemochonk dflash2: target_layer_ids count out of range");
        }
        g.num_taps = int(arr.size());
        for (size_t i = 0; i < arr.size(); ++i) {
          if (arr[i] < 0 || arr[i] > int64_t(std::numeric_limits<int>::max())) {
            throw std::runtime_error("nemochonk dflash2: target_layer_ids entry out of range");
          }
          g.target_layer_ids[i] = int(arr[i]);
        }
      } else {
        sc.Skip();
      }
      sc.Separator('}');
    }
    sc.Expect('}');
  };

  auto parse_rope = [&](st::Scanner& sc) {
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str();
      sc.Expect(':');
      if (!seen.insert("rope_parameters." + key).second) {
        throw std::runtime_error("nemochonk dflash2: duplicate rope_parameters field " + key);
      }
      if (key == "rope_theta") g.rope_theta = float(sc.Real());
      else if (key == "rope_type") rope_default = (sc.Str() == "default");
      else throw std::runtime_error("nemochonk dflash2: unsupported rope_parameters field " + key);
      sc.Separator('}');
    }
    sc.Expect('}');
  };

  st::Scanner s(text, origin, /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    s.Expect(':');
    if (!seen.insert(key).second) throw std::runtime_error("nemochonk dflash2: duplicate field " + key);
    if (key == "architectures") {
      s.Expect('[');
      while (!s.Peek(']')) {
        if (s.Str() == "DFlash2DraftModel") arch_ok = true;
        s.Separator(']');
      }
      s.Expect(']');
    } else if (key == "dflash_config") parse_dflash(s);
    else if (key == "rope_parameters") parse_rope(s);
    else if (key == "layer_types") {
      have_layer_types = true;
      s.Expect('[');
      while (!s.Peek(']')) {
        layer_types.push_back(s.Str());
        s.Separator(']');
      }
      s.Expect(']');
    } else if (key == "no_rope_layers") {
      no_rope_layers = s.IntArray();
    } else if (key == "hidden_size") g.hidden = dflash2_detail::JsonInt(s, "hidden_size");
    else if (key == "num_hidden_layers") g.layers = dflash2_detail::JsonInt(s, "num_hidden_layers");
    else if (key == "num_attention_heads") g.q_heads = dflash2_detail::JsonInt(s, "num_attention_heads");
    else if (key == "num_key_value_heads") g.kv_heads = dflash2_detail::JsonInt(s, "num_key_value_heads");
    else if (key == "head_dim") g.head_dim = dflash2_detail::JsonInt(s, "head_dim");
    else if (key == "intermediate_size") g.intermediate = dflash2_detail::JsonInt(s, "intermediate_size");
    else if (key == "vocab_size") g.vocab = dflash2_detail::JsonInt(s, "vocab_size");
    else if (key == "draft_vocab_size") draft_vocab_size = dflash2_detail::JsonInt(s, "draft_vocab_size");
    else if (key == "max_position_embeddings") g.max_context = dflash2_detail::JsonInt(s, "max_position_embeddings");
    else if (key == "rms_norm_eps") g.rms_norm_eps = float(s.Real());
    else if (key == "rope_theta") {
      g.rope_theta = float(s.Real());
      rope_default = true;
    } else if (key == "sliding_window") g.sliding_window = dflash2_detail::JsonInt(s, "sliding_window");
    else if (key == "num_target_layers") num_target_layers = dflash2_detail::JsonInt(s, "num_target_layers");
    else if (key == "is_causal") {
      const bool v = dflash2_detail::JsonBool(s);
      if (!have_is_causal) g.is_causal = v;
      have_is_causal = true;
    } else if (key == "attention_bias") no_bias = !dflash2_detail::JsonBool(s);
    else if (key == "tie_word_embeddings") untied = !dflash2_detail::JsonBool(s);
    else if (key == "hidden_act") act_silu = (s.Str() == "silu");
    else s.Skip();
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  auto require = [&](bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("nemochonk dflash2: unsupported config: ") + what);
  };
  require(arch_ok, "architectures must list DFlash2DraftModel");
  require(have_tap_mode, "dflash_config.tap_mode must be readout or block_readout");
  require(act_silu, "hidden_act must be silu");
  require(no_bias, "attention_bias must be false");
  require(untied, "tie_word_embeddings must be false");
  require(rope_default, "rope_parameters.rope_type must be default");
  require(draft_vocab_size < 0 || draft_vocab_size == g.vocab, "draft_vocab_size must match vocab_size");
  require(g.layers > 0 && g.layers <= kDFlashMaxLayers, "num_hidden_layers out of range");

  if (have_layer_types) {
    require(int(layer_types.size()) == g.layers, "layer_types length must match num_hidden_layers");
    for (int l = 0; l < g.layers; ++l) {
      if (layer_types[size_t(l)] == "full_attention") g.layer_is_full[size_t(l)] = true;
      else if (layer_types[size_t(l)] == "sliding_attention") g.layer_is_full[size_t(l)] = false;
      else throw std::runtime_error("nemochonk dflash2: unsupported layer_type " + layer_types[size_t(l)]);
    }
  }
  for (int64_t idx : no_rope_layers) {
    require(idx >= 0 && idx < int64_t(g.layers), "no_rope_layers entry out of range");
    g.layer_no_rope[size_t(idx)] = true;
  }

  const int expected_target_layers =
      (g.tap_mode == NemoDFlashTapMode::kReadout) ? int(kPattern.size()) : kNemoBlocks;
  require(num_target_layers == expected_target_layers, "num_target_layers does not match tap_mode");

  const int base_global = std::max(g.sliding_window, kDFlashDefaultGlobalWindow);
  g.global_window = global_window_override > 0
                        ? std::clamp(global_window_override, g.block_size, kDFlashMaxGlobalWindow)
                        : std::min(base_global, std::max(g.block_size, g.max_context));

  require(g.ResolveTapSublayers(), "failed to resolve target_layer_ids");
  require(g.IsValid(allow_synthetic_target), "geometry failed validation");
  return g;
}

inline NemoDFlashGeometry ParseNemoDFlashConfigJson(const std::string& path, bool allow_synthetic_target = false,
                                                    int global_window_override = 0) {
  constexpr size_t kMaxConfigBytes = 1ULL << 20;
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("nemochonk dflash2: cannot open " + path);
  std::string text;
  char buf[4096];
  while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
    const size_t got = static_cast<size_t>(f.gcount());
    if (text.size() + got > kMaxConfigBytes) {
      throw std::runtime_error("nemochonk dflash2: config.json exceeds 1 MiB limit: " + path);
    }
    text.append(buf, got);
  }
  return ParseNemoDFlashConfigText(text, path, allow_synthetic_target, global_window_override);
}

inline constexpr int kDFlashAttnSplits = 5;      // Base split-K partitions (240 WGs = 6x40 CUs on L0..3)
inline constexpr int kDFlashAttnMaxSplits = 15;  // Max split-K partitions (360 WGs = 9x40 CUs on L4 long-window)

// Adapted from SGLang #58863: scale split-KV partitions for long-window single-slot draft attention while
// keeping exact 40-CU wave multiples (5/10/15) and HIP-Graph-static grid dimensions.
constexpr int ResolveDraftAttnSplits(int num_slots, int q_heads, int q_rows, int window) noexcept {
  (void)q_heads;
  if (num_slots > 1) return kDFlashAttnSplits;
  if (q_rows <= 8) {
    if (window > 8192) return 15;
    if (window >= 4096) return 10;
    return kDFlashAttnSplits;
  }
  return window > 4096 ? 10 : kDFlashAttnSplits;
}

}  // namespace crucible::nemochonk
