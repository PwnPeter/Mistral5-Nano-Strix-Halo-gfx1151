// SPDX-License-Identifier: Apache-2.0
//
// Portions of BatchVerifyPlanner and marginal-utility draft allocation are adapted from
// gufo-org/gufo (MIT License, Copyright (c) gufo contributors,
// src/models/nemochonk_nano/nemochonk_coupled.{hpp,cpp}).
// Runtime-measured adaptive DFlash-2 width planning is adapted from
// jaedync/crucible-strix-halo (#612, Apache-2.0, engine/model/muse_glimmer/verify_plan.h).
// Per-request ragged batched DFlash-2 calibration and packing are adapted from
// jaedync/crucible-strix-halo (#755/#756, Apache-2.0) and
// franzmoca/muse-glimmer-gufo-extension (MIT License, draft_policy.cpp).
#pragma once

#include "long_ctx_arbiter.h"
#include "model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace crucible::nemochonk {

// ---- Runtime-Measured Adaptive DFlash-2 Verification Width (adapted from #612) ----
// Tracks recent accepted DFlash-2 draft prefixes per slot (excluding anchor and bonus token)
// and actual measured pass times per verification cap (3, 7, wide) so Strix Halo UMA
// automatically shrinks verify width on low-acceptance prose/100K turns while preserving
// full 15-token blocks on high-acceptance code/JSON turns. Default ON (exact mode stays fixed).
struct NemoDraftHistory {
  static constexpr int kProbeAfter = 8;
  int prefix[4]{};
  int samples = 0;
  int narrow_steps = 0;
  int last_narrow_cap = 0;

  void Reset() noexcept {
    prefix[0] = prefix[1] = prefix[2] = prefix[3] = 0;
    samples = 0;
    narrow_steps = 0;
    last_narrow_cap = 0;
  }

  bool ProbeDue() const noexcept { return samples < 4 || narrow_steps >= kProbeAfter; }

  void Observe(int accepted, int narrow_cap) noexcept {
    if (accepted < 0) accepted = 0;
    // If a wide probe beats the old narrow cap, refill the window at full width.
    if (!narrow_cap && last_narrow_cap && accepted > last_narrow_cap) samples = 0;
    last_narrow_cap = narrow_cap;
    prefix[3] = prefix[2];
    prefix[2] = prefix[1];
    prefix[1] = prefix[0];
    prefix[0] = accepted;
    samples = std::min(samples + 1, 4);
    narrow_steps = narrow_cap ? std::min(narrow_steps + 1, kProbeAfter) : 0;
  }
};

struct NemoDraftCosts {
  static constexpr int kMaxCap = dflash::kBlockRows - 1;  // 15
  double seconds[kMaxCap + 1]{};
  int age[kMaxCap + 1]{};

  void Reset() noexcept {
    for (int i = 0; i <= kMaxCap; ++i) {
      seconds[i] = 0.0;
      age[i] = 0;
    }
  }

  void Observe(int cap, double elapsed) noexcept {
    if (cap < 1 || cap > kMaxCap || !(elapsed > 0.0) || !std::isfinite(elapsed)) return;
    age[cap] = 0;
    for (int k : {7, 3}) {
      if (k != cap && seconds[k] > 0.0 && ++age[k] >= 64) seconds[k] = 0.0;
    }
    double& cost = seconds[cap];
    cost = (cost == 0.0) ? elapsed : cost + (elapsed - cost) * 0.25;
  }
};

struct NemoDraftWidth {
  static constexpr int kMaxCap = dflash::kBlockRows - 1;  // 15
  int wide = 0;
  int tokens = 0;
  int tokens7 = 0;
  int tokens3 = 0;
  int sustained = kMaxCap;
  bool probe = false;

  void Include(const NemoDraftHistory& h, int limit) noexcept {
    limit = std::clamp(limit, 1, kMaxCap);
    wide = std::max(wide, limit);
    probe |= h.ProbeDue();
    for (int n : h.prefix) {
      tokens += 1 + std::min(n, limit);
      tokens7 += 1 + std::min(n, 7);
      tokens3 += 1 + std::min(n, 3);
    }
    const int recent = std::min(h.prefix[0], h.prefix[1]);
    if (recent < limit) sustained = std::min(sustained, recent);
  }

  int Cap(const NemoDraftCosts& costs) const noexcept {
    if (wide <= 0) return kMaxCap;
    if (probe || !(costs.seconds[wide] > 0.0)) return wide;
    // Favor wide within 10% margin to absorb timer jitter and unseen long continuations.
    int best = wide;
    double rate = 1.10 * double(tokens) / costs.seconds[wide];
    for (int k : {7, 3}) {
      if (k >= wide || sustained >= k) continue;
      if (!(costs.seconds[k] > 0.0)) return k;
      const double candidate = double(k == 7 ? tokens7 : tokens3) / costs.seconds[k];
      if (candidate > rate) {
        rate = candidate;
        best = k;
      }
    }
    return best;
  }
};

// ---- Multi-Session Marginal-Utility BatchVerifyPlanner (adapted from gufo MIT) ----
// Allocates speculative verify rows across 1..kMaxVerifyBatch concurrent sessions
// (heterogeneous copy-drafted, MTP, or DFlash-2 chains) by ranking every candidate draft
// globally on reach probability and maximizing (expected_tokens * token_ms - pass_ms(rows)).
inline float LogisticLeadAccept(float lead, int step, float slot_ema = kDraftRateStart) noexcept {
  if (!(lead >= 0.0f) || !std::isfinite(lead)) return 0.0f;
  // Convert top-2 logit margin into calibrated step acceptance probability on native BF16+MXFP4.
  const float bar = kNativeBar * SlotDraftBar(slot_ema);
  const float centered = lead - (1.35f + 0.55f * float(step)) * bar;
  const float z = std::clamp(0.85f * centered, -10.0f, 10.0f);
  return 1.0f / (1.0f + std::exp(-z));
}

class BatchVerifyPlanner {
 public:
  static constexpr int kMaxVerifyBatch = 16;
  static constexpr int kMaxBatchRows = 32;
  static constexpr int kMaxVerifyRows = 16;
  static constexpr float kFoundDraft = 0.88f;

  // Measured gfx1151 UMA relative pass costs (ms) for 1..16 sessions x 1..32 rows.
  // Recalibrated for RaBitQ ScreenHead + 16/20-WGP ExpertQueue + LoadOnce decode.
  static constexpr float PassMs(int sessions, int rows) noexcept {
    if (sessions < 1) sessions = 1;
    if (sessions > kMaxVerifyBatch) sessions = kMaxVerifyBatch;
    if (rows < sessions) rows = sessions;
    if (rows > kMaxBatchRows) rows = kMaxBatchRows;
    if constexpr (kWave18VerifyPlanV2) {
      const float base = 14.4f + 2.65f * float(sessions);
      const float extra_rows = float(rows - sessions);
      const float slope = sessions <= 4 ? 1.75f : (sessions <= 8 ? 1.55f : 1.35f);
      return base + slope * extra_rows;
    }
    const float base = 15.8f + 3.15f * float(sessions);
    const float extra_rows = float(rows - sessions);
    const float slope = sessions <= 4 ? 2.15f : (sessions <= 8 ? 1.85f : 1.55f);
    return base + slope * extra_rows;
  }

  static constexpr float TokenMs(int sessions) noexcept {
    constexpr float kTable[kMaxVerifyBatch] = {
        8.2f, 7.6f, 6.8f, 6.2f, 5.7f, 5.5f, 5.4f, 5.0f,
        4.6f, 4.5f, 4.4f, 4.3f, 4.3f, 4.2f, 4.2f, 4.1f};
    const int idx = std::clamp(sessions, 1, kMaxVerifyBatch) - 1;
    return kTable[idx];
  }

  static constexpr float RowMarginalMs(int sessions) noexcept {
    if constexpr (kWave18VerifyPlanV2) {
      return sessions <= 8 ? 1.75f : 1.45f;
    }
    return sessions <= 8 ? 2.15f : 1.65f;
  }

  BatchVerifyPlanner(int sessions, std::span<const int> max_drafts, int row_budget = kPackedRows)
      : sessions_(sessions),
        row_budget_(std::clamp(row_budget, sessions, kMaxBatchRows)),
        lanes_(max_drafts.size()) {
    if (sessions < 1 || sessions > kMaxVerifyBatch || max_drafts.size() > size_t(sessions))
      throw std::logic_error("nemochonk: invalid BatchVerifyPlanner session count");
    for (size_t l = 0; l < lanes_.size(); ++l) {
      lanes_[l].max = std::clamp(max_drafts[l], 0, kMaxVerifyRows - 1);
    }
  }

  // Register a lane whose drafts came from prompt/view copy lookup (zero GPU draft cost).
  void Found(size_t l, int drafts, bool keep_all = false) {
    if (l >= lanes_.size()) throw std::out_of_range("nemochonk: planner lane out of range");
    auto& lane = lanes_[l];
    lane.open = false;
    const int n = std::min(std::max(0, drafts), lane.max);
    float reach = 1.0f;
    for (int i = 0; i < n; ++i) {
      reach *= kFoundDraft;
      lane.reach.push_back(reach);
      if (keep_all && sessions_ + kept_ < row_budget_) {
        lane.keep = int(lane.reach.size());
        ++kept_;
      }
      ++drafted_;
    }
  }

  bool Worth(size_t l, float p) const noexcept {
    if (l >= lanes_.size() || sessions_ + kept_ >= row_budget_) return false;
    return lanes_[l].Last() * p * TokenMs(sessions_) > RowMarginalMs(sessions_);
  }

  void Add(size_t l, float p, bool keep = false) {
    if (l >= lanes_.size()) throw std::out_of_range("nemochonk: planner lane out of range");
    auto& lane = lanes_[l];
    if (int(lane.reach.size()) >= lane.max) return;
    if (keep && sessions_ + kept_ >= row_budget_)
      throw std::logic_error("nemochonk: kept drafts exceed batch row budget");
    const float clamped_p = std::clamp(p, 0.0f, 1.0f);
    lane.reach.push_back(lane.Last() * clamped_p);
    if (keep) {
      lane.keep = int(lane.reach.size());
      ++kept_;
    }
    ++drafted_;
  }

  // Returns the optimal verified draft count per lane maximizing expected tokens per ms.
  std::vector<int> Choose() const {
    std::vector<int> drafts(lanes_.size(), 0);
    int rows = sessions_;
    struct Candidate {
      float reach;
      int index;
      size_t lane;
    };
    std::vector<Candidate> rest;
    rest.reserve(size_t(drafted_));
    for (size_t l = 0; l < lanes_.size(); ++l) {
      drafts[l] = lanes_[l].keep;
      rows += drafts[l];
      for (int i = drafts[l]; i < int(lanes_[l].reach.size()); ++i) {
        rest.push_back({lanes_[l].reach[size_t(i)], i, l});
      }
    }
    // Because reach is monotonically non-increasing within each lane, sorting descending by
    // reach guarantees every prefix of `rest` forms a valid prefix of every lane's drafts.
    std::stable_sort(rest.begin(), rest.end(), [](const Candidate& a, const Candidate& b) {
      return a.reach != b.reach ? a.reach > b.reach : a.index < b.index;
    });
    const float tok_ms = TokenMs(sessions_);
    float tokens = 0.0f;
    float best = -PassMs(sessions_, rows);
    size_t take = 0;
    for (size_t i = 0; i < rest.size() && rows + int(i) < row_budget_; ++i) {
      tokens += rest[i].reach;
      const float value = tokens * tok_ms - PassMs(sessions_, rows + int(i) + 1);
      if (value > best) {
        best = value;
        take = i + 1;
      }
    }
    for (size_t i = 0; i < take; ++i) ++drafts[rest[i].lane];
    return drafts;
  }

  int RowBudget() const noexcept { return row_budget_; }
  int Sessions() const noexcept { return sessions_; }

 private:
  struct Lane {
    int max = 0;
    int keep = 0;
    bool open = true;
    std::vector<float> reach;
    float Last() const noexcept { return reach.empty() ? 1.0f : reach.back(); }
  };
  int sessions_ = 1;
  int row_budget_ = kPackedRows;
  int kept_ = 0;
  int drafted_ = 0;
  std::vector<Lane> lanes_;
};

inline int PlanSlotDraftWidth(bool exact, std::span<const int> active_slots, std::span<const int> limits,
                              const std::array<NemoDraftCosts, kMaxSlots>& costs,
                              auto&& history_at) noexcept {
  if (exact || active_slots.empty() || active_slots.size() != limits.size()) {
    int w = 1;
    for (int lim : limits) w = std::max(w, lim);
    return w;
  }
  NemoDraftWidth plan{};
  for (size_t i = 0; i < active_slots.size(); ++i) {
    if (const auto* h = history_at(active_slots[i])) {
      plan.Include(*h, limits[i]);
    } else {
      plan.wide = std::max(plan.wide, limits[i]);
      plan.probe = true;
    }
  }
  return plan.Cap(costs[std::min<size_t>(active_slots.size(), kMaxSlots) - 1]);
}

inline void ObserveSlotDraftWidth(bool exact, int active_count, NemoDraftHistory* h,
                                  std::array<NemoDraftCosts, kMaxSlots>& costs, int accepted, int used_cap,
                                  int max_cap, double elapsed_sec) noexcept {
  if (exact || active_count < 1 || !h) return;
  h->Observe(accepted, (used_cap > 0 && used_cap < max_cap) ? used_cap : 0);
  costs[std::min<size_t>(size_t(active_count), kMaxSlots) - 1].Observe(used_cap, elapsed_sec);
}

// ---- Per-Request Ragged Batched DFlash-2 Verification Packing (adapted from #755/#756) ----
// Learns per-slot conditional match probabilities in 4 confidence bins (censored on first mismatch)
// and allocates heterogeneous verification widths across B=2..8 lanes while strictly enforcing BOTH:
//   1. Total target verify row budget: active_sessions + reserved_lookup_drafts + sum(widths) <= row_budget
//   2. Per-slot batched window cap: width[l] <= min(lane_cap, kLookupRows - 1) (<= 7 drafts + anchor = 8 rows)
// Default ON in fast batched DFlash-2 mode; disabled in CRUCIBLE_EXACT=1.
struct NemoDFlashCalibration {
  struct Bin {
    int hits = 0;
    int trials = 0;
  };
  Bin bins[4]{};

  void Reset() noexcept {
    for (auto& b : bins) b = {};
  }

  static constexpr bool ValidConfidence(float q) noexcept {
    return std::isfinite(q) && q > 0.0f && q <= 1.0f;
  }

  static constexpr int Bucket(float q) noexcept {
    return q >= 0.75f ? 3 : q >= 0.50f ? 2 : q >= 0.25f ? 1 : 0;
  }

  double Predict(float q) const noexcept {
    if (!ValidConfidence(q)) return 0.0;
    const auto& bin = bins[Bucket(q)];
    return (double(bin.hits) + 1.0 + 6.0 * double(q)) / (double(bin.trials) + 8.0);
  }

  void Observe(std::span<const float> confidence, int accepted) noexcept {
    const int n = int(confidence.size());
    const int limit = std::clamp(accepted, 0, n);
    for (int i = 0; i < n && i <= limit; ++i) {
      const float q = confidence[size_t(i)];
      if (!ValidConfidence(q)) break;
      auto& bin = bins[Bucket(q)];
      ++bin.trials;
      bin.hits += (i < limit) ? 1 : 0;
    }
  }
};

struct NemoRaggedDFlashPlan {
  static constexpr int kMaxLanes = kMaxSlots;
  static constexpr int kMaxDraftsPerLane = kLookupRows - 1;  // 7 (Window::input[8], kGdpWindowRows=8)
  using Widths = std::array<int, kMaxLanes>;

  double prefix[kMaxLanes][kMaxDraftsPerLane + 1]{};
  int lane_cap[kMaxLanes]{};

  static double LookupExpectedTokens(int lookup_drafts) noexcept {
    double expected = 0.0, reach = 1.0;
    const int n = std::clamp(lookup_drafts, 0, kMaxDraftsPerLane);
    for (int i = 0; i < n; ++i) {
      reach *= double(BatchVerifyPlanner::kFoundDraft);
      expected += reach;
    }
    return expected;
  }

  void Include(int lane, const NemoDFlashCalibration& cal, std::span<const float> probs, int max_drafts) noexcept {
    if (lane < 0 || lane >= kMaxLanes) return;
    const int cap = std::clamp(max_drafts, 0, std::min<int>(int(probs.size()), kMaxDraftsPerLane));
    double p = 1.0;
    int valid = 0;
    for (int i = 0; i < cap; ++i) {
      const float q = probs[size_t(i)];
      if (!NemoDFlashCalibration::ValidConfidence(q)) break;
      p *= cal.Predict(q);
      prefix[lane][i] = p;
      valid = i + 1;
    }
    lane_cap[lane] = valid;
  }

  Widths Choose(int active_sessions, int neural_lanes, int row_budget, int reserved_lookup_drafts = 0,
                double reserved_lookup_expected = 0.0) const noexcept {
    Widths widths{}, best{};
    if (active_sessions < 1 || active_sessions > kPackedRows || neural_lanes < 1 || row_budget < active_sessions)
      return widths;
    const int n_lanes = std::min(neural_lanes, kMaxLanes);
    const int clamped_budget = std::min(row_budget, kPackedRows);
    const int avail_after_active = clamped_budget - active_sessions;
    const int reserved = std::clamp(reserved_lookup_drafts, 0, avail_after_active);
    const int base_rows = active_sessions + reserved;
    if (base_rows >= clamped_budget) return widths;

    double expected = double(active_sessions) + std::max(0.0, reserved_lookup_expected);
    double best_rate = expected / double(BatchVerifyPlanner::PassMs(active_sessions, base_rows));
    for (int rows = base_rows + 1; rows <= clamped_budget; ++rows) {
      int best_lane = -1;
      double best_gain = 0.0;
      for (int l = 0; l < n_lanes; ++l) {
        const int w = widths[size_t(l)];
        if (w >= lane_cap[l]) continue;
        const double g = prefix[l][w];
        if (g > best_gain) {
          best_gain = g;
          best_lane = l;
        }
      }
      if (best_lane < 0) break;
      ++widths[size_t(best_lane)];
      expected += best_gain;
      const double rate = expected / double(BatchVerifyPlanner::PassMs(active_sessions, rows));
      if (rate > best_rate) {
        best_rate = rate;
        best = widths;
      }
    }
    return best;
  }
};

}  // namespace crucible::nemochonk
