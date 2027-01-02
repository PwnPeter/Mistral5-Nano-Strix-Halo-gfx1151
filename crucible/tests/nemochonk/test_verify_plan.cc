// SPDX-License-Identifier: Apache-2.0
// Host unit tests for NemoDraftWidth (#612) and BatchVerifyPlanner (gufo MIT).
#include "../../engine/model/nemochonk/verify_plan.h"
#include "../../engine/model/nemochonk/final_rows.h"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace crucible::nemochonk;

static void TestAdaptiveDFlashWidth() {
  NemoDraftHistory h{};
  NemoDraftCosts costs{};
  // Initial probe must request full width until 4 samples and wide cost exist.
  {
    NemoDraftWidth w{};
    w.Include(h, 15);
    assert(w.Cap(costs) == 15);
  }
  // Feed 4 low-acceptance prose steps (accepted = 1 token) at wide cost 30ms.
  for (int i = 0; i < 4; ++i) {
    h.Observe(1, 0);
    costs.Observe(15, 0.030);
  }
  // Next query should probe unmeasured width 7 first.
  {
    NemoDraftWidth w{};
    w.Include(h, 15);
    assert(w.Cap(costs) == 7);
  }
  costs.Observe(7, 0.022);
  // Next query should probe unmeasured width 3.
  {
    NemoDraftWidth w{};
    w.Include(h, 15);
    assert(w.Cap(costs) == 3);
  }
  costs.Observe(3, 0.017);
  // With accepted=1, width 3 gives (2/0.017=117.6 tok/s) vs wide (1.10*2/0.030=73.3) -> picks 3!
  {
    NemoDraftWidth w{};
    w.Include(h, 15);
    assert(w.Cap(costs) == 3);
  }
  // After 8 narrow steps, periodic probe forces a wide re-check.
  for (int i = 0; i < 8; ++i) h.Observe(1, 3);
  {
    NemoDraftWidth w{};
    w.Include(h, 15);
    assert(w.Cap(costs) == 15);
  }
  // High-acceptance code steps keep full width 15.
  for (int i = 0; i < 4; ++i) h.Observe(12, 0);
  {
    NemoDraftWidth w{};
    w.Include(h, 15);
    assert(w.Cap(costs) == 15);
  }
}

static void TestBatchVerifyPlanner() {
  // 4 sessions, row budget 16: lane 0 has high-confidence code drafts, lane 1 low-confidence prose,
  // lane 2 has a 4-token PromptViews copy hit, lane 3 medium drafts.
  const int caps[4] = {3, 3, 4, 3};
  BatchVerifyPlanner p(4, caps, 16);
  p.Found(2, 4, true);  // 4 copy tokens kept -> 4 + 4 = 8 rows used, 8 rows remaining
  p.Add(0, 0.95f);
  p.Add(0, 0.92f);
  p.Add(0, 0.90f);
  p.Add(1, 0.10f);  // low prob: should NOT steal a row!
  p.Add(1, 0.10f);
  p.Add(3, 0.85f);
  p.Add(3, 0.50f);
  const auto chosen = p.Choose();
  assert(chosen.size() == 4);
  assert(chosen[2] == 4);   // kept copy hit intact
  assert(chosen[0] == 3);   // high-confidence code lane gets all 3
  assert(chosen[1] == 0);   // low-confidence prose lane gets 0
  assert(chosen[3] >= 1);   // medium lane gets at least 1st draft
  const int total_rows = 4 + chosen[0] + chosen[1] + chosen[2] + chosen[3];
  assert(total_rows <= 16);

  // Verify 16-session scaling works cleanly (excised static 4-slot ceiling).
  std::vector<int> caps16(16, 1);
  BatchVerifyPlanner p16(16, caps16, 32);
  for (size_t i = 0; i < 16; ++i) p16.Add(i, i < 8 ? 0.90f : 0.15f);
  const auto c16 = p16.Choose();
  int sum_hi = 0, sum_lo = 0;
  for (size_t i = 0; i < 8; ++i) sum_hi += c16[i];
  for (size_t i = 8; i < 16; ++i) sum_lo += c16[i];
  assert(sum_hi == 8 && sum_lo == 0);
}

static void TestFinalRowsDirectFp8() {
  assert(!final_rows::UseAttendNativeWide(false, 32768));
  assert(!final_rows::UseAttendNativeWide(true, 16384));
  assert(final_rows::UseAttendNativeWide(true, 16385));
  assert(!final_rows::UseAttendWide(true, true, true, 16384, 32768));
  assert(!final_rows::UseAttendWide(true, false, true, 16383, 32768));
  assert(final_rows::UseAttendWide(true, false, true, 16384, 32768));
}

static void TestRaggedDFlashPlan() {
  // 1. Calibration updates only up to first mismatch (censored tail) and ignores invalid scores.
  NemoDFlashCalibration cal{};
  const float obs[] = {0.92f, 0.55f, 0.15f};
  cal.Observe(obs, 1);
  assert(cal.Predict(0.92f) > NemoDFlashCalibration{}.Predict(0.92f));
  assert(cal.Predict(0.55f) < NemoDFlashCalibration{}.Predict(0.55f));
  assert(cal.Predict(0.15f) == NemoDFlashCalibration{}.Predict(0.15f));  // censored
  const float bad[] = {0.90f, std::numeric_limits<float>::quiet_NaN(), 0.90f};
  NemoDFlashCalibration cal_bad{};
  cal_bad.Observe(bad, 3);
  assert(cal_bad.bins[3].trials == 1 && cal_bad.bins[3].hits == 1);
  cal.Reset();
  assert(cal.Predict(0.92f) == NemoDFlashCalibration{}.Predict(0.92f));

  // 2. C4 heterogeneous allocation within native DecodeRows() = 16 AND per-slot cap <= 7:
  // 1 high-confidence code lane (7 drafts @ 0.98) + 3 low-confidence prose lanes (0.05).
  // Cold prior gives 6 drafts (2x uniform C4's 3); calibrated high-acceptance code lane expands to all 7!
  std::array<float, 7> high{}, low{};
  high.fill(0.98f);
  low.fill(0.05f);
  {
    NemoRaggedDFlashPlan plan{};
    NemoDFlashCalibration fresh{};
    plan.Include(0, fresh, high, 7);
    plan.Include(1, fresh, low, 7);
    plan.Include(2, fresh, low, 7);
    plan.Include(3, fresh, low, 7);
    const auto w = plan.Choose(/*active_sessions=*/4, /*neural_lanes=*/4, /*row_budget=*/16);
    assert(w[0] == 6 && w[1] == 0 && w[2] == 0 && w[3] == 0);
    assert(4 + w[0] + w[1] + w[2] + w[3] <= 16);

    NemoDFlashCalibration hot{};
    for (int step = 0; step < 3; ++step) hot.Observe(high, 7);
    NemoRaggedDFlashPlan cal_plan{};
    cal_plan.Include(0, hot, high, 7);
    cal_plan.Include(1, fresh, low, 7);
    cal_plan.Include(2, fresh, low, 7);
    cal_plan.Include(3, fresh, low, 7);
    const auto cw = cal_plan.Choose(4, 4, 16);
    assert(cw[0] == 7 && cw[1] == 0 && cw[2] == 0 && cw[3] == 0);
    assert(4 + cw[0] + cw[1] + cw[2] + cw[3] <= 16);
  }

  // 3. Two-dimensional P0 budget: lookup reservation BEFORE neural allocation + strict <= 16 total & <= 7 per lane.
  {
    NemoRaggedDFlashPlan plan{};
    NemoDFlashCalibration fresh{};
    for (int l = 0; l < 3; ++l) plan.Include(l, fresh, high, 7);
    // 4 active sessions, 1 lookup lane already took 6 drafts (base = 4 + 6 = 10, leaving 6 rows for 3 neural lanes).
    const auto w = plan.Choose(4, 3, 16, /*reserved_lookup_drafts=*/6,
                               NemoRaggedDFlashPlan::LookupExpectedTokens(6));
    const int sum = w[0] + w[1] + w[2];
    assert(sum <= 6 && 4 + 6 + sum <= 16);
    for (int l = 0; l < 3; ++l) assert(w[l] <= 7);
    assert(sum == 6);  // All 6 remaining rows used by high-confidence neural lanes.
  }

  // 4. C8 native DecodeRows() = 16: 2 high-confidence lanes steal unused rows from 6 uncertain lanes!
  {
    NemoRaggedDFlashPlan plan{};
    NemoDFlashCalibration fresh{};
    for (int l = 0; l < 8; ++l) plan.Include(l, fresh, l < 2 ? high : low, 7);
    const auto w = plan.Choose(8, 8, 16);
    int sum = 0;
    for (int l = 0; l < 8; ++l) {
      assert(w[l] <= 7);
      sum += w[l];
    }
    assert(8 + sum <= 16);
    assert(w[0] == 4 && w[1] == 4);  // 4 drafts each (vs 1 in uniform C8!)
    for (int l = 2; l < 8; ++l) assert(w[l] == 0);
  }

  // 5. Invalid/NaN/zero/negative sentinel confidence terminates only that lane's eligible prefix,
  // even when the low-confidence bin was heavily trained with positive hits (P1-03).
  {
    NemoRaggedDFlashPlan plan{};
    NemoDFlashCalibration trained{};
    const float low_ok[] = {0.22f};
    for (int i = 0; i < 70; ++i) trained.Observe(low_ok, 1);
    assert(trained.Predict(0.0f) == 0.0);
    assert(trained.Predict(-1.0f) == 0.0);
    const float zero_sentinel[] = {0.0f, 0.98f};
    const float neg_sentinel[] = {-1.0f, 0.98f};
    const float partial[] = {0.98f, std::numeric_limits<float>::quiet_NaN(), 0.98f};
    plan.Include(0, trained, partial, 3);
    plan.Include(1, trained, high, 5);
    plan.Include(2, trained, zero_sentinel, 2);
    plan.Include(3, trained, neg_sentinel, 2);
    const auto w = plan.Choose(4, 4, 16);
    assert(w[0] == 1 && w[1] == 5 && w[2] == 0 && w[3] == 0);
  }

  // 6. Extreme / out-of-range inputs never violate clamp preconditions or overflow signed addition (P0-04).
  {
    NemoRaggedDFlashPlan plan{};
    NemoDFlashCalibration fresh{};
    plan.Include(0, fresh, high, 7);
    const auto bad_active = plan.Choose(33, 1, 32);
    assert(bad_active[0] == 0);
    const auto bad_budget = plan.Choose(4, 1, 3);
    assert(bad_budget[0] == 0);
    const auto huge_res = plan.Choose(2, 1, 16, std::numeric_limits<int>::max(), 100.0);
    assert(huge_res[0] == 0);
  }

  // 7. BatchDFlashDepth preserves uniform cap (exact/non-ragged) and allows up to min(kLookupRows-1, rows-active).
  assert(BatchDFlashDepth(4, 16, false) == 3);
  assert(BatchDFlashDepth(4, 16, true) == 7);
  assert(BatchDFlashDepth(8, 16, false) == 1);
  assert(BatchDFlashDepth(8, 16, true) == 7);
  assert(BatchDFlashDepth(8, 12, true) == 4);
}

int main() {
  TestAdaptiveDFlashWidth();
  TestBatchVerifyPlanner();
  TestFinalRowsDirectFp8();
  TestRaggedDFlashPlan();
  std::puts("test_verify_plan: PASS");
  return 0;
}
