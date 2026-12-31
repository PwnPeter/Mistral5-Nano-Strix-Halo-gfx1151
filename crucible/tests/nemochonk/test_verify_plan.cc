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

int main() {
  TestAdaptiveDFlashWidth();
  TestBatchVerifyPlanner();
  TestFinalRowsDirectFp8();
  std::puts("test_verify_plan: PASS");
  return 0;
}
