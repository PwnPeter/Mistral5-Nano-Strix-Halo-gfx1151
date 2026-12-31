// SPDX-License-Identifier: Apache-2.0
// Offline host unit tests for Wave 18 long-context arbiter, 2 MiB KFD heap alignment,
// final-pass 100K score loader, and recalibrated BatchVerifyPlanner.
#include "../../engine/gfx1151/heap_align.h"
#include "../../engine/model/nemochonk/long_ctx_arbiter.h"
#include "../../engine/model/nemochonk/verify_plan.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void Check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void TestHeapAlign() {
  using crucible::DeviceHeapBytes;
  using crucible::kDeviceAlignMinBytes;
  using crucible::kDeviceHugePageBytes;
  Check(DeviceHeapBytes(0) == 0, "0 bytes unchanged");
  Check(DeviceHeapBytes(4) == 4, "4-byte control buffer unchanged");
  Check(DeviceHeapBytes(kDeviceAlignMinBytes - 1) == kDeviceAlignMinBytes - 1, "<64 KiB unchanged");
  Check(DeviceHeapBytes(kDeviceAlignMinBytes) == kDeviceHugePageBytes, "64 KiB rounds to 2 MiB");
  Check(DeviceHeapBytes(kDeviceHugePageBytes) == kDeviceHugePageBytes, "exact 2 MiB preserved");
  Check(DeviceHeapBytes(kDeviceHugePageBytes + 1) == 2 * kDeviceHugePageBytes, "2 MiB + 1 -> 4 MiB");
  Check(DeviceHeapBytes(size_t(3) << 20) == size_t(4) << 20, "3 MiB -> 4 MiB");
  // Overflow safety: near SIZE_MAX must not wrap around.
  const size_t huge = std::numeric_limits<size_t>::max() - 16u;
  Check(DeviceHeapBytes(huge) == huge, "overflow guard preserves huge size");
  std::printf("PASS heap_align: 2 MiB KFD huge-page guard + overflow safety\n");
}

void TestLongCtxArbiter() {
  using namespace crucible::nemochonk;
  Check(kWave18LongCtxArbiter, "kWave18LongCtxArbiter default ON");
  Check(kWave18Select100kNt, "kWave18Select100kNt default ON");
  Check(kWave18HeapAlign2M, "kWave18HeapAlign2M default ON");
  Check(kWave18VerifyPlanV2, "kWave18VerifyPlanV2 default ON");

  // Default behavior: exact mode disables long-ctx switch; non-exact defaults to 24576.
  Check(ResolveLongCtxMtpMin(true, nullptr) == 0, "exact disables long_ctx_mtp");
  Check(ResolveLongCtxMtpMin(false, nullptr) == kDefaultLongCtxMtpMin, "default long_ctx_mtp == 24576");
  Check(ResolveLongCtxMtpMin(false, "bits=4,long_ctx_mtp=32768") == 32768, "parse custom threshold");
  Check(ResolveLongCtxMtpMin(false, "long_ctx_mtp=off") == 0, "parse off");
  Check(ResolveLongCtxMtpMin(false, "long_ctx_mtp=0") == 0, "parse 0");

  bool threw = false;
  try {
    (void)ResolveLongCtxMtpMin(false, "long_ctx_mtp=512");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "rejects out-of-range long_ctx_mtp < 4096");

  // Decision logic: hands off to MTP at pos >= 24576 only when non-exact + hybrid + mtp_ok.
  Check(!ShouldUseMtpForLongContext(24575, 24576, true, true, false), "below threshold stays DFlash2");
  Check(ShouldUseMtpForLongContext(24576, 24576, true, true, false), "at threshold uses MTP");
  Check(ShouldUseMtpForLongContext(96690, 24576, true, true, false), "100K C1 uses MTP");
  Check(!ShouldUseMtpForLongContext(96690, 24576, true, true, true), "exact mode never switches");
  Check(!ShouldUseMtpForLongContext(96690, 24576, false, true, false), "hybrid off never switches");
  Check(!ShouldUseMtpForLongContext(96690, 24576, true, false, false), "mtp disabled never switches");
  std::printf("PASS long_ctx_arbiter: 24K..262K handoff, env parsing & exact-mode guard\n");
}

void TestVerifyPlanV2() {
  using namespace crucible::nemochonk;
  // Verify v2 cost curve is strictly monotone and faster than v1 baseline.
  Check(BatchVerifyPlanner::PassMs(4, 4) < 26.0f, "C4 base pass < 26 ms");
  Check(BatchVerifyPlanner::PassMs(4, 10) > BatchVerifyPlanner::PassMs(4, 4), "monotone in rows");
  Check(BatchVerifyPlanner::RowMarginalMs(4) <= 1.80f, "C4 marginal row <= 1.80 ms");

  // 4 concurrent sessions with high-confidence code drafts must allocate >= 8 total draft rows.
  const int max_d[4] = {4, 4, 4, 4};
  BatchVerifyPlanner planner(4, max_d, 16);
  for (size_t s = 0; s < 4; ++s) {
    planner.Add(s, 0.85f);
    planner.Add(s, 0.78f);
    planner.Add(s, 0.68f);
    planner.Add(s, 0.50f);
  }
  const auto picks = planner.Choose();
  int total = 0;
  for (int p : picks) total += p;
  Check(total >= 8 && total <= 12, "C4 planner allocates 8..12 drafts within 16-row budget");
  std::printf("PASS verify_plan_v2: C4 marginal calibration allocates %d/12 drafts\n", total);
}

}  // namespace

int main() {
  TestHeapAlign();
  TestLongCtxArbiter();
  TestVerifyPlanV2();
  std::printf("ALL WAVE18 LONG-CTX & HEAP-ALIGN HOST TESTS PASSED\n");
  return 0;
}
