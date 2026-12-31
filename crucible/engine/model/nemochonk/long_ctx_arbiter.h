// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernels/wave7.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace crucible::nemochonk {

inline constexpr bool kWave18LongCtxArbiter = wave18::long_ctx_arbiter;
inline constexpr bool kWave18Select100kNt = wave18::select_100k_nt;
inline constexpr bool kWave18HeapAlign2M = wave18::heap_align_2m;
inline constexpr bool kWave18VerifyPlanV2 = wave18::verify_plan_v2;

// Above 24K tokens on gfx1151 (256 GB/s UMA), 100K DSA index scoring + top-k selection
// + MQA dominates every extra verify row. Handing single-stream DFlash-2 decode off to
// native MTP (M = 4..6) while staging pending taps avoids the 2-3x wide-verify DSA
// bandwidth penalty and preserves 100% bit-exact parity.
inline constexpr int kDefaultLongCtxMtpMin = 24576;

inline bool ParseLongCtxChainKey(const char* raw, const char* key, std::string& val_out) {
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

inline int ResolveLongCtxMtpMin(bool exact, const char* raw_chain_env) {
  if (exact || !kWave18LongCtxArbiter) return 0;
  std::string val;
  if (!ParseLongCtxChainKey(raw_chain_env, "long_ctx_mtp", val) || val.empty()) {
    return kDefaultLongCtxMtpMin;
  }
  if (val == "0" || val == "off" || val == "false") return 0;
  const int pos = std::atoi(val.c_str());
  if (pos < 4096 || pos > 262144) {
    throw std::invalid_argument("nemochonk dflash2: long_ctx_mtp must be 0 or 4096..262144, got " + val);
  }
  return pos;
}

[[nodiscard]] constexpr bool ShouldUseMtpForLongContext(
    int pos, int long_ctx_mtp_min, bool hybrid_on, bool mtp_ok, bool exact) noexcept {
  return !exact && hybrid_on && mtp_ok && long_ctx_mtp_min > 0 && pos >= long_ctx_mtp_min;
}

}  // namespace crucible::nemochonk
