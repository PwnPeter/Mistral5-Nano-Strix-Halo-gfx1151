// SPDX-License-Identifier: Apache-2.0
// The rows of a prompt pass that the last recurrent and dense layers do not compute.
#pragma once

#include <algorithm>
#include <cstddef>

namespace crucible::nemochonk::final_rows {

// A short native text prompt can use the fused target grids. Keep all requested logits together in
// the last pass. The caller commits each prefix before advancing its position and teacher-forcing MTP.
constexpr int kShortPrompt = 32;
constexpr int StrandRows(int remaining, int logits, int width) {
  return remaining <= width ? remaining : std::min(width, remaining - logits);
}

// A drafter observes the target. Attaching it must not change prompt arithmetic.
// The capture buffer is contiguous even when the last logits displace a chunk boundary.
template<class Pass>
inline void StrandPrompt(int rows, int logits, int width, Pass pass) {
  for (int first = 0; first < rows;) {
    const int n = StrandRows(rows - first, logits, width);
    pass(first, n, first + n == rows ? logits : 0);
    first += n;
  }
}

// The leading rows of an m-row pass that can be skipped when only the last `read` rows have a reader. Whole 128-row
// panels keep each layout. At least `tile_min` rows stay, so each kernel choice and each bit of these rows is the same.
constexpr int Skipped(int m, int read, int tile_min) {
  constexpr int panel = 128;
  const int first = (m - std::max({read, panel, tile_min})) / panel * panel;
  return first >= m - first ? first : 0;  // The copies to the front must not overlap.
}

// The row of the pass that stands first in the input of a sublayer. Only the last sublayer runs without the skipped rows.
constexpr int First(size_t sublayer, size_t sublayers, int skipped) { return sublayer + 1 == sublayers ? skipped : 0; }

// Direct FP8 windowed selection runs in AttendNative whenever scratch is present and context exceeds one window.
constexpr bool UseAttendNativeWide(bool has_scratch, int context, int window = 16384) noexcept {
  return has_scratch && window > 0 && context > window;
}

// Direct FP8 windowed selection runs in Cache::Attend for non-draft panel passes once pos reaches one window.
constexpr bool UseAttendWide(bool panel, bool draft, bool has_scratch, int pos, int context,
                             int window = 16384) noexcept {
  return panel && !draft && has_scratch && window > 0 && pos >= window && context > window;
}

}  // namespace crucible::nemochonk::final_rows
