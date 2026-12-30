#pragma once
#include <span>

namespace crucible::nemochonk {
inline constexpr int kEos = 2, kEndInst = 4, kEndToolResults = 8;
inline constexpr int kToolCalls = 9, kArgs = 32, kThinkStart = 34, kThinkEnd = 35;

// Speculation follows actual Tekken delimiters, independently of any
// sampling/route phase defaults. A resumed prefix can end inside a span.
struct DFlashPhase {
  bool thinking = false;
  void Prompt(std::span<const int> ids) {
    thinking = false;
    for (auto it=ids.rbegin();it!=ids.rend();++it) {
      if (*it==kThinkEnd || *it==kEndInst || *it==kEndToolResults || *it==kEos) break;
      if (*it==kThinkStart) { thinking=true; break; }
    }
  }
  void Emit(int id) {
    if (id==kThinkStart || id==kThinkEnd) thinking=id==kThinkStart;
  }
};
}  // namespace crucible::nemochonk
