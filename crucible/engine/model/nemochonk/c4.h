// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "model.h"

#include <algorithm>
#include <array>
#include <limits>

namespace crucible::nemochonk {
// Credit is in fifths of a target row. A burst can buy two extra rows,
// but every completed prefix costs <= 8.8 rows/pass. Do not accumulate
// a long run of credits while a client is finishing or speculation is off.
class C4Budget {
  int credit_=0;
 public:
  int Limit() const { return 8+(credit_+4)/5; }
  void Commit(int rows) {
    if (rows<4 || rows>Limit()) throw std::logic_error("invalid C4 row charge");
    credit_=std::min(6,credit_+4-5*(rows-8));
  }
};

// Absolute lead floors correspond to 85% and 90% in a two-candidate
// race. The block maxima are a proxy, not a calibrated target posterior.
// Require the whole prefix to clear the floor, even on a hot stream.
inline float C4Bar(float rate) {
  return kNativeBar*SlotDraftBar(rate);
}
// Only discount a lane when both its smoothed share and the last ten
// outcomes support it. A new lane or a probe has a neutral rate of 50.
// The absolute second/third lead floors below still guard the full chain.
inline float C4LaneBar(const DecodeRow& r,int step=0) {
  // A second-token miss should not price the next first token as a miss.
  // Limit the correction to one EMA step. Longer prefixes still have to
  // clear the full-window bar and the absolute weakest-link floors.
  float rate=r.c4_ema;
  if (wave11::slot_bar && !step && r.budgeted && r.c4_rate>=50 &&
      rate>=0 && rate<=1 && r.first_ema>rate && r.first_ema<=1)
    rate=std::min(r.first_ema,rate+kDraftRateStep);
  const float bar=C4Bar(rate);
  if (!wave10::lead || !r.budgeted || !(r.c4_ema>.70f && r.c4_ema<=1.f)) return bar;
  const float recent=std::clamp((r.c4_rate-60)/30.f,0.f,1.f);
  const float warm=std::min(recent,(r.c4_ema-.70f)*5.f);
  return bar*(1.f-.125f*warm);
}
inline void PrepareLeadC4(std::span<DecodeRow,4> rows) {
  for (auto& r:rows) {
    if (r.lookup.size()>1) r.lookup=r.lookup.first(1);
    if (r.budgeted && r.c4_rate<35) r.depth=0;
  }
}

// Each step runs only for live prefixes. 'source' is the row of the
// preceding compact MTP grid, independent of the slot and target offsets.
struct C4Round {
  static constexpr float second=1.734602f, third=2.197225f;
  struct Lane {
    int source=-1;
    float weakest=std::numeric_limits<float>::infinity();
    bool live=false;
  };
  std::array<Lane,4> lane{};
  std::span<const DecodeRow,4> rows;
  int remaining;

  C4Round(std::span<const DecodeRow,4> batch,int limit):rows(batch),remaining(limit-4) {
    for (int i=0;i<4;++i) {
      remaining-=int(rows[i].lookup.size());
      lane[i].live=rows[i].depth>0;
    }
  }

  // Pick winners only after the current leads are known. Prioritize
  // stronger complete prefixes. Slot IDs break ties across batch reorders.
  template<class Steps,class Append,class Legal>
  void Select(int step,std::span<const int> order,const Steps& steps,Append append,Legal legal) {
    std::array<int,4> ranked{};
    int count=0;
    for (int j=0;j<int(order.size());++j) {
      const int i=order[j];
      auto& l=lane[i];
      l.live=false;
      const auto [token,lead]=steps[j];
      if (!(lead>=0) || unsigned(token)>=kVocab || !legal(i,token)) continue;
      const float bar=C4LaneBar(rows[i],step);
      const auto action=PlanDraft(step,lead,bar);
      l.weakest=std::min(l.weakest,lead);
      if (action==DraftAction::Discard || (step && l.weakest<(step==1 ? second : third))) continue;
      l.source=j;
      auto better=[&](int other) {
        if (l.weakest!=lane[other].weakest) return l.weakest>lane[other].weakest;
        return rows[i].slot<rows[other].slot;
      };
      int at=count++;
      while (at && better(ranked[at-1])) { ranked[at]=ranked[at-1]; --at; }
      ranked[at]=i;
    }
    for (int j=0;j<count && remaining>0;++j) {
      const int i=ranked[j];
      auto& l=lane[i];
      append(i,steps[l.source].token);
      --remaining;
      l.live=step+1<rows[i].depth && l.weakest>=std::max(step ? third : second,3*C4LaneBar(rows[i],step+1));
    }
  }
  template<class Steps,class Append>
  void Select(int step,std::span<const int> order,const Steps& steps,Append append) {
    Select(step,order,steps,append,[](int,int) { return true; });
  }
};
}  // namespace crucible::nemochonk
