// SPDX-License-Identifier: Apache-2.0
#include "../../engine/ffi/nemochonk_sampling.h"
#include "../../engine/model/nemochonk/c4.h"

#include <cassert>
#include <numeric>
#include <random>

using namespace crucible::nemochonk;
namespace {
using Batch=std::array<DecodeRow,4>;
using Leads=std::array<std::array<float,3>,4>;
using Counts=std::array<int,4>;

Batch BatchOf(int depth=3) {
  Batch rows{};
  for (int i=0;i<4;++i) {
    rows[i]={i,10+i,42,depth,true};
    rows[i].budgeted=true;
    rows[i].c4_rate=75;
  }
  return rows;
}

// The same selector and compact grid indices as Network::ProposeC4.
Counts Run(Batch rows,const Leads& leads,int limit) {
  PrepareLeadC4(rows);
  C4Round round(rows,limit);
  Counts widths{},previous{};
  for (auto& r:rows) widths[r.slot]=1+int(r.lookup.size());
  for (int step=0;step<3 && round.remaining;++step) {
    struct Result { int token; float lead; } result[4];
    int order[4],n=0;
    for (int i=0;i<4;++i) if (round.lane[i].live) {
      const auto& r=rows[i];
      assert(step<r.depth && r.lookup.empty());
      if (step) assert(previous[round.lane[i].source]==r.slot);
      order[n]=i;
      result[n++]={100*step+r.slot,leads[r.slot][step]};
    }
    if (!n) break;
    for (int i=0;i<n;++i) previous[i]=rows[order[i]].slot;
    round.Select(step,{order,size_t(n)},result,[&](int i,int token) {
      const int slot=rows[i].slot;
      assert(token==step*100+slot && widths[slot]==step+1);
      ++widths[slot];
    });
  }
  assert(std::accumulate(widths.begin(),widths.end(),0)==limit-round.remaining);
  return widths;
}

void History() {
  if constexpr (!wave9::lead || !wave7::budget) return;
  SpecStats stats;
  auto plan=[&](bool thinking=false) {
    DecodeRow r{2,7,100,3,true};
    r.thinking=thinking;
    stats.Plan(r,4,16,true);
    assert(r.budgeted && r.adaptive);
    return r;
  };
  assert(plan().depth==3 && plan().c4_ema==.75f);
  for (int i=0;i<5;++i) stats.Record(plan(),2,1,0,false);
  assert(plan().c4_ema<.4f);
  for (int i=0;i<3;++i) {
    assert(plan().depth==0 && plan(true).depth==3);
    stats.Record(plan(),1,1,0,true);
  }
  assert(plan().depth==1);
  stats.Record(plan(),1,1,0,false);
  assert(plan().depth==0);
  for (int i=0;i<3;++i) stats.Record(plan(),1,1,0,false);
  assert(plan().depth==1);
  stats.Record(plan(),2,2,1,false);
  assert(plan().depth==0);
  assert(stats.credit==0 && plan(true).c4_ema==.75f);
  stats={};
  for (int i=0;i<16;++i) stats.Record(plan(),3,3,2,false);
  assert(plan().c4_ema>.95f && C4Bar(plan().c4_ema)==.6f*kNativeBar);
  assert(C4Bar(NAN)==kNativeBar && C4Bar(2)==kNativeBar);
  assert(C4Bar(.2f)==1.3f*kNativeBar && C4Bar(.75f)==kNativeBar);
}

void Gates() {
  auto rows=BatchOf();
  Leads strong{};
  for (auto& l:strong) l.fill(5.f);
  assert((Run(rows,strong,9)==Counts{3,2,2,2}));
  assert((Run(rows,strong,10)==Counts{3,3,2,2}));
  auto l=strong;
  l[0][1]=l[1][1]=l[3][1]=0;
  assert((Run(rows,l,10)==Counts{2,2,4,2}));
  l[2][2]=2.19f;
  rows[2].c4_ema=1;
  assert((Run(rows,l,10)==Counts{2,2,3,2}));
  l[2][2]=2.20f;
  assert((Run(rows,l,10)==Counts{2,2,4,2}));
  l[2][0]=1.73f;
  assert((Run(rows,l,10)==Counts{2,2,2,2}));
  l[2][0]=1.74f;
  assert((Run(rows,l,10)==Counts{2,2,3,2}));
  l[2][0]=NAN;
  assert((Run(rows,l,10)==Counts{2,2,1,2}));
  const int match[]={42,43,44};
  rows[0].lookup=match;
  rows[0].depth=0;
  rows[1].c4_rate=34;
  rows[2].c4_rate=35;
  rows[3].depth=1;
  assert((Run(rows,strong,10)==Counts{2,1,4,2}));
  // A single-candidate min-p draw can legitimately have infinite lead.
  l[2].fill(INFINITY);
  assert((Run(rows,l,10)==Counts{2,1,4,2}));
}

void WarmLanes() {
  auto rows=BatchOf();
  for (auto& r:rows) {
    r.c4_rate=90;
    r.c4_ema=.8f;
  }
  const float base=C4Bar(.8f);
  assert(C4LaneBar(rows[0])>=base*.875f && C4LaneBar(rows[0])<=base);
  auto probe=rows[0];
  probe.c4_rate=50;
  assert(C4LaneBar(probe)==base);
  probe=rows[0];
  probe.budgeted=false;
  assert(C4LaneBar(probe)==base);
  probe=rows[0];
  probe.c4_ema=NAN;
  assert(C4LaneBar(probe)==kNativeBar);
  for (int i=0;i<=100;++i) {
    probe.c4_ema=i*.01f;
    float last=C4Bar(probe.c4_ema);
    for (probe.c4_rate=0;probe.c4_rate<=100;++probe.c4_rate) {
      const float bar=C4LaneBar(probe);
      assert(bar<=last && bar>=.875f*C4Bar(probe.c4_ema));
      last=bar;
    }
  }
  Leads l{{{1.4f,5,5},{2.1f,2.1f,5},{5,1.73f,5},{5,5,2.19f}}};
  // A warm first and second cross the relative bar. Neither absolute
  // floor can be discounted. The former schedule is an exact control.
  const Counts want=wave10::lead ? Counts{2,3,2,3} : Counts{1,2,2,3};
  assert(Run(rows,l,10)==want);
}

void FirstAndTail() {
  assert(SlotDraftBar(.75f)==1 && SlotDraftBar(1)==.6f && SlotDraftBar(0)==1.3f);
  assert(SlotDraftBar(NAN)==1 && SlotDraftBar(-1)==1 && SlotDraftBar(2)==1);
  for (int i=0;i<100;++i) assert(SlotDraftBar(i*.01f)>=SlotDraftBar((i+1)*.01f));
  assert(UpdateDraftRate(.5f,0,1)==.5f && UpdateDraftRate(.5f,2,9)==.5625f);
  assert(UpdateDraftRate(.5f,2,-1)==.4375f && UpdateDraftRate(NAN,1,1)==.78125f);
  SpecStats stats;
  auto plan=[&](int active,bool thinking=false) {
    DecodeRow r{1,40,2,3,true};
    r.thinking=thinking;
    stats.Plan(r,active,16,true);
    return r;
  };
  if constexpr (wave11::slot_bar && wave9::lead && wave7::budget) {
    for (int i=0;i<12;++i) stats.Record(plan(4),3,2,1,false);
    const auto warm=plan(4);
    assert(warm.first_ema>.94f && warm.c4_ema<.56f && warm.c4_rate==50);
    assert(C4LaneBar(warm)<C4Bar(warm.c4_ema));
    assert(C4LaneBar(warm,1)==C4Bar(warm.c4_ema) && C4LaneBar(warm,2)==C4Bar(warm.c4_ema));
    auto batch=BatchOf(1);
    batch[1]=warm;
    Leads borderline{};
    borderline[1]={1.95f,5.f,5.f};
    assert((Run(batch,borderline,10)==Counts{1,2,1,1}));
    batch[1].first_ema=-1;
    assert((Run(batch,borderline,10)==Counts{1,1,1,1}));
    assert(plan(4,true).first_ema<0 && plan(2).tail_ema==.75f);
    stats.Record(plan(4),1,1,0,false);
    assert(plan(4).first_ema<0);
    for (int i=0;i<24;++i) stats.Record(plan(2),2,2,1,false);
    assert(plan(2).tail_ema>.98f && plan(2,true).tail_ema==.75f && plan(3).tail_ema==.75f);
    assert(plan(4).c4_ema==warm.c4_ema);
    for (int i=0;i<24;++i) stats.Record(plan(3),2,1,0,false);
    assert(plan(3).tail_ema<.05f && plan(2).tail_ema>.98f);
    stats={};
    assert(plan(2).tail_ema==.75f && plan(3).tail_ema==.75f && plan(4).first_ema<0);
  }
}

void Bound() {
  C4Budget budget;
  Leads leads{};
  for (auto& l:leads) l.fill(8);
  int sum=0;
  for (int i=1;i<=1000;++i) {
    auto widths=Run(BatchOf(),leads,budget.Limit());
    const int rows=std::accumulate(widths.begin(),widths.end(),0);
    budget.Commit(rows);
    sum+=rows;
    assert(5*sum<=44*i && rows<=10);
  }
  assert(sum==8800);
  budget.Commit(4);
  assert(budget.Limit()==10);
  budget.Commit(10);
  assert(budget.Limit()==8);
  try { budget.Commit(9); assert(false); } catch (const std::logic_error&) {}
  std::mt19937 rng(982);
  sum=0;
  for (int i=1;i<=20000;++i) {
    auto batch=BatchOf();
    for (auto& r:batch) {
      r.c4_rate=rng()%101;
      r.depth=rng()%4;
      for (auto& lead:leads[r.slot]) lead=float(rng()%9);
    }
    const auto widths=Run(batch,leads,budget.Limit());
    std::shuffle(batch.begin(),batch.end(),rng);
    assert(Run(batch,leads,budget.Limit())==widths);
    const int rows=std::accumulate(widths.begin(),widths.end(),0);
    budget.Commit(rows);
    sum+=rows;
    assert(5*sum<=44*i && rows<=10);
  }
}
}  // namespace

int main() { History(); Gates(); WarmLanes(); FirstAndTail(); Bound(); }
