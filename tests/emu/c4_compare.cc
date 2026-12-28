// SPDX-License-Identifier: Apache-2.0
// CPU translation only. Hold the lead policy fixed and compare both the
// proposals and full target rows, including the first pass after rollback.
#include "engine/model/nemochonk/forward.h"
#include <cstdio>
#include <vector>

int main(int argc,char** argv) {
  using namespace crucible::nemochonk;
  try {
    Require(argc==3,"usage: c4_compare SYNTHETIC_MODEL OUTPUT");
    Network net(argv[1],256);
    net.Configure(4,false);
    Require(wave9::lead && BudgetC4(4,net.DecodeRows(),true),"C4 lead control required");
    net.Select(0);
    net.Reset();
    std::vector<int> prompt(20);
    for (int i=0;i<20;++i) prompt[i]=int((uint32_t(i)*2654435761u+12345u)>>7)%4096;
    net.Prefill(prompt,0,1,true);
    std::vector<uint8_t> state(net.SnapshotBytes(20,true));
    net.Transfer(20,state.data(),false,true);
    int pos[]={20,20,20,20};
    for (int s=0;s<4;++s) {
      net.Select(s);
      // A tight min-p cutoff produces strong leads without altering scores.
      net.SetRace({.75,-1.e-6,uint64_t(901+s)});
      net.Transfer(20,state.data(),true,true);
    }
    auto* out=std::fopen(argv[2],"wb");
    Require(out,"cannot open C4 comparison output");
    auto save=[&](const void* p,size_t n) {
      Require(std::fwrite(p,1,n,out)==n,"short C4 write");
    };
    C4Budget budget;
    const int expected[]={4,10,8,9,4};
    for (int step=0;step<5;++step) {
      // Slots move across compact MTP grids. Only the last lane of the
      // second pass may extend to three, so the two extra rows go to it.
      std::array<DecodeRow,4> rows{};
      for (int i=0;i<4;++i) {
        const int s=(i+step)%4;
        const int depth=step==0 || step==4 ? 0 : step==1 && s==0 ? 3 : step==3 && s==2 ? 2 : 1;
        rows[i]={s,2000+100*s+pos[s],pos[s],depth,true};
      }
      int total=0;
      net.DecodeBatch(rows,[&](int i,int offset,std::span<const int> input,TreeFork) {
        const auto& r=rows[i];
        const int n=int(input.size());
        Require(offset==total && n==1+r.depth && input[0]==r.token,"unexpected C4 prefix");
        save(&n,sizeof n);
        save(input.data(),input.size_bytes());
        for (int j=0;j<n;++j) {
          const auto logits=net.Logits(offset+j);
          Require(logits.size()==kVocab,"incomplete C4 logits");
          save(logits.data(),logits.size_bytes());
        }
        total+=n;
        // Force partial acceptance for long windows and alternate between
        // full acceptance and rejection of the one-token suffixes.
        const int kept=n>2 ? n-1 : (r.slot+step)%2 ? 1 : n;
        pos[r.slot]+=kept;
        return kept;
      });
      budget.Commit(total);
      Require(total==expected[step],"missing C4 width");
      std::printf("C4 pass %d width %d\n",step,total);
    }
    net.Synchronize();
    Require(std::fclose(out)==0,"C4 comparison output close failed");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
  }
}
