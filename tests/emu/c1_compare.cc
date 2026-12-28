// SPDX-License-Identifier: Apache-2.0
// CPU translation only. Compare the full verification trees and target
// logits of two C1 schedulers against the same generated short checkpoint.
#include "engine/model/nemochonk/forward.h"
#include <cstdio>
#include <vector>

int main(int argc,char** argv) {
  using namespace crucible::nemochonk;
  try {
    Require(argc==3,"usage: c1_compare SYNTHETIC_MODEL OUTPUT");
    Network net(argv[1],256);
    net.Configure(4,false);
    net.Select(0);
    net.Reset();
    std::vector<int> prompt(20);
    auto token=[](int pos) { return int((uint32_t(pos)*2654435761u+12345u)>>7)%4096; };
    for (int i=0;i<20;++i) prompt[i]=token(i);
    net.Prefill(prompt,0,1,true);
    auto* out=std::fopen(argv[2],"wb");
    Require(out,"cannot open C1 comparison output");
    auto save=[&](const void* data,size_t n) {
      Require(std::fwrite(data,1,n,out)==n,"short C1 write");
    };
    // Strong greedy predictions interleaved with diffuse and keyed draws.
    // A deliberately positive margin on one synthetic draw rejects every
    // candidate. This forces the empty-packet safety path in both schedules.
    // Reject each speculative suffix and compare the next root as well.
    const Race races[]={{},{.75,-30,37},{1,1,43},{32,-100,483},
                        {16,-80,9},{},{64,-100,1123},{}};
    int pos=20, roots=0, wide=0, rows=0;
    for (const auto& race:races) {
      net.SetRace(race);
      const DecodeRow row{0,token(pos),pos,kTreeDepth,true};
      net.DecodeBatch({&row,1},[&](int,int,std::span<const int> input,TreeFork fork) {
        const int n=int(input.size());
        Require(n>=1 && n<=kTreeMaxRows && input[0]==token(pos),"invalid C1 window");
        save(&n,sizeof n);
        save(input.data(),input.size_bytes());
        save(fork.parent,n*sizeof(fork.parent[0]));
        save(&fork.branched,sizeof fork.branched);
        for (int j=0;j<n;++j) {
          const auto logits=net.Logits(j);
          Require(logits.size()==kVocab,"incomplete C1 logits");
          save(logits.data(),logits.size_bytes());
        }
        std::printf("C1 position %d width %d\n",pos,n);
        roots+=n==1;
        wide+=n>=4;
        rows+=n;
        return 1;
      });
      ++pos;
    }
    net.Synchronize();
    Require(std::fclose(out)==0,"C1 comparison output close failed");
    Require(roots && wide,"C1 comparison must cover root-only and wide windows");
    std::printf("C1 compared inputs include %d root-only and %d wide windows, %d logit rows\n",roots,wide,rows);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
  }
}
