// SPDX-License-Identifier: Apache-2.0
// Exercise both real translated proposal paths on one synthetic target.
// A second slot replays just the selected ancestor chain as plain inputs.
#include "engine/model/nemochonk/forward.h"
#include <cstdio>
#include <vector>

int main(int argc,char** argv) {
  using namespace crucible::nemochonk;
  try {
    Require(argc==2,"usage: hybrid_compare SYNTHETIC_MODEL");
    setenv("CRUCIBLE_DRAFT_CHAIN","graph=0,adaptive=0,hybrid=1",1);
    Network net(argv[1],256);
    net.Configure(2,false);
    Require(!net.HasDFlash() && !net.DFlashHybrid(),"default must be MTP only");
    net.LoadDFlash(std::string(argv[1])+"/dflash",true);
    Require(net.DFlashHybrid(),"hybrid unavailable on the native target");
    net.Select(0);
    net.Reset();
    auto token=[](int pos) { return int((uint32_t(pos)*2654435761u+12345u)>>7)%4096; };
    int pos=20;
    std::vector<int> prompt(pos);
    for (int i=0;i<pos;++i) prompt[i]=token(i);
    net.Prefill(prompt,0,1,true);
    std::vector<uint8_t> state(net.SnapshotBytes(pos,true));
    net.Transfer(pos,state.data(),false,true);
    net.Select(1);
    net.Transfer(pos,state.data(),true,true);
    Require(net.CopyDFlash(1,0),"missing prompt taps");
    // Make several thinking windows contiguous. The reference replay
    // starts after all windows to avoid flushing the deferred queue early.
    struct Window {
      std::vector<int> path;
      std::vector<std::vector<float>> logits;
    };
    int df_rows=0, mtp_rows=0;
    std::vector<Window> saved;
    for (bool thinking:{false,true,true,false,true}) {
      auto& win=saved.emplace_back();
      DecodeRow r{0,token(pos),pos,thinking ? kTreeDepth : 7,true};
      r.use_mtp_draft=thinking;
      net.DecodeBatchWide({&r,1},[&](int,int,std::span<const int> input,DFlashTreeFork fork) {
        Require(input.front()==r.token && input.size()<=kLookupRows,"invalid verification window");
        if (thinking) mtp_rows+=int(input.size());
        else { Require(input.size()==8,"wrong DFlash width"); df_rows+=int(input.size()); }
        int leaf=int(input.size())-1;
        for (int j=1;j<int(input.size());++j) if (fork.Lateral(j)) leaf=j;
        int8_t path[kDFlashMaxBlock];
        int depth=fork.Path(leaf,path);
        for (int d=0;d<=depth;++d) {
          win.path.push_back(input[path[d]]);
          const auto row=net.Logits(path[d]);
          win.logits.emplace_back(row.begin(),row.end());
        }
        return leaf+1;
      });
      pos+=int(win.path.size());
    }
    int replay=int(prompt.size());
    for (auto& win:saved) {
      DecodeRow plain{1,win.path.front(),replay,0,true,std::span<const int>(win.path).subspan(1)};
      net.DecodeBatchWide({&plain,1},[&](int,int,std::span<const int> input,DFlashTreeFork) {
        Require(input.size()==win.path.size(),"replay lost inputs");
        for (int j=0;j<int(input.size());++j) {
          const auto row=net.Logits(j);
          Require(std::equal(row.begin(),row.end(),win.logits[j].begin()),"target logits differ on replay");
        }
        return int(input.size());
      });
      replay+=int(win.path.size());
    }
    Require(replay==pos && mtp_rows>3 && df_rows==16,"insufficient path coverage");
    DFlashKvSnapshot a,b;
    Require(net.SaveDFlash(0,a) && net.SaveDFlash(1,b) && a.end==pos && b.end==pos &&
            a.k==b.k && a.v==b.v,"DFlash KV differs on replay");
    std::vector<uint8_t> snap[2];
    for (int slot:{0,1}) {
      net.Select(slot);
      snap[slot].resize(net.SnapshotBytes(pos,true));
      net.Transfer(pos,snap[slot].data(),false,true);
    }
    Require(snap[0]==snap[1],"native target or teacher-forced MTP state differs on replay");
    std::printf("PASS hybrid %zu windows, %d MTP and %d DFlash rows, %d accepted. Logits and both caches match replay\n",
                saved.size(),mtp_rows,df_rows,pos-int(prompt.size()));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
  }
}
