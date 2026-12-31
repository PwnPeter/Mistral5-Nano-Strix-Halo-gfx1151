// SPDX-License-Identifier: Apache-2.0
#ifdef __APPLE__
extern "C" char** environ;  // switches.h expects the declaration from unistd.h.
#endif
#include "../../engine/model/nemochonk/batch_pass.h"
#include "../../engine/model/nemochonk/expert_queue.h"
#include "../../engine/model/nemochonk/workspace.h"

#include <cassert>
#include <cstddef>
#include <type_traits>

using namespace crucible::nemochonk;

static void Storage() {
  static_assert(gpu::ExpertMask(20)==0xFFFFu);
  for (int wgp : {0,16,19,21,32,40,64}) assert(!gpu::ExpertMask(wgp));
  alignas(256) static float small[gpu::kRoutedBytes/sizeof(float)];
  alignas(256) static decltype(Workspace::v) values;
  static_assert(sizeof(small)==512*1024);
  static_assert(gpu::kFusedRows*kTop*kInner*sizeof(float)==5*sizeof(small));
  for (int rows=1;rows<=gpu::kFusedRows;++rows) {
    auto* mid=gpu::RoutedMid(rows,small,values);
    const size_t count=size_t(rows)*kTop*kInner;
    assert(reinterpret_cast<uintptr_t>(mid)%256==0);
    if (count<=std::size(small)) assert(mid==small);
    else {
      assert(mid>=values+gpu::kFusedRows*256);
      assert(mid+count<=std::end(values));
    }
    values[rows*256-1]=1;
    mid[0]=mid[count-1]=2;
    assert(values[rows*256-1]==1);
  }
}

static void Acceptance() {
  static_assert(std::is_trivially_copyable_v<gpu::AcceptedBatch> && sizeof(gpu::AcceptedBatch)<=1024);
  float anchors[kMaxSlots], priors[kMaxSlots], live[kMaxSlots], saved[kMaxSlots];
  for (int lanes : {1,2,4,8,16}) {
    gpu::AcceptedBatch exact{}, native{};
    int first=0, restores=0;
    for (int i=0;i<lanes;++i) {
      const int slot=(5*i+3)%kMaxSlots;
      gpu::Window w{};
      w.first=first;
      w.count=lanes==16 ? 1 : 1+i%3;
      w.kept=i%2 ? 1 : w.count;
      const int last=first+w.kept-1;
      const int a=exact.Append(w,anchors+slot,nullptr,reinterpret_cast<uint8_t*>(live+slot),
                               reinterpret_cast<uint8_t*>(saved+slot));
      const int b=native.Append(w,anchors+slot,priors+slot,nullptr,nullptr);
      assert(a==last && b==last);
      for (const auto* plan : {&exact,&native}) {
        const auto& dst=plan->rows.slot[i];
        assert(dst.last==last && dst.anchor==anchors+slot);
        assert(dst.prior==(plan==&exact ? nullptr : priors+slot));
      }
      if (w.count>1) {
        const auto& g=exact.gdp[restores++];
        assert(g.live==live+slot && g.saved==saved+slot && g.row==w.kept-1);
      }
      first+=w.count;
    }
    assert(native.count==lanes && exact.count==lanes);
    assert(!native.restores && exact.restores==restores);
  }
}

int main() {
  Storage();
  Acceptance();
}
