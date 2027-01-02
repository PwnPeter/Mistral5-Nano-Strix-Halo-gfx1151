#pragma once
#include "verify_plan.h"

namespace crucible::nemochonk {
// A pass points into the caller's stack. Drafts and interrupted target
// passes must not leave any rows visible through the engine's logit API.
class PassScope {
 public:
  PassScope(const gpu::Pass*& active,int& rows,const gpu::Pass& pass,
            bool* ablate_active=nullptr,uint64_t* stock_mask=nullptr)
      : active_(active),rows_(rows),ablate_active_(ablate_active),stock_mask_(stock_mask) {
    active_=&pass;
  }
  PassScope(const PassScope&)=delete;
  PassScope& operator=(const PassScope&)=delete;
  ~PassScope() {
    active_=nullptr;
    if (ablate_active_) *ablate_active_=false;
    if (stock_mask_) *stock_mask_=0;
    if (!committed_) rows_=0;
  }
  void Publish() { committed_=true; }
 private:
  const gpu::Pass*& active_;
  int& rows_;
  bool* ablate_active_;
  uint64_t* stock_mask_;
  bool committed_=false;
};

inline void Network::RunRecurrent(kernels::GdpRows io,kernels::GdpWeights weights,int layer) {
  // The Y coordinate is a sequence, never a row. Each block advances the
  // complete interval for one head, including every tentative GDP state.
  const dim3 grid(kernels::kGdpHeads,pass_->sequences);
  auto launch=[&]<bool Save>() {
    kernels::gdp_detail::scan<512,Save,true,false,true><<<grid,512>>>(0,weights,io,{}, {},DevicePass()->gdp,layer);
    HIP_OK(hipGetLastError());
  };
  if (pass_->verify) launch.template operator()<true>();
  else launch.template operator()<false>();
}

inline void Network::BatchHead(const float* h, int m) {
  compacted_=false;
  logit_rows_=m;
  host_.clear();
  if (exact_) {
    gpu::ExactHead(plan_.head,h,Scores(),m);
    return;
  }
  auto* a=&a_->gpu;
  const auto* scores=TargetScores(h,Scores(),m);
  if (!pass_->sampled) return gpu::SelectTarget(a,scores,m,selected_.data());
  // One transfer returns the packets and the winners of the greedy rows.
  gpu::TargetWinners(a,scores,m);
  gpu::Gather<true><<<dim3(gpu::kCandidates,m),256>>>(scores,a->result.ids,a->packets,0,DevicePass()->races,a->result.maxima);
  Buffer::Fetch(packets_.data(),a->packets,m*sizeof(Packet));
  for (int i=0;i<m;++i) selected_[i]=pass_->races[i].temperature>0 ? -2 : packets_[i].items[0].id;
}

inline void Network::DraftRows(const gpu::Pass& p,int m) {
  if (FuseDecode(m)) {
    DecodeDraft({plan_.embedding,DevicePass()->tokens,DevicePass()->source,nullptr,nullptr},m,0,a_->hidden);
  } else {
    gpu::DraftInputs(DevicePass(),plan_.embedding,a_->temp,a_->x,m);
    Norm(a_->temp,a_->temp,plan_.embed_norm,m);
    Norm(a_->x,a_->x,plan_.hidden_norm,m);
    gpu::Concat<<<dim3(kWidth/256,m),256>>>(a_->concat,a_->temp,a_->x);
    Mx(a_->residual,Prepare(a_->concat,2*m*kWidth),plan_.input,m);
    Norm(a_->shortcut,a_->residual,plan_.shortcut_norm,m);
    Norm(a_->x,a_->residual,plan_.attention_norm,m);
    Attention(plan_.draft_attention,m,0,kDsa);
    Ops::Add(a_->residual,a_->residual,a_->update,m*kWidth,false);
    Norm(a_->x,a_->residual,plan_.ffn_norm,m);
    Ops::Round(a_->residual,m*kWidth);
    Mixture(plan_.draft_experts,m,true);
    Ops::Add(a_->residual,a_->residual,a_->update,m*kWidth,false);
    Norm(a_->hidden,a_->residual,plan_.final_norm,m);
  }
  if (exact_) gpu::ExactHead(plan_.head,a_->hidden,Scores(),m);
  else {
    bool shortlisted = false;
    if constexpr (wave18::draft_sign_shortlist && kVocab == kernels::draft_sign::kRows &&
                  kWidth == kernels::draft_sign::kWidth) {
      namespace sign = kernels::draft_sign;
      auto& storage = plan_.draft_sign;
      if (m <= 8 && (storage.Data() || storage.TryAllocate(sizeof(sign::ShortlistTable)))) {
        auto* table = reinterpret_cast<sign::ShortlistTable*>(storage.Data());
        if (!plan_.draft_sign_ready) {
          HIP_OK(sign::Build(ScreenFullMatrix(), table));
          plan_.draft_sign_ready = true;
        }
        HIP_OK(sign::Score(table, ScreenFullMatrix(), a_->hidden, Scores(), m));
        shortlisted = true;
      }
    }
    if (!shortlisted) {
      const auto head=DraftHeadMatrix();
      HIP_OK(kernels::g64::Draft(head,a_->hidden,Scores(),m,kVocab));
      // The contextual tail must see the last committed target row, not
      // the last row that happened to occupy the shared result buffer.
      HIP_OK(kernels::g64::DraftScreenBands(ScreenFullMatrix(),a_->hidden,Scores(),
                                            DevicePass()->prior,head.n,m));
    }
  }
  gpu::SelectDraft(&a_->gpu,Scores(),m,DevicePass(),p.sampled,!native_);
}

// Keep the score race and DSA shift of DraftRows. A compact readback
// decides whether another MTP pass is worth launching. DraftInput consumes
// all source rows before DraftBranches reuses the hidden/shortcut alias.
inline void Network::ProposeC4(std::span<const DecodeRow,4> rows,gpu::Windows& windows,int limit) {
  C4Round round(rows,limit);
  for (int step=0;step<3 && round.remaining;++step) {
    gpu::Pass p{};
    int order[4];
    for (int i=0;i<4;++i) {
      const auto& lane=round.lane[i];
      if (!lane.live) continue;
      const auto& r=rows[i];
      auto& slot=*slots_[r.slot];
      if (slot.prior.Data()) Require(slot.prior_valid,"proposal needs a target row");
      order[p.count]=i;
      p.source[p.count]=step ? a_->hidden+lane.source*kWidth : slot.Anchor();
      p.prior[p.count]=reinterpret_cast<float*>(slot.prior.Data());
      p.attention[kDsa].Add(slot.kv[kDsa],r.pos-1+step);
      p.Append(windows[i].input[step],r.pos+1+step,slot.race);
    }
    if (!p.count) break;
    PassScope scope(pass_,logit_rows_,p);
    if constexpr (wave9::route) gpu::StageC4Draft(DevicePass(),p);
    else Buffer::Upload(DevicePass(),&p,sizeof(p));
    DraftRows(p,p.count);
    gpu::AdvanceProposal<<<p.count,32>>>(nullptr,a_->gpu.result.maxima,a_->gpu.winners,a_->gpu.steps,nullptr);
    HIP_OK(hipGetLastError());
    gpu::DraftStep steps[4];
    Buffer::Fetch(steps,a_->gpu.steps,p.count*sizeof(*steps));
    round.Select(step,{order,size_t(p.count)},steps,[&](int i,int token) {
      auto& w=windows[i];
      w.input[w.count++]=token;
    },[&](int i,int token) {
      const auto& r=rows[i];
      if (!r.trim_drafts) return true;
      auto& w=windows[i];
      if (w.count >= kLookupRows) return false;
      w.input[w.count]=token;
      return r.trim_drafts(r.trim_ctx,{w.input+1,size_t(w.count)})==w.count;
    });
  }
}

inline void Network::ProposeBatch(std::span<const DecodeRow> rows,gpu::Windows& windows) {
  // Descending depth makes each subsequent draft a prefix. Lookup and AR requests never enter
  // the grid. A shorter slot can drop out without moving another slot's KV pointers or feedback.
  const int active=int(rows.size());
  int order[kMaxSlots],count[3]{};
  gpu::Pass p{};
  auto& attn=p.attention[kDsa];
  for (int depth=3;depth>0;--depth) {
    for (int i=0;i<active;++i) {
      const auto& r=rows[i];
      if (BatchProposeDepth(r.depth,active,exact_,DecodeRows())!=depth) continue;
      auto& slot=*slots_[r.slot];
      if (!exact_ && slot.prior.Data()) Require(slot.prior_valid,"proposal needs a target row");
      order[p.count]=i;
      p.source[p.count]=slot.Anchor();
      p.prior[p.count]=reinterpret_cast<float*>(slot.prior.Data());
      attn.Add(slot.kv[kDsa],r.pos-1);
      p.Append(r.token,r.pos+1,slot.race);
    }
    count[depth-1]=p.count;
  }
  if (!p.count) return;
  PassScope scope(pass_,logit_rows_,p);
  Buffer::Upload(DevicePass(),&p,sizeof(p));
  if (native_) {
    int used=0;
    for (int j=0;j<3 && count[j];++j) {
      p.count=attn.count=count[j];
      attn.context=0;
      for (int i=0;i<p.count;++i) attn.context=std::max(attn.context,attn.rows[i].pos+1+j);
      DraftRows(p,p.count);
      // The final step has no successor that can read updated KV pointers.
      auto* feedback=wave7::dispatch && (j==2 || !count[j+1]) ? nullptr : DevicePass();
      gpu::AdvanceProposal<<<p.count,32>>>(feedback,a_->gpu.result.maxima,a_->gpu.winners,
                                           a_->gpu.steps+used,a_->hidden);
      HIP_OK(hipGetLastError());
      used+=p.count;
    }
    gpu::DraftStep steps[3*kMaxSlots];
    Buffer::Fetch(steps,a_->gpu.steps,used*sizeof(*steps));
    if (active >= 2 && active <= BatchVerifyPlanner::kMaxVerifyBatch) {
      std::array<int, kMaxSlots> max_drafts{};
      std::array<std::array<int, 3>, kMaxSlots> cand_toks{};
      for (int i = 0; i < active; ++i) {
        max_drafts[size_t(i)] = !rows[size_t(i)].lookup.empty()
            ? int(rows[size_t(i)].lookup.size())
            : BatchProposeDepth(rows[size_t(i)].depth, active, exact_, DecodeRows());
      }
      BatchVerifyPlanner planner(active, std::span<const int>(max_drafts.data(), size_t(active)), DecodeRows());
      for (int i = 0; i < active; ++i) {
        if (!rows[size_t(i)].lookup.empty()) planner.Found(size_t(i), int(rows[size_t(i)].lookup.size()), true);
      }
      for (int i = 0; i < count[0]; ++i) {
        const int lane = order[i];
        const auto& row = rows[size_t(lane)];
        const float ema = (row.tail_batch == active && !row.budgeted) ? row.tail_ema : row.c4_ema;
        int at = i, raw_n = 0;
        float raw_leads[3]{};
        for (int j = 0; j < 3 && i < count[j]; ++j) {
          if (!(steps[at].lead >= 0) || unsigned(steps[at].token) >= kVocab) break;
          cand_toks[size_t(lane)][size_t(raw_n)] = steps[at].token;
          raw_leads[raw_n++] = steps[at].lead;
          at += count[j];
        }
        if (row.trim_drafts && raw_n > 0) {
          raw_n = std::clamp(row.trim_drafts(row.trim_ctx, {cand_toks[size_t(lane)].data(), size_t(raw_n)}), 0, raw_n);
        }
        for (int j = 0; j < raw_n; ++j) {
          planner.Add(size_t(lane), LogisticLeadAccept(raw_leads[j], j, ema));
        }
      }
      const auto chosen = planner.Choose();
      for (int i = 0; i < count[0]; ++i) {
        const int lane = order[i];
        auto& w = windows[lane];
        const int take = std::min(chosen[size_t(lane)], 3);
        for (int j = 0; j < take; ++j) w.input[w.count++] = cand_toks[size_t(lane)][size_t(j)];
      }
      return;
    }
    for (int i=0;i<count[0];++i) {
      auto& w=windows[order[i]];
      int at=i;
      for (int j=0;j<3 && i<count[j];++j) {
        // C2/C3 keep the compact on-device chain. Trim its verified width
        // using only this request, phase and active decoder count.
        if (!(steps[at].lead>=0) || unsigned(steps[at].token)>=kVocab) break;
        const auto& row=rows[order[i]];
        const bool price=wave11::slot_bar && row.adaptive && !row.budgeted &&
                         (active==2 || active==3) && row.tail_batch==active;
        const auto action=price ? PlanDraft(j,steps[at].lead,kNativeBar*SlotDraftBar(row.tail_ema))
            : row.adaptive ? DraftAction::Continue : PlanDraft(j,steps[at].lead,kNativeBar);
        if (action!=DraftAction::Discard) w.input[w.count++]=steps[at].token;
        if (action!=DraftAction::Continue) break;
        at+=count[j];
      }
      const auto& row = rows[order[i]];
      if (row.trim_drafts && w.count > 1) {
        const int legal = std::clamp(row.trim_drafts(row.trim_ctx, {w.input + 1, size_t(w.count - 1)}), 0, w.count - 1);
        w.count = 1 + legal;
      }
    }
    return;
  }
  // Exact mode keeps its full-vocabulary selection, with no draft confidence cutoff.
  for (int j=0;j<3 && count[j];++j) {
    p.count=attn.count=count[j];
    if (j) {
      attn.context=0;
      for (int i=0;i<p.count;++i) {
        p.source[i]=a_->hidden+i*kWidth;
        ++p.positions[i];
        attn.context=std::max(attn.context,++attn.rows[i].pos+1);
      }
      Buffer::Upload(DevicePass(),&p,sizeof(p));
    }
    DraftRows(p,p.count);
    Buffer::Fetch(p.tokens,a_->gpu.result.ids,p.count*sizeof(int));
    for (int i=0;i<p.count;++i) {
      auto& w=windows[order[i]];
      w.input[w.count++]=p.tokens[i];
    }
  }
  for (int i = 0; i < count[0]; ++i) {
    const auto& row = rows[order[i]];
    auto& w = windows[order[i]];
    if (row.trim_drafts && w.count > 1) {
      const int legal = std::clamp(row.trim_drafts(row.trim_ctx, {w.input + 1, size_t(w.count - 1)}), 0, w.count - 1);
      w.count = 1 + legal;
    }
  }
}

inline void Network::TeachBatch(std::span<const DecodeRow> rows,const gpu::Windows& windows) {
  gpu::Pass p{};
  for (size_t i=0;i<rows.size();++i) {
    const auto& r=rows[i];
    if (!r.mtp) continue;
    const auto& w=windows[i];
    auto& s=*slots_[r.slot];
    // Proposal zero already used the true anchor. Replace subsequent
    // provisional rows with teacher-forced keys from this slot only.
    // At the AR crossover no draft KV was written. A later, narrower
    // batch may use it, so include the first row in teacher forcing.
    for (int j=r.depth>0 && UseBatchDraft(int(rows.size()),exact_);j<w.kept;++j) {
      p.source[p.count]=j ? a_->hidden+(w.first+j-1)*kWidth : s.Anchor();
      p.attention[kDsa].Add(s.kv[kDsa],r.pos+j-1);
      p.Append(w.input[j],0,{});
    }
  }
  const int m=p.count;
  if (!m) return;
  if (wave9::route && m <= gpu::kMaxC4Rows &&
      BudgetC4(int(rows.size()), DecodeRows(),
               native_ && !exact_ && (!HasDFlash() || (wave16::batch_mtp_gate && DFlashHybrid()))))
    gpu::StageC4Draft(DevicePass(),p);
  else Buffer::Upload(DevicePass(),&p,sizeof(p));
  if (FuseDecode(m))
    return DecodeDraft({plan_.embedding,DevicePass()->tokens,DevicePass()->source,nullptr,nullptr},m,0,nullptr);
  gpu::DraftInputs(DevicePass(),plan_.embedding,a_->temp,a_->x,m);
  Norm(a_->temp,a_->temp,plan_.embed_norm,m);
  Norm(a_->x,a_->x,plan_.hidden_norm,m);
  gpu::Concat<<<dim3(kWidth/256,m),256>>>(a_->concat,a_->temp,a_->x);
  Mx(a_->residual,Prepare(a_->concat,2*m*kWidth),plan_.input,m);
  Norm(a_->x,a_->residual,plan_.attention_norm,m);
  Keys(plan_.draft_attention,Prepare(a_->x,m*kWidth),m);
  gpu::PackRows<true><<<m,160>>>(DevicePass()->attention[kDsa].rows,a_->k,a_->v,nullptr,a_->ik,nullptr,nullptr);
  HIP_OK(hipGetLastError());
}

inline void Network::CommitBatch(std::span<const DecodeRow> rows,const gpu::Windows& windows) {
  TeachBatch(rows,windows);
  gpu::AcceptedBatch accepted{};
  logit_rows_=0;
  for (size_t i=0;i<rows.size();++i) {
    const auto& w=windows[i];
    auto& s=*slots_[rows[i].slot];
    // A one-slot lookup miss returns to scalar drafting on the next pass.
    float* prior=exact_ ? nullptr : slots_[1] ? reinterpret_cast<float*>(s.prior.Data()) : a_->logits;
    const int last=accepted.Append(w,s.Anchor(),prior,exact_ ? s.live.Data() : nullptr,s.saved.Data());
    if (!exact_) {
      if (w.count>1) s.gdp_map.Commit(w.kept);
      if (slots_[1]) s.prior_valid=true;
    }
    // The ABI may copy only emitted rows, never a rejected suffix.
    for (int j=w.first;j<=last;++j) published_[logit_rows_++]=j;
  }
  if (exact_) gpu::PublishExact(accepted,a_->hidden);
  else gpu::Publish(accepted.rows,a_->hidden,Scores(),accepted.count);
  compacted_=true;
  CheckLaunch();
}

inline void Network::VerifyTree(int pos,TreeWindow window,MoeRoute route,const AcceptRows& accept) {
  const auto fork=window.fork;
  Require(!exact_ && pos>0 && window.Valid() && pos<=cap_-window.count,
          "invalid tree window");
  for (int token:window.Input()) Require(token>=0 && token<kVocab,"invalid tree input");
  Save();
  fork_=fork;
  try {
    RouteDumpBufferScope dump_scope(*this, RouteDumpActive());
    auto target=[&] { Target(window.Input(),pos,window.count); };
    if (!route.NonNative()) target();
    else WithRoutes({&route,1},target);
    const int end=accept(0,0,window.Input(),fork);
    Require(end>=1 && end<=window.count,"invalid tree commit");
    const int last=end-1;
    int8_t path[kTreeMaxRows];
    const int depth=fork.Path(last,path);
    if (dump_scope.active) {
      std::array<int, kTreeMaxRows> committed_rows{};
      for (int d = 0; d <= depth; ++d) committed_rows[size_t(d)] = int(path[d]);
      dump_scope.Flush(std::span<const int>(committed_rows.data(), size_t(depth + 1)));
    }
    for (int d=1;d<=depth;++d) {
      const int src=path[d];
      if (src==d) continue;
      // Compact every off-spine node on the accepted path in topological order
      // (src >= d always), so hidden states, KV, logits, and ABI stay hole-free.
      for (int j=0;j<kDsa;++j) slot_->kv[j].Promote(pos+d,pos+src);
      Buffer::Copy(a_->hidden+d*kWidth,a_->hidden+src*kWidth,kWidth*sizeof(float));
      if (screened_) Buffer::Copy(Screen()->hidden+d*kWidth,Screen()->hidden+src*kWidth,kWidth*sizeof(float));
      Buffer::Copy(a_->logits+d*kVocab,a_->logits+src*kVocab,kVocab*sizeof(float));
      if (slot_->race.temperature>0) packets_[d]=packets_[src];
      else selected_[d]=selected_[src];
      host_.clear();
      window.tokens[d]=window.tokens[src];
    }
    fork_={};
    logit_rows_=depth+1;
    CommitPath(window.Input().first(logit_rows_),pos,true,last,fork);
  } catch (...) {
    fork_={};
    verifying_=false;
    gdp_mapped_verify_=false;
    logit_rows_=0;
    throw;
  }
}

inline void Network::DecodeBatch(std::span<const DecodeRow> rows,const AcceptRows& accept) {
  if (dflash_gpu_ && !dflash_capture_taps_) {
    for (const auto& r : rows) dflash_gpu_->MarkStale(r.slot);
  }
  if (rows.size()!=4) c4_budget_={};
  if (!exact_ && metadata_.Data() && rows.size()==1 && rows[0].depth>=3 &&
      rows[0].mtp && rows[0].lookup.empty()) {
    const auto& r=rows.front();
    Require(r.slot>=0 && r.slot<kMaxSlots && slots_[r.slot] && r.depth<=kTreeDepth &&
            r.pos>0 && r.pos<cap_-r.depth,"invalid tree span");
    Select(r.slot);
    auto* a=&a_->gpu;
    const auto race=slot_->race;
    // Keep the spine on stream zero, including both independent children at step one.
    static_assert(offsetof(Workspace,feedback)-offsetof(Workspace,anchor)==kWidth*sizeof(float));
    const bool lazy=wave8::lazy_tree && native_ && TuneNemoRows();
    gpu::DraftChain chain{};
    // Only the planner can request the sibling pair. A single child writes
    // the same first feedback row, so step two always reads the spine.
    auto rank=[&](int step,int n) {
      const auto* h=!step ? slot_->Anchor() : step==2 ? a_->anchor : a_->feedback;
      float* output=step==1 ? a_->anchor : a_->feedback;
      if (n==2) draft_fork_=TreeFork::Siblings();
      try {
        DecodeDraft({step ? plan_.embedding : Embedding(r.token),step ? a->chain.next : nullptr,
                     nullptr,h,n==2 ? h : nullptr},n,r.pos+step-1,output);
      } catch (...) {
        draft_fork_={};
        throw;
      }
      draft_fork_={};
      DraftScores(Scores(),n,output);
      gpu::TargetWinners(a,Scores(),n);
      gpu::Gather<><<<dim3(gpu::kCandidates,n),256>>>(Scores(),a->result.ids,a->packets,
                                                     race.temperature ? race.margin : -6.,nullptr,a->result.maxima);
      gpu::RankProposal<<<n,32>>>(a->packets,&a->chain,race,r.pos+step+1,step);
      HIP_OK(hipGetLastError());
    };
    if (!lazy) {
      for (int step=0;step<r.depth;++step) rank(step,step==1 ? 2 : 1);
      Buffer::Fetch(&chain,&a->chain,sizeof(chain));
    }
    auto window=PlanTree2(r.token,[&](int step,int) {
          if (lazy) {
            rank(step,1);
            Buffer::Fetch(&chain.choices[step],&a->chain.choices[step],sizeof(DraftPair));
          }
          return chain.choices[step];
        },[&](int,int) {
          if (lazy) {
            rank(1,2);
            Buffer::Fetch(&chain,&a->chain,sizeof(chain));
          }
          return std::pair{chain.choices[1],chain.choices[kTreeDepth]};
        },r.depth,std::min(cap_-r.pos,TreeRows(r.depth)),r.trim_drafts == nullptr,
        native_ ? (!wave7::budget && TuneNemoRows() ? .65f : kNativeBar) : 1,r.trim_drafts == nullptr);
    if (r.trim_drafts && !window.fork.Branched() && window.count > 1) {
      const int legal = std::clamp(
          r.trim_drafts(r.trim_ctx, {window.tokens.data() + 1, size_t(window.count - 1)}), 0, window.count - 1);
      window.count = 1 + legal;
    }
    if (route_dump_.Enabled()) {
      struct RestoreDump {
        Network& n;
        uint64_t mask;
        ~RestoreDump() { n.dump_thinking_mask_=mask; }
      } restore{*this,dump_thinking_mask_};
      dump_thinking_mask_=r.thinking ? ~uint64_t(0) : 0ull;
      return VerifyTree(r.pos,window,r.route,accept);
    }
    return VerifyTree(r.pos,window,r.route,accept);
  }
  if (!metadata_.Data() || (rows.size()==1 && rows[0].lookup.empty()))
    return Model::DecodeBatch(rows,accept);
  Require(!rows.empty() && rows.size()<=kMaxSlots,"invalid slot batch");
  // Enforce the physical cap once, including direct callers. Keep the
  // actual depths until CommitBatch so root-only lanes still teach KV.
  std::array<DecodeRow,4> planned;
  const bool budget=BudgetC4(int(rows.size()),DecodeRows(),
                             native_ && !exact_ && (!HasDFlash() || (wave16::batch_mtp_gate && DFlashHybrid())));
  if (budget) {
    std::copy(rows.begin(),rows.end(),planned.begin());
    for (auto& r:planned) {
      Require(r.depth>=0 && r.depth<=3 && (r.lookup.empty() || !r.depth) &&
              r.lookup.size()<kLookupRows,"invalid C4 request");
      if (r.depth) r.adaptive=true;
    }
    if constexpr (wave9::lead) PrepareLeadC4(planned);
    else BalanceC4(planned);
    rows=planned;
  }
  gpu::Windows windows{};
  unsigned used=0;
  for (size_t i=0;i<rows.size();++i) {
    const auto& r=rows[i];
    Require(r.slot>=0 && r.slot<kMaxSlots && slots_[r.slot] && !(used&(1u<<r.slot)) &&
            r.depth>=0 && r.depth<=3 && r.pos>0 && r.pos<cap_-r.depth,"invalid slot window");
    used|=1u<<r.slot;
    auto& w=windows[i];
    w.input[0]=r.token;
    if (!r.lookup.empty()) {
      Require(!r.depth && r.lookup.size()<kLookupRows && int(r.lookup.size())<cap_-r.pos,
              "invalid lookup span");
      std::copy(r.lookup.begin(),r.lookup.end(),w.input+1);
      w.count+=int(r.lookup.size());
    }
  }
  const int limit=wave9::lead ? c4_budget_.Limit() : 8;
  if (budget && wave9::lead) ProposeC4(planned,windows,limit);
  else if (UseBatchDraft(int(rows.size()),exact_)) ProposeBatch(rows,windows);
  gpu::Pass p{};
  for (size_t i=0;i<rows.size();++i) {
    const auto& r=rows[i];
    auto& w=windows[i];
    auto& s=*slots_[r.slot];
    w.first=p.count;
    p.verify|=w.count>1;
    if (exact_) MaterializeLive(s);
    p.gdp[p.sequences++]={reinterpret_cast<float*>(s.live.Data()),reinterpret_cast<float*>(s.saved.Data()),
                          w.first,w.count,s.gdp_map};
    for (int j=0;j<w.count;++j) {
      for (int l=0;l<kDsa;++l) p.attention[l].Add(s.kv[l],r.pos+j);
      p.Append(w.input[j],r.pos+j,s.race);
    }
  }
  Require(!budget || p.count<=limit,"C4 verification exceeded row budget");
  PassScope scope(pass_,logit_rows_,p,&batch_ablate_active_,&batch_stock_mask_);
  if (ablation_active_) {
    if (!ablate_request_mode_) {
      batch_ablate_active_ = true;
      batch_stock_mask_ = 0;
    } else {
      std::vector<bool> row_ablate;
      row_ablate.reserve(size_t(p.count));
      for (size_t i=0;i<rows.size();++i) {
        const bool on = slots_[rows[i].slot]->ablate;
        for (int j=0;j<windows[i].count;++j) row_ablate.push_back(on);
      }
      batch_stock_mask_ = BuildBatchStockMask(row_ablate, batch_ablate_active_);
    }
  }
  if (wave9::route && budget) gpu::StageC4Target(DevicePass(),p);
  else Buffer::Upload(DevicePass(),&p,sizeof(p));
  struct RestoreBatchDump {
    Network& n;
    uint64_t mask;
    bool active;
    ~RestoreBatchDump() {
      if (active) {
        n.dump_thinking_mask_=mask;
        n.dump_batch_slots_.clear();
      }
    }
  } dump_guard{*this,dump_thinking_mask_,route_dump_.Enabled()};
  if (route_dump_.Enabled()) {
    uint64_t mask=0;
    dump_batch_slots_.clear();
    dump_batch_slots_.reserve(size_t(p.count));
    for (size_t i=0;i<rows.size();++i) {
      for (int j=0;j<windows[i].count;++j) {
        const int row_idx=windows[i].first+j;
        if (rows[i].thinking && row_idx<64) mask|=uint64_t(1)<<row_idx;
        dump_batch_slots_.push_back(uint16_t(rows[i].slot));
      }
    }
    dump_thinking_mask_=mask;
  }
  // Keep all packed rows in one target call. The projection plan can then
  // share each weight tile across sequences, including tentative rows.
  RouteDumpBufferScope dump_scope(*this, RouteDumpActive() && p.verify);
  auto target=[&] { Target({p.tokens,size_t(p.count)},0,p.count); };
  if (std::any_of(rows.begin(),rows.end(),[](const auto& r){ return r.route.NonNative(); })) {
    // Native peers may have several verification rows. Preserve their offsets
    // for sampling, rollback and the ABI's compacted logits.
    std::array<MoeRoute,gpu::kBatchRows> routes;
    for (size_t i=0;i<rows.size();++i)
      std::fill_n(routes.begin()+windows[i].first,windows[i].count,rows[i].route);
    WithRoutes(std::span(routes).first(p.count),target);
  } else target();
  for (size_t i=0;i<rows.size();++i) {
    auto& w=windows[i];
    w.kept=accept(int(i),w.first,{w.input,size_t(w.count)},{});
    Require(w.kept>0 && w.kept<=w.count,"invalid committed row count");
  }
  if (dump_scope.active) {
    std::vector<int> committed_rows;
    committed_rows.reserve(size_t(p.count));
    for (size_t i = 0; i < rows.size(); ++i) {
      for (int j = 0; j < windows[i].kept; ++j) committed_rows.push_back(windows[i].first + j);
    }
    dump_scope.Flush(committed_rows);
  }
  CommitBatch(rows,windows);
  if (budget && wave9::lead) c4_budget_.Commit(p.count);
  scope.Publish();
}

inline void Network::BuildDFlashQ2Screen() {
  if (!dflash_gpu_ || exact_ || !wave16::q2_screen) return;
  if (native_) {
    dflash_gpu_->AllocQ2Screen(kVocab, kWidth);
    const int part = int(std::min<size_t>(kTileWords / size_t(kWidth), size_t(kVocab)));
    for (int first = 0; first < kVocab; first += part) {
      const int n = std::min(part, kVocab - first);
      HIP_OK(kernels::huffman::ExpandRows(plan_.head, first, n, Tiles(), nullptr));
      dflash_gpu_->PackQ2ScreenChunk(Tiles(), first, n);
    }
  } else if (screen_.Data()) {
    dflash_gpu_->BuildQ2ScreenFromQ4(Screen()->codes, Screen()->scales, kVocab, kWidth);
  }
}

inline void Network::ObserveDFlashStep(int slot, double dt_ms, int proposed, int accepted, int emitted, bool used_mtp) {
  if (!dflash_gpu_ || !dflash_gpu_->HybridEnabled() || exact_) return;
  dflash_gpu_->Arbiter(slot).ObserveTimed(!used_mtp, proposed, accepted, emitted, float(dt_ms),
                                          dflash_gpu_->EwmaArbiterEnabled());
}

inline void Network::LaunchDmtpStep0(int token, int pos) {
  auto* a = &a_->gpu;
  const auto race = slot_->race;
  DecodeDraft({Embedding(token), nullptr, nullptr, slot_->Anchor(), nullptr}, 1, pos - 1, a_->feedback);
  DraftScores(Scores(), 1, a_->feedback);
  gpu::TargetWinners(a, Scores(), 1);
  gpu::Gather<><<<dim3(gpu::kCandidates, 1), 256>>>(Scores(), a->result.ids, a->packets,
                                                    race.temperature ? race.margin : -6., nullptr, a->result.maxima);
  gpu::RankProposal<<<1, 32>>>(a->packets, &a->chain, race, pos + 1, 0);
  HIP_OK(hipGetLastError());
}

inline void Network::DraftDFlash2One(int slot_idx, int anchor_token, int pos, int max_d, int route_k, bool allow_tree,
                                     bool run_dmtp, std::vector<int>& out_input, DFlashTreeFork& out_fork,
                                     bool allow_alts) {
  const auto& g = dflash_geom_;
  const auto& w = dflash_gpu_->Weights();
  const auto& ws = dflash_gpu_->Ws();
  const int P = g.Proposals();
  const bool run_tree = allow_tree && dflash_tree_ && max_d > 1;
  const auto curve = dflash2_gpu::ResolveAdaptiveCurve(route_k, exact_, dflash_gpu_->EstimatedDraftMs(), native_);

  out_input.clear();
  out_fork = {};

  if (!exact_ && !dflash_gpu_->UseQ8Head()) {
    // Stay on the mapped GDP verifier at the stock adaptive setting (M <= 8) when native!
    if (wave15::full_screen && native_ && curve.enabled && curve.min_d < kLookupRows)
      max_d = std::min(max_d, kLookupRows - 1);
    dflash2_gpu::SingleStepArgs args{};
    args.slot = dflash_gpu_->MakeSlotDesc(slot_idx, anchor_token, pos, max_d, slots_[slot_idx]->race.temperature,
                                          slots_[slot_idx]->race.seed, DFlashSlotPrior(slot_idx));
    args.curve = curve;
    const int dmtp_mode = run_dmtp ? dflash_gpu_->DmtpMode() : 0;
    const int* t1_dev = run_dmtp ? &a_->gpu.chain.next[0] : nullptr;
    const float* t1_prob_dev = run_dmtp ? &a_->gpu.chain.choices[0].primary : nullptr;
    args.slot.dmtp_mode = dmtp_mode;
    args.slot.t1_mtp_dev = t1_dev;
    args.slot.t1_mtp_prob_dev = t1_prob_dev;
    if (run_tree) {
      args.tree.anchor = anchor_token;
      args.tree.max_nodes = max_d;
      args.tree.temperature = slots_[slot_idx]->race.temperature;
      args.tree.seed = slots_[slot_idx]->race.seed;
      args.tree.pos = pos;
      args.tree.couple_noise = true;
      args.tree.dmtp_mode = dmtp_mode;
      args.tree.t1_mtp_dev = t1_dev;
      args.tree.t1_mtp_prob_dev = t1_prob_dev;
      args.tree.curve = curve;
    }
    dflash2_gpu::NativeHeadRef native_head{};
    if (native_) {
      native_head = {plan_.head.words, plan_.head.index, plan_.head.table, plan_.head.word_count, plan_.head.rows,
                     plan_.head.escape_bits};
    }
    dflash2_gpu::DraftLinearOut lin_out{};
    dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1> tree{};
    dflash_gpu_->RunSingleFastDraft(plan_.embedding, Screen()->codes, Screen()->scales, args, run_tree, &lin_out,
                                    &tree, native_head.Valid() ? &native_head : nullptr, nullptr);
    if (run_tree) {
      out_input.assign(tree.tokens.begin(), tree.tokens.begin() + tree.count);
      out_fork = tree.fork;
    } else {
      dflash2_gpu::ApplyLinearWithSpareAlts(anchor_token, max_d, lin_out, allow_alts, out_input, out_fork);
    }
    return;
  }

  // Exact (CRUCIBLE_EXACT=1) or Q8 readout head path.
  const auto& st = dflash_gpu_->Slot(slot_idx);
  dflash2_gpu::LaunchDraftBlock(w, st, plan_.embedding, anchor_token, pos, ws, exact_, nullptr);
  if (exact_) gpu::ExactHead(plan_.head, ws.draft_out, ws.logits, P);
  else ReadHead(ws.draft_out, ws.logits, P);
  dflash2_gpu::LaunchScaleSoftcapLogits(ws.logits, P, kVocab, g.output_multiplier, g.final_logit_softcap, nullptr);
  dflash2_gpu::LaunchTopK32(ws.logits, P, kVocab, g.selector_top_k, ws.topk_tmp_ids, ws.topk_tmp_vals,
                            ws.cand_ids, ws.unary, nullptr);
  dflash2_gpu::LaunchLinear(w.sel_hidden_proj, ws.draft_out, P, ws.hproj, g.selector_rank, ws.exl3_xh,
                            ws.exl3_xh_elems, exact_, nullptr);
  if (run_tree) {
    dflash2_gpu::GpuTreePlanParams params{};
    params.anchor = anchor_token;
    params.max_nodes = max_d;
    params.temperature = slots_[slot_idx]->race.temperature;
    params.seed = slots_[slot_idx]->race.seed;
    params.pos = pos;
    params.couple_noise = true;
    params.curve = curve;
    dflash2_gpu::LaunchPlanTree(w, ws.hproj, ws.cand_ids, ws.unary, params, ws.sel_tree_out, nullptr);
    dflash::TreeWindow<dflash::kBlockRows, dflash::kBlockRows - 1> tree{};
    Buffer::Fetch(&tree, ws.sel_tree_out, sizeof(tree));
    out_input.assign(tree.tokens.begin(), tree.tokens.begin() + tree.count);
    out_fork = tree.fork;
  } else {
    dflash2_gpu::LaunchLinearWalk(w, ws.hproj, ws.cand_ids, ws.unary, max_d, anchor_token,
                                  slots_[slot_idx]->race.temperature, slots_[slot_idx]->race.seed, pos, curve,
                                  ws.sel_linear_out, nullptr);
    dflash2_gpu::DraftLinearOut lin_out{};
    Buffer::Fetch(&lin_out, ws.sel_linear_out, sizeof(lin_out));
    dflash2_gpu::ApplyLinearWithSpareAlts(anchor_token, max_d, lin_out, allow_alts && !exact_, out_input, out_fork);
  }
}

inline void Network::DraftDFlash2Batch(const std::vector<dflash2_gpu::BatchSlotDesc>& descs, int route_k,
                                       std::vector<dflash2_gpu::DraftLinearOut>& out_slots, bool ragged_batch) {
  const int n_slots = int(descs.size());
  out_slots.assign(size_t(n_slots), {});
  if (n_slots <= 0) return;
  const auto& g = dflash_geom_;
  const auto& w = dflash_gpu_->Weights();
  const auto& ws = dflash_gpu_->Ws();
  const int P = g.Proposals();
  const int total_prop = n_slots * P;
  const auto curve = dflash2_gpu::ResolveAdaptiveCurve(route_k, exact_, dflash_gpu_->EstimatedDraftMs(), native_);

  Buffer::Upload(ws.batch_descs, descs.data(), size_t(n_slots) * sizeof(dflash2_gpu::BatchSlotDesc));
  dflash2_gpu::LaunchDraftBlockBatch(w, ws.batch_descs, n_slots, plan_.embedding, ws, exact_, nullptr);

  if (!exact_ && !dflash_gpu_->UseQ8Head()) {
    if (dflash_gpu_->HeadMode() == dflash2_gpu::DFlashHeadMode::kFusedQ2Full && dflash_gpu_->HasQ2Screen()) {
      dflash2_gpu::NativeHeadRef nh{};
      if (native_) {
        nh = {plan_.head.words, plan_.head.index, plan_.head.table, plan_.head.word_count, plan_.head.rows,
              plan_.head.escape_bits};
      }
      dflash2_gpu::LaunchFusedQ2ScreenTopK(dflash_gpu_->Q2Codes(), dflash_gpu_->Q2Scales(), kVocab, kWidth,
                                           ws.draft_out, ws.draft_out_bf16, total_prop, g.selector_top_k,
                                           g.output_multiplier, g.final_logit_softcap, nh.Valid() ? &nh : nullptr,
                                           nullptr, ws.topk_tmp_ids, ws.topk_tmp_vals, ws.cand_ids, ws.unary, nullptr);
    } else {
      const auto q4_mode = (dflash_gpu_->HeadMode() == dflash2_gpu::DFlashHeadMode::kFusedQ2Full)
                               ? dflash2_gpu::DFlashHeadMode::kFusedQ4Full
                               : dflash_gpu_->HeadMode();
      dflash2_gpu::LaunchFusedQ4ScreenTopK(Screen()->codes, Screen()->scales, kVocab, kWidth, ws.draft_out,
                                           ws.draft_out_bf16, total_prop, g.selector_top_k, g.output_multiplier,
                                           g.final_logit_softcap, q4_mode, ws.batch_descs, n_slots, P,
                                           ws.topk_tmp_ids, ws.topk_tmp_vals, ws.cand_ids, ws.unary, nullptr);
    }
  } else {
    for (int s = 0; s < n_slots; ++s) {
      const float* x_s = ws.draft_out + size_t(s * P) * size_t(kWidth);
      if (exact_) gpu::ExactHead(plan_.head, x_s, ws.logits, P);
      else ReadHead(x_s, ws.logits, P);
      dflash2_gpu::LaunchScaleSoftcapLogits(ws.logits, P, kVocab, g.output_multiplier, g.final_logit_softcap, nullptr);
      dflash2_gpu::LaunchTopK32(ws.logits, P, kVocab, g.selector_top_k, ws.topk_tmp_ids, ws.topk_tmp_vals,
                                ws.cand_ids + size_t(s * P) * size_t(g.selector_top_k),
                                ws.unary + size_t(s * P) * size_t(g.selector_top_k), nullptr);
    }
  }

  dflash2_gpu::LaunchLinear(w.sel_hidden_proj, ws.draft_out, total_prop, ws.hproj, g.selector_rank, ws.exl3_xh,
                            ws.exl3_xh_elems, exact_, nullptr);
  dflash2_gpu::LaunchLinearWalkBatch(w, ws.hproj, ws.cand_ids, ws.unary, ws.batch_descs, n_slots, curve,
                                     ws.sel_linear_out, nullptr, ragged_batch);
  Buffer::Fetch(out_slots.data(), ws.sel_linear_out, size_t(n_slots) * sizeof(dflash2_gpu::DraftLinearOut));
}

inline void Network::DecodeBatchWide(std::span<const DecodeRow> rows, const AcceptWideRows& accept) {
  if (!dflash_gpu_) return Model::DecodeBatchWide(rows, accept);
  const int decode_tap_off = PassRows();

  // Wave 16 C >= batch_mtp_min concurrency gate: direct fallback to native DecodeBatch + BudgetC4!
  const int bmin = dflash_gpu_->BatchMtpMin();
  if (wave16::batch_mtp_gate && dflash_gpu_->HybridEnabled() && !exact_ && bmin > 0 && int(rows.size()) >= bmin &&
      std::all_of(rows.begin(), rows.end(), [](const DecodeRow& r) { return r.mtp; })) {
    std::array<DecodeRow, kMaxSlots> mtp_rows;
    const int cap_d = BatchDraftDepth(int(rows.size()), exact_, DecodeRows());
    for (size_t i = 0; i < rows.size(); ++i) {
      mtp_rows[i] = rows[i];
      mtp_rows[i].depth = std::min(mtp_rows[i].depth, cap_d);
    }
    DecodeBatch(std::span(mtp_rows).first(rows.size()),
                [&](int i, int off, std::span<const int> in, TreeFork tf) {
                  DFlashTreeFork wide_tf{};
                  for (int j = 0; j < kTreeMaxRows; ++j) wide_tf.parent[j] = tf.parent[j];
                  wide_tf.branched = tf.branched;
                  return accept(i, off, in, wide_tf);
                });
    return;
  }

  // Single-stream DFlash2 / dmtp / ArbiterV2 (M = 1..16, linear & --dflash-tree, zero-tax THINK/code/prose hybrid!).
  if (rows.size() == 1) {
    const auto& r = rows.front();
    Require(r.slot >= 0 && r.slot < kMaxSlots && slots_[r.slot] && r.pos > 0 && r.pos < cap_,
            "invalid DFlash2 slot");
    Select(r.slot);
    const auto step_t0 = std::chrono::steady_clock::now();
    auto& arb = dflash_gpu_->Arbiter(r.slot);
    const bool hybrid_on = dflash_gpu_->HybridEnabled() && !exact_;
    const bool stale_slot = dflash_gpu_->IsStale(r.slot);
    const bool long_ctx_mtp = ShouldUseMtpForLongContext(
        r.pos, dflash_gpu_->LongCtxMtpMin(), hybrid_on, r.mtp, exact_);
    if (hybrid_on) arb.ObservePhase(r.token, r.thinking || r.use_mtp_draft);
    if (hybrid_on && r.mtp && r.lookup.empty() && r.depth > 0 &&
        (r.use_mtp_draft || stale_slot || long_ctx_mtp || arb.UseMtp()) &&
        r.pos <= cap_ - 2) {
      struct HybridTapGuard {
        Network& net;
        ~HybridTapGuard() {
          net.dflash_capture_taps_ = false;
          net.dflash_tap_row_offset_ = 0;
        }
      } hguard{*this};
      dflash_capture_taps_ = !stale_slot;
      dflash_tap_row_offset_ = decode_tap_off;
      DecodeRow mtp_row = r;
      mtp_row.depth = std::min({r.depth, kTreeDepth, cap_ - r.pos - 1});
      int8_t path_buf[kTreeMaxRows]{};
      int kept = 0, proposed = 0;
      DecodeBatch({&mtp_row, 1}, [&](int i, int off, std::span<const int> in, TreeFork tf) {
        DFlashTreeFork wide_tf{};
        for (int j = 0; j < kTreeMaxRows; ++j) wide_tf.parent[j] = tf.parent[j];
        wide_tf.branched = tf.branched;
        proposed = std::max(0, int(in.size()) - 1);
        const int end = accept(i, off, in, wide_tf);
        const int depth = tf.Path(end - 1, path_buf);
        kept = depth + 1;
        return end;
      });
      if (!stale_slot) {
        dflash_gpu_->StagePendingPath(r.slot, decode_tap_off, path_buf, kept, r.pos);
        const float dt_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
        arb.ObserveTimed(/*used_dflash=*/false, proposed, std::max(0, kept - 1), kept, dt_ms,
                         dflash_gpu_->EwmaArbiterEnabled());
      }
      return;
    }

    if (hybrid_on) dflash_gpu_->FlushPending(r.slot);
    std::vector<int> input{r.token};
    DFlashTreeFork fork{};
    bool ran_dmtp = false;
    int planned_d = 0;
    int max_d_full = 0;
    if (!r.lookup.empty()) {
      input.insert(input.end(), r.lookup.begin(), r.lookup.end());
    } else if (r.depth > 0 && r.pos <= cap_ - 2 && r.pos <= dflash_geom_.max_context - dflash_geom_.block_size) {
      max_d_full = std::min({r.depth, dflash_geom_.Proposals(), cap_ - r.pos - 1});
      if (max_d_full > 0) {
        const int s_arr[1] = {r.slot};
        const int l_arr[1] = {max_d_full};
        planned_d = exact_ ? max_d_full : dflash_gpu_->PlanAdaptiveDFlashWidth(s_arr, l_arr);
        const bool have_prior = slot_->prior.Data() ? slot_->prior_valid : (logit_rows_ > 0);
        ran_dmtp = wave16::dmtp_seed && hybrid_on && r.mtp && !exact_ && metadata_.Data() && have_prior &&
                   FuseDecode(1) && dflash_gpu_->DmtpMode() != 0;
        if (ran_dmtp) LaunchDmtpStep0(r.token, r.pos);
        DraftDFlash2One(r.slot, r.token, r.pos, planned_d, r.route.top_k, /*allow_tree=*/r.trim_drafts == nullptr,
                        ran_dmtp, input, fork, /*allow_alts=*/r.trim_drafts == nullptr);
        if (r.trim_drafts && !fork.Branched() && input.size() > 1) {
          const int legal = std::clamp(
              r.trim_drafts(r.trim_ctx, std::span<const int>(input).subspan(1)), 0, int(input.size()) - 1);
          input.resize(size_t(1 + legal));
        }
      }
    }
    const int M = int(input.size());
    const bool use_wide = (M > kLookupRows) || (exact_ && fork.Branched());
    struct VerifyGuard {
      Network& net;
      ~VerifyGuard() {
        net.dflash_capture_taps_ = false;
        net.dflash_tap_row_offset_ = 0;
        net.dflash_wide_verify_ = false;
        net.dflash_wide_fork_ = {};
        net.fork_ = {};
        net.verifying_ = false;
        net.gdp_mapped_verify_ = false;
      }
    } vguard{*this};

    dflash_capture_taps_ = true;
    dflash_tap_row_offset_ = decode_tap_off;
    verifying_ = (M > 1);
    if (use_wide) {
      dflash_wide_verify_ = true;
      dflash_wide_fork_ = fork;
    } else if (fork.Branched()) {
      fork_ = NarrowDFlashFork(fork);
    }

    struct RestoreDump {
      Network& n;
      uint64_t mask;
      bool active;
      ~RestoreDump() {
        if (active) n.dump_thinking_mask_ = mask;
      }
    } dump_restore{*this, dump_thinking_mask_, route_dump_.Enabled()};
    if (route_dump_.Enabled()) dump_thinking_mask_ = r.thinking ? ~uint64_t(0) : 0ull;

    RouteDumpBufferScope dump_scope(*this, RouteDumpActive() && M > 1);
    auto run_target = [&] { Target(input, r.pos, M); };
    if (!r.route.NonNative()) run_target();
    else WithRoutes({&r.route, 1}, run_target);

    const int end = accept(0, 0, input, fork);
    Require(end >= 1 && end <= M, "invalid DFlash2 committed window");
    const int last = end - 1;
    int8_t path_buf[dflash::kBlockRows];
    const int depth = fork.Path(last, path_buf);
    const int kept = depth + 1;
    if (dump_scope.active) {
      std::array<int, dflash::kBlockRows> committed_rows{};
      for (int d = 0; d <= depth; ++d) committed_rows[size_t(d)] = int(path_buf[d]);
      dump_scope.Flush(std::span<const int>(committed_rows.data(), size_t(kept)));
    }
    // Compact lateral accepted path rows in topological order (src >= d always).
    float* logit_base = dflash_wide_logits_ ? Scores() : a_->logits;
    for (int d = 1; d <= depth; ++d) {
      const int src = int(path_buf[d]);
      if (src == d) continue;
      for (int j = 0; j < kDsa; ++j) slot_->kv[j].Promote(r.pos + d, r.pos + src);
      Buffer::Copy(a_->hidden + d * kWidth, a_->hidden + src * kWidth, kWidth * sizeof(float));
      if (screened_) Buffer::Copy(Screen()->hidden + d * kWidth, Screen()->hidden + src * kWidth, kWidth * sizeof(float));
      Buffer::Copy(logit_base + d * kVocab, logit_base + src * kVocab, kVocab * sizeof(float));
      if (slot_->race.temperature > 0) packets_[d] = packets_[src];
      else selected_[d] = selected_[src];
      host_.clear();
    }
    logit_rows_ = kept;
    if (M > 1) {
      if (use_wide) {
        dflash2_gpu::LaunchWideGdpAccept(reinterpret_cast<float*>(slot_->live.Data()), dflash_gpu_->WideGdpSaved(),
                                         last, fork, nullptr);
      } else if (gdp_mapped_verify_) {
        slot_->gdp_map.Commit(kept, last, fork_);
      } else {
        gpu::Accept(slot_->live.Data(), slot_->saved.Data(), kept, last, fork_);
      }
    }
    if (!exact_ && slot_->prior.Data()) {
      Buffer::Copy(slot_->prior.Data(), logit_base + depth * kVocab, kVocab * sizeof(float));
      slot_->prior_valid = true;
    }
    if (hybrid_on && r.mtp && kept > 0) {
      // Keep the 1-layer MTP draft KV 100% synced; when dmtp ran step 0 at r.pos-1, skip row 0!
      int committed_toks[dflash::kBlockRows]{};
      for (int d = 0; d < kept; ++d) committed_toks[d] = input[size_t(path_buf[d])];
      if (ran_dmtp) {
        if (kept > 1) Teach({committed_toks + 1, size_t(kept - 1)}, r.pos, /*use_anchor=*/false);
      } else {
        Teach({committed_toks, size_t(kept)}, r.pos - 1, /*use_anchor=*/true);
      }
    }
    Buffer::Copy(slot_->Anchor(), a_->hidden + depth * kWidth, kWidth * sizeof(float));
    dflash_gpu_->CommitCapturedPath(r.slot, decode_tap_off, path_buf, kept, r.pos);
    if (hybrid_on || planned_d > 0) {
      const float dt_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
      if (planned_d > 0) {
        dflash_gpu_->ObserveAdaptiveDFlashWidth(1, r.slot, std::max(0, kept - 1), planned_d, max_d_full,
                                                double(dt_ms) * 1e-3);
      }
      if (hybrid_on) {
        arb.ObserveTimed(/*used_dflash=*/true, std::max(0, M - 1), std::max(0, kept - 1), kept, dt_ms,
                         dflash_gpu_->EwmaArbiterEnabled());
      }
    }
    CheckLaunch();
    return;
  }

  // Multi-stream batched DFlash2 (C = 2..8): ONE batched draft pass amortizes drafter & head weights by C,
  // and per-request ragged packing allocates DecodeRows() across heterogeneous lanes (default ON in fast mode).
  Require(!rows.empty() && rows.size() <= kMaxSlots && metadata_.Data(), "invalid batched DFlash2 slots");
  const auto batch_t0 = std::chrono::steady_clock::now();
  const bool use_ragged = !exact_ && dflash_gpu_->RaggedEnabled();
  const int row_budget = DecodeRows();
  int free_draft_rows = std::max(0, row_budget - int(rows.size()));
  int reserved_lookup_drafts = 0;
  double reserved_lookup_expected = 0.0;
  gpu::Windows windows{};
  unsigned used = 0;
  std::vector<size_t> draft_row_indices;
  std::vector<dflash2_gpu::BatchSlotDesc> draft_descs;
  std::array<int, kMaxSlots> batch_slots{}, batch_limits{}, verified_drafts{};
  int batch_df_n = 0;
  int max_route_k = kTop;
  draft_row_indices.reserve(rows.size());
  draft_descs.reserve(rows.size());

  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    Require(r.slot >= 0 && r.slot < kMaxSlots && slots_[r.slot] && !(used & (1u << r.slot)) &&
                r.pos > 0 && r.pos < cap_,
            "invalid batched DFlash2 slot window");
    used |= 1u << r.slot;
    max_route_k = std::max(max_route_k, r.route.top_k);
    dflash_gpu_->FlushPending(r.slot);
    auto& w = windows[i];
    w.input[0] = r.token;
    w.count = 1;
    if (!r.lookup.empty()) {
      const int n = std::min({int(r.lookup.size()), kLookupRows - 1, cap_ - r.pos - 1, free_draft_rows});
      std::copy_n(r.lookup.begin(), n, w.input + 1);
      w.count += n;
      free_draft_rows -= n;
      reserved_lookup_drafts += n;
      reserved_lookup_expected += NemoRaggedDFlashPlan::LookupExpectedTokens(n);
    } else if (r.depth > 0 && r.pos <= cap_ - 2 && r.pos <= dflash_geom_.max_context - dflash_geom_.block_size) {
      const int lim = std::min({r.depth, kLookupRows - 1, dflash_geom_.Proposals(), cap_ - r.pos - 1});
      if (lim > 0) {
        batch_slots[size_t(batch_df_n)] = r.slot;
        batch_limits[size_t(batch_df_n)] = lim;
        ++batch_df_n;
      }
    }
  }
  const int uniform_cap =
      std::min(BatchDFlashDepth(int(rows.size()), row_budget, false), batch_df_n > 0 ? free_draft_rows / batch_df_n : 0);
  const int batch_adaptive_cap =
      (!use_ragged && !exact_ && batch_df_n > 0)
          ? dflash_gpu_->PlanAdaptiveDFlashWidth({batch_slots.data(), size_t(batch_df_n)},
                                                 {batch_limits.data(), size_t(batch_df_n)})
          : (kLookupRows - 1);

  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    if (!r.lookup.empty() || r.depth <= 0 || r.pos > cap_ - 2 ||
        r.pos > dflash_geom_.max_context - dflash_geom_.block_size) {
      continue;
    }
    const int lane_cap = use_ragged ? free_draft_rows : std::min({uniform_cap, batch_adaptive_cap, free_draft_rows});
    const int max_d = std::min({r.depth, kLookupRows - 1, dflash_geom_.Proposals(), cap_ - r.pos - 1, lane_cap});
    if (max_d > 0) {
      draft_row_indices.push_back(i);
      draft_descs.push_back(dflash_gpu_->MakeSlotDesc(r.slot, r.token, r.pos, max_d, slots_[r.slot]->race.temperature,
                                                      slots_[r.slot]->race.seed, DFlashSlotPrior(r.slot)));
    }
  }

  std::vector<dflash2_gpu::DraftLinearOut> batch_out;
  if (!draft_descs.empty()) {
    DraftDFlash2Batch(draft_descs, max_route_k, batch_out, use_ragged);
    for (size_t bi = 0; bi < draft_row_indices.size(); ++bi) {
      const auto& r = rows[draft_row_indices[bi]];
      int avail = std::clamp(batch_out[bi].count, 0, std::min(draft_descs[bi].max_d, kLookupRows - 1));
      if (r.trim_drafts && avail > 0) {
        avail = std::clamp(r.trim_drafts(r.trim_ctx, {batch_out[bi].tokens, size_t(avail)}), 0, avail);
      }
      batch_out[bi].count = avail;
    }
    if (use_ragged) {
      NemoRaggedDFlashPlan plan{};
      for (size_t bi = 0; bi < draft_row_indices.size(); ++bi) {
        const size_t idx = draft_row_indices[bi];
        const int avail = std::clamp(batch_out[bi].count, 0, std::min(draft_descs[bi].max_d, kLookupRows - 1));
        plan.Include(int(bi), dflash_gpu_->RaggedCal(rows[idx].slot),
                     std::span<const float>(batch_out[bi].probs, size_t(avail)), avail);
      }
      const auto chosen = plan.Choose(int(rows.size()), int(draft_row_indices.size()), row_budget,
                                      reserved_lookup_drafts, reserved_lookup_expected);
      for (size_t bi = 0; bi < draft_row_indices.size(); ++bi) {
        auto& w = windows[draft_row_indices[bi]];
        const int n = std::clamp(chosen[bi], 0, std::min({batch_out[bi].count, draft_descs[bi].max_d, kLookupRows - 1}));
        for (int j = 0; j < n; ++j) w.input[1 + j] = batch_out[bi].tokens[j];
        w.count = 1 + n;
        verified_drafts[bi] = n;
      }
    } else {
      for (size_t bi = 0; bi < draft_row_indices.size(); ++bi) {
        auto& w = windows[draft_row_indices[bi]];
        const int max_d = draft_descs[bi].max_d;
        const int n = std::clamp(batch_out[bi].count, 0, std::min(max_d, kLookupRows - 1));
        for (int j = 0; j < n; ++j) w.input[1 + j] = batch_out[bi].tokens[j];
        w.count = 1 + n;
        verified_drafts[bi] = n;
      }
    }
  }

  gpu::Pass p{};
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    auto& w = windows[i];
    auto& s = *slots_[r.slot];
    w.first = p.count;
    p.verify |= w.count > 1;
    if (exact_) MaterializeLive(s);
    p.gdp[p.sequences++] = {reinterpret_cast<float*>(s.live.Data()), reinterpret_cast<float*>(s.saved.Data()),
                            w.first, w.count, s.gdp_map};
    for (int j = 0; j < w.count; ++j) {
      for (int l = 0; l < kDsa; ++l) p.attention[l].Add(s.kv[l], r.pos + j);
      p.Append(w.input[j], r.pos + j, s.race);
    }
  }
  Require(p.count <= row_budget && p.count <= gpu::kBatchRows, "batched DFlash2 row budget exceeded");

  PassScope scope(pass_, logit_rows_, p, &batch_ablate_active_, &batch_stock_mask_);
  if (ablation_active_) {
    if (!ablate_request_mode_) {
      batch_ablate_active_ = true;
      batch_stock_mask_ = 0;
    } else {
      std::vector<bool> row_ablate;
      row_ablate.reserve(size_t(p.count));
      for (size_t i = 0; i < rows.size(); ++i) {
        const bool on = slots_[rows[i].slot]->ablate;
        for (int j = 0; j < windows[i].count; ++j) row_ablate.push_back(on);
      }
      batch_stock_mask_ = BuildBatchStockMask(row_ablate, batch_ablate_active_);
    }
  }
  Buffer::Upload(DevicePass(), &p, sizeof(p));

  struct BatchTapGuard {
    Network& n;
    ~BatchTapGuard() {
      n.dflash_capture_taps_ = false;
      n.dflash_tap_row_offset_ = 0;
    }
  } btguard{*this};
  dflash_capture_taps_ = true;
  dflash_tap_row_offset_ = decode_tap_off;

  struct RestoreBatchDump {
    Network& n;
    uint64_t mask;
    bool active;
    ~RestoreBatchDump() {
      if (active) {
        n.dump_thinking_mask_ = mask;
        n.dump_batch_slots_.clear();
      }
    }
  } dump_guard{*this, dump_thinking_mask_, route_dump_.Enabled()};
  if (route_dump_.Enabled()) {
    uint64_t mask = 0;
    dump_batch_slots_.clear();
    dump_batch_slots_.reserve(size_t(p.count));
    for (size_t i = 0; i < rows.size(); ++i) {
      for (int j = 0; j < windows[i].count; ++j) {
        const int row_idx = windows[i].first + j;
        if (rows[i].thinking && row_idx < 64) mask |= uint64_t(1) << row_idx;
        dump_batch_slots_.push_back(uint16_t(rows[i].slot));
      }
    }
    dump_thinking_mask_ = mask;
  }

  RouteDumpBufferScope dump_scope(*this, RouteDumpActive() && p.verify);
  auto target = [&] { Target({p.tokens, size_t(p.count)}, 0, p.count); };
  if (std::any_of(rows.begin(), rows.end(), [](const auto& r) { return r.route.NonNative(); })) {
    std::array<MoeRoute, gpu::kBatchRows> routes;
    for (size_t i = 0; i < rows.size(); ++i)
      std::fill_n(routes.begin() + windows[i].first, windows[i].count, rows[i].route);
    WithRoutes(std::span(routes).first(p.count), target);
  } else {
    target();
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    auto& w = windows[i];
    w.kept = accept(int(i), w.first, {w.input, size_t(w.count)}, {});
    Require(w.kept > 0 && w.kept <= w.count, "invalid batched DFlash2 committed row count");
  }
  if (dump_scope.active) {
    std::vector<int> committed_rows;
    committed_rows.reserve(size_t(p.count));
    for (size_t i = 0; i < rows.size(); ++i) {
      for (int j = 0; j < windows[i].kept; ++j) committed_rows.push_back(windows[i].first + j);
    }
    dump_scope.Flush(committed_rows);
  }
  // No lane ran an MTP proposal. Include each root in teacher forcing
  // so a batch that contracts to C1 can immediately resume thinking.
  if (DFlashHybrid()) {
    std::array<DecodeRow, kMaxSlots> teach;
    std::copy(rows.begin(), rows.end(), teach.begin());
    for (size_t i = 0; i < rows.size(); ++i) teach[i].depth = 0;
    CommitBatch(std::span(teach).first(rows.size()), windows);
  } else {
    CommitBatch(rows, windows);
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    dflash_gpu_->CommitCapturedLinear(rows[i].slot, decode_tap_off + windows[i].first, windows[i].kept, rows[i].pos);
  }
  if (use_ragged && !draft_row_indices.empty()) {
    for (size_t bi = 0; bi < draft_row_indices.size(); ++bi) {
      const size_t idx = draft_row_indices[bi];
      const int vd = verified_drafts[bi];
      if (vd > 0) {
        dflash_gpu_->RaggedCal(rows[idx].slot).Observe(
            std::span<const float>(batch_out[bi].probs, size_t(vd)), std::max(0, windows[idx].kept - 1));
      }
    }
  } else if (!exact_ && !draft_row_indices.empty()) {
    const double dt_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - batch_t0).count();
    const int eff_cap = std::min(uniform_cap, batch_adaptive_cap);
    for (size_t bi = 0; bi < draft_row_indices.size(); ++bi) {
      const size_t idx = draft_row_indices[bi];
      const int max_lim = std::min({rows[idx].depth, kLookupRows - 1, dflash_geom_.Proposals(),
                                    cap_ - rows[idx].pos - 1, uniform_cap});
      dflash_gpu_->ObserveAdaptiveDFlashWidth(int(rows.size()), rows[idx].slot, std::max(0, windows[idx].kept - 1),
                                              eff_cap, max_lim, dt_sec);
    }
  }
  scope.Publish();
}
}  // namespace crucible::nemochonk
