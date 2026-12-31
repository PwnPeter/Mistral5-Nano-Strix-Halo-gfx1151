// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace crucible::nemochonk {
// Each dense layer feeds a GDP reader or the final readout. Neither
// needs an MX input, so the last W2 block can write the next row directly.
inline void Network::FinishDense(const DenseWeights& w,int m,size_t layer) {
  static_assert(kPattern.back()=='-' && [] {
    for (size_t i=1;i<kPattern.size();++i)
      if (kPattern[i-1]=='-' && kPattern[i]!='M') return false;
    return true;
  }());
  const bool last=layer+1==kPattern.size();
  const auto first=last ? plan_.readout : plan_.layers[layer+1].first;
  kernels::WideRead second{};
  if (!last) {
    const auto extra=plan_.layers[layer+1].shortcut;
    if (extra.read) second={extra.read,extra.norm,a_->shortcut};
  }
  gpu::WideFinish finish{a_->streams,{first.read,first.norm,last ? a_->hidden : a_->x},second,wide_[layer],
                         &a_->gpu.output_done,nullptr,LayerAblate(layer)};
  if (w.w1.sidecar) {
    // Both projections use FP32 rows, including the second decode panel.
    sidecar_.Run([&](hipStream_t stream) {
      trunk::ProjectActivated(*w.w1.sidecar,a_->x,a_->gpu.prepared,m,stream);
      trunk::Project(*w.w2.sidecar,a_->gpu.prepared,a_->update,m,0,nullptr,nullptr,true,stream);
    });
    gpu::FinishWide<false>(a_->update,nullptr,m,finish);
    HIP_OK(hipGetLastError());
    return;
  }
  if (!last) finish.packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
  if (native_) {
    auto* mid=reinterpret_cast<uint16_t*>(a_->mid);
    HIP_OK(gpu::nd::ActivateDense(w.w1.strands,a_->x,mid,m));
    HIP_OK(gpu::nd::ProjectDense({w.w2.strands,mid,a_->update,kWidth,true},m));
    finish.pack_second=true;
    gpu::FinishWide<false>(a_->update,nullptr,m,finish);
    HIP_OK(hipGetLastError());
    return;
  }
  gpu::DenseInput(w.w1.q8,a_->x,a_->mid,m);
  gpu::ProjectWide<false>(a_->mid,{w.w2.q8,a_->update},nullptr,{},m,finish);
}

// A null argument leaves only the mixer on the main stream. The wait in Run
// precedes the next wide read, route dump, and every reuse of the route buffers.
template<class Main> inline void Network::QueueExperts(const ExpertWeights* next,int m,Main main) {
  if (!next || !expert_queue_.Enabled() || DynamicRouted(m)) return main(next);
  expert_queue_.Run([&](hipStream_t side) {
    gpu::RouteAndPrepare(a_->indices,a_->weights,a_->routing,UniformBiasPtr(*next,m),a_->down,m,side);
    gpu::ProjectNativeW1({next->table,a_->indices,a_->down,expert_queue_.Mid(m,a_->v),&a_->gpu},m,side);
  },[&] { main(nullptr); });
}

template<int K> inline void Network::NativeUpdate(const gpu::nd::Strands& wo,int m,const ExpertWeights* next,bool grouped) {
  if (!next) return gpu::ProjectNativeUpdate<K>(nullptr,wo,m);
  if (DynamicRouted(m)) {
    gpu::ProjectRoutedW1<6>(next->table,a_->indices,RoutedScratch(),MakeFusedPlan(m,next).Slots(),
                            a_->down,a_->expert_mid,{},nullptr,m);
    return gpu::ProjectNativeUpdate<K>(nullptr,wo,m);
  }
  const gpu::ExpertGrid grid{next->table,a_->indices,a_->down,a_->expert_mid,&a_->gpu};
  gpu::ProjectNativeUpdate<K>(&grid,wo,m,grouped);
}

inline void Network::NativeGdpInputs(const RecurrentWeights& w,int m,const ExpertWeights* next) {
  constexpr int stride=kernels::kGdpInput, logits=kernels::kGdpLogits;
  const void *x=a_->gpu.prepared, *shortcut=a_->shortcut;
  float *y=a_->expert_mid, *decay=a_->beta;
  const gpu::nd::Strands jobs[]={
      {w.q.strands,x,y,stride,true}, {w.k.strands,x,y+trunk::kGdpKey,stride,true},
      {w.v.strands,x,y+trunk::kGdpValue,stride,true}, {w.gate.strands,x,y+trunk::kGdpGate,stride,true},
      {w.decay.strands,x,decay,logits,true}, {w.beta.strands,x,decay+kernels::kGdpHeads,logits,true},
      {next ? next->gate.lossless.strands : kernels::strand::View{},shortcut,a_->routing,kExperts,false},
      {next ? next->down.lossless.strands : kernels::strand::View{},shortcut,a_->down,kLatent,false}};
  HIP_OK(gpu::nd::ProjectInputs(std::span(jobs).first(next ? 8 : 6),m));
}

// The routes of the experts after a mixer that has no grid for them.
inline void Network::NativeRoute(const ExpertWeights& next,int m) {
  if (!DynamicRouted(m)) return gpu::RouteAndPrepare(a_->indices,a_->weights,a_->routing,UniformBiasPtr(next,m),a_->down,m);
  kernels::routed::Route<<<m,kExperts>>>(MakeFusedPlan(m,&next),{a_->indices,a_->weights,a_->routing,next.bias},
                                         RoutedScratch().slot_row,a_->down);
  HIP_OK(hipGetLastError());
}

// Attention with the target weights as in the checkpoint. The kernels between the grids are the ones of Attention.
inline void Network::NativeDecodeAttention(const AttentionWeights& w,int m,int pos,int layer,const ExpertWeights& next) {
  auto* mx=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
  const auto *raw=mx+size_t(m)*kWidth, *shortcut=reinterpret_cast<const uint16_t*>(a_->shortcut);
  const int context=pass_ ? pass_->attention[layer].context : pos+m;
  const bool tree=dflash_wide_verify_ && dflash_wide_fork_.Branched();
  const bool all=context<=kernels::kDsaTopK && !tree;  // Each query sees its whole prefix, so there is no index query.
  const gpu::nd::Strands jobs[]={
      {w.q.strands,mx,a_->q,4096,true}, {w.k.strands,mx,a_->k,256,true}, {w.v.strands,mx,a_->v,256,true},
      {w.ik.lossless.strands,raw,a_->ik,128,true}, {next.gate.lossless.strands,shortcut,a_->routing,kExperts,false},
      {next.down.lossless.strands,shortcut,a_->down,kLatent,false}, {w.iw.lossless.strands,raw,a_->iw,4,true}};
  HIP_OK(gpu::nd::ProjectInputs(std::span(jobs).first(all ? 6 : 7),m));
  QueueExperts(&next,m,[&](const ExpertWeights* sync) {
    const bool routed=sync && DynamicRouted(m);
    const auto plan=routed ? MakeFusedPlan(m,&next) : gpu::FusedRoutePlan{};
    const vector_ops::Router router{a_->indices,a_->weights,a_->routing,routed ? next.bias : UniformBiasPtr(next,m)};
    const gpu::Routing uniform=sync ? gpu::Routing{router,a_->down} : gpu::Routing{};
    const gpu::AttentionQueue queue=wave11::attention_queue && sync && !routed && m>1
        ? gpu::AttentionQueue{a_->indices,a_->gpu.tiles,a_->gpu.perm,a_->gpu.ordinal,m*kTop} : gpu::AttentionQueue{};
    if (all) {
      const gpu::CacheRows cache{slot_->kv[layer].Row(pos),pass_ ? DevicePass()->attention[layer].rows : nullptr};
      auto attend=[&](auto route) {
        gpu::DecodeAttention<false,decltype(route)>(&a_->gpu.attention,cache,a_->q,a_->k,a_->v,
            {nullptr,a_->ik,w.k_norm,w.k_bias,128,false},a_->heads,m,context,route,fork_,queue);
      };
      if (routed) attend(gpu::DynamicRouting{plan,router,RoutedScratch().slot_row,a_->down});
      else attend(uniform);
      return NativeUpdate<4096>({w.out.strands,a_->heads,a_->update,kWidth,true},m,sync,bool(queue));
    }
    const bool single=wave10::indexed && !pass_ && !tree && !prefill_ && !dflash_wide_verify_ && m<=kLookupRows;
    const bool combined=wave7::dispatch && wave8::dispatch && (pass_ || single) && context>kernels::kDsaTopK;
    if constexpr (wave7::dispatch) {
      gpu::IndexNormPack<<<2*m,vector_ops::kNormThreads>>>(
          {a_->ik,a_->ik,w.k_norm,w.k_bias,128,!w.k_bias},
          {nullptr,a_->x,w.q_norm,w.q_bias,kWidth,!w.q_bias},mx,m);
      HIP_OK(hipGetLastError());
      if (sync && !combined) NativeRoute(next,m);
    } else {
      Norm(a_->ik,a_->ik,w.k_norm,m,128,w.k_bias);
      if (sync) NativeRoute(next,m);
      Norm(a_->temp,a_->x,w.q_norm,m,kWidth,w.q_bias);
      kernels::g64::PackPrepared<false><<<m*kWidth/256,256>>>(a_->temp,mx);
      HIP_OK(hipGetLastError());
    }
    const gpu::nd::Strands query{w.iq.strands,mx,a_->iq,512,true};
    HIP_OK(gpu::nd::ProjectPacked(query,m));
    if (combined) {
      const gpu::CacheRows cache{slot_->kv[layer].Row(pos),pass_ ? DevicePass()->attention[layer].rows : nullptr};
      auto* a=&a_->gpu.attention;
      auto pack=[&](auto route) {
        gpu::PackIndexedRoute<decltype(route)><<<route.down ? 2*m : m,kExperts>>>(
            cache,a_->k,a_->v,a_->iq,a_->ik,a_->iw,a->queries,m,route);
        HIP_OK(hipGetLastError());
      };
      if (routed) pack(gpu::DynamicRouting{plan,router,RoutedScratch().slot_row,a_->down});
      else pack(uniform);
      if (pass_) gpu::AttendBatch<gpu::PrepareMx>(pass_->attention[layer],a,a_->q,a_->k,a_->v,a_->iq,a_->ik,
                                                 a_->iw,a_->heads,false,cache.batch,queue);
      else gpu::AttendIndexed(a,cache.first,a_->q,a_->heads,m,fork_,queue);
      return NativeUpdate<4096>({w.out.strands,a_->heads,a_->update,kWidth,true},m,sync,bool(queue));
    }
    if (pass_) gpu::AttendBatch(pass_->attention[layer],&a_->gpu.attention,a_->q,a_->k,a_->v,a_->iq,a_->ik,
                                a_->iw,a_->heads,false,DevicePass()->attention[layer].rows);
    else if (tree) AttendWideTree16(layer,pos,m);
    else slot_->kv[layer].Attend(&a_->gpu.attention,a_->q,a_->k,a_->v,a_->iq,a_->ik,a_->iw,a_->heads,
                                 pos,m,false,exact_,prefill_,Tiles(),fork_);
    NativeUpdate<4096>({w.out.strands,Prepare(a_->heads,m*4096),a_->update,kWidth,true},m,sync);
  });
}

// The residual write of an MoE layer, together with the reads of the GDP layer after it.
inline gpu::WideFinish Network::MixtureFinish(size_t layer) {
  static_assert([] {
    for (size_t i=0;i<kPattern.size();++i)
      if (kPattern[i]=='E' && (i+1==kPattern.size() || kPattern[i+1]!='M')) return false;
    return true;
  }());
  const auto& next=plan_.layers[layer+1];
  kernels::WideRead first{next.first.read,next.first.norm,a_->x};
  kernels::WideRead second{};
  if (next.shortcut.read) second={next.shortcut.read,next.shortcut.norm,a_->shortcut};
  return {a_->streams,first,second,wide_[layer],&a_->gpu.output_done,nullptr,LayerAblate(layer)};
}

inline void Network::NativeDecodeMixture(const ExpertWeights& w,int m,gpu::WideFinish finish) {
  // The DSA keys are in the cache already, so the shared activation can use their rows.
  auto* shared=a_->k;
  auto* mid=reinterpret_cast<uint16_t*>(a_->mid);
  const gpu::nd::Strands w1{w.shared.w1.strands,a_->x,shared,kInner,true};
  if (DynamicRouted(m)) {
    const auto plan=MakeFusedPlan(m);
    gpu::ProjectRoutedW2<5>(w.table,a_->indices,RoutedScratch(),plan.Slots(),a_->expert_mid,a_->gpu.expert_out,
                            {},nullptr,nullptr,m,&a_->gpu);
    HIP_OK(gpu::nd::ProjectPacked(w1,m));
    HIP_OK(kernels::routed::LaunchMixNorm(plan,a_->mixture,a_->gpu.expert_out,a_->weights,w.norm,shared,mid));
  } else {
    const auto* routed=expert_queue_.Enabled() ? expert_queue_.Mid(m,a_->v) : a_->expert_mid;
    gpu::ProjectNativeShared({w.table,a_->indices,routed,a_->gpu.expert_out,&a_->gpu},w1,m);
    gpu::MixAndNormalize(a_->mixture,a_->gpu.expert_out,a_->weights,w.norm,m,shared,mid);
  }
  HIP_OK(gpu::nd::ProjectOutputs({w.shared.w2.strands,mid,a_->update,kWidth,true},
                                 {w.up.lossless.strands,a_->mixture,a_->routed,kWidth,true},m));
  finish.packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
  finish.pack_second=true;
  gpu::FinishWide<true>(a_->update,a_->routed,m,finish);
  HIP_OK(hipGetLastError());
}

// Both shortcut projections are ready before the recurrent scan starts.
inline void Network::DecodeGdp(const RecurrentWeights& w,int m,int layer,const ExpertWeights* next) {
  // Unlike the prompt layout, decay/beta and routing are live together.
  static_assert(std::size_t(gpu::kFusedRows)*kernels::kGdpLogits<=kExactChunk*72);
  static_assert(kPattern.find("MM")==std::string_view::npos && kPattern.find("*M")==std::string_view::npos);
  const auto* input=m>6 ? a_->gpu.prepared : a_->x;
  gpu::InputGrid grid{input,a_->x,a_->shortcut,{w.input,a_->expert_mid},{},{},{w.logits,a_->beta},{},{}};
  if (next) {
    grid.gate={next->gate.q8,a_->routing};
    grid.down={next->down.q8,a_->down};
  }
  // A zero-width main range leaves only logits and the optional shortcut in the stock grid.
  static_assert(trunk::kGdpStride==kernels::kGdpInput);
  auto project=[&] { gpu::ProjectInput<4,8>(grid,m); };
  if (native_) NativeGdpInputs(w,m,next);
  else if (w.sidecar.q && m==1) {
    w.sidecar.Launch<1>(a_->x,a_->expert_mid,nullptr,gpu::GdpExtras{grid});
  } else if (w.sidecar.q) {
    sidecar_.Run([&](hipStream_t stream) { w.sidecar.ProjectInto(a_->x,a_->expert_mid,m,true,stream); },project);
  } else project();
  QueueExperts(next,m,[&](const ExpertWeights* sync) { GdpUpdate(w,m,layer,sync); });
}

inline void Network::GdpUpdate(const RecurrentWeights& w,int m,int layer,const ExpertWeights* next) {
  const gpu::nd::Strands native_out{w.out.lossless.strands,a_->heads,a_->update,kWidth,true};
  kernels::GdpRows io{a_->expert_mid,a_->beta,a_->heads,kernels::kGdpInput,kernels::kGdpLogits,
                      kernels::kGdpOutput,true};
  const kernels::GdpState live_base{reinterpret_cast<float*>(slot_->live.Data()),nullptr};
  const kernels::GdpState saved_base{reinterpret_cast<float*>(slot_->saved.Data()),nullptr};
  if (dflash_wide_verify_) {
    dflash2_gpu::LaunchWideGdpScan(m, w.params, io, reinterpret_cast<float*>(slot_->live.Data()),
                                   dflash_gpu_->WideGdpSaved(), layer, dflash_wide_fork_, nullptr);
    if (native_) {
      if (next) NativeRoute(*next, m);
      return NativeUpdate<1536>(native_out, m, next);
    }
    if (!next) return Bf(a_->update, a_->heads, w.out, m, kWidth, 1536);
    if (DynamicRouted(m)) {
      const auto plan = MakeFusedPlan(m, next);
      const auto scratch = RoutedScratch();
      kernels::routed::Route<<<m, kExperts>>>(plan, {a_->indices, a_->weights, a_->routing, next->bias},
                                              scratch.slot_row, a_->down);
      HIP_OK(hipGetLastError());
      const gpu::Projection wo = w.out.sidecar ? gpu::Projection{} : gpu::Projection{w.out.q8, a_->update};
      sidecar_.WithProjection(w.out.sidecar, a_->heads, a_->update, m, [&] {
        gpu::ProjectRoutedW1<6>(next->table, a_->indices, scratch, plan.Slots(), a_->down, a_->expert_mid, wo,
                                a_->heads, m);
      });
      return;
    }
    gpu::RouteAndPrepare(a_->indices, a_->weights, a_->routing, UniformBiasPtr(*next, m), a_->down, m);
    sidecar_.WithProjection(w.out.sidecar, a_->heads, a_->update, m, [&] {
      gpu::ProjectExperts<6, false>({next->table, a_->indices, a_->down, a_->expert_mid, &a_->gpu},
                                    {w.out.q8, a_->update}, a_->heads, m);
    });
    return;
  }
  if (!next) {
    if (pass_) RunRecurrent(io,w.params,layer);
    else if (fork_.Branched()) {
      kernels::gdp_detail::scan<512,true,false,true,true><<<kernels::kGdpHeads,512>>>(
          m,w.params,io,live_base,saved_base,nullptr,layer,fork_,slot_->gdp_map);
      HIP_OK(hipGetLastError());
    } else if (verifying_) {
      kernels::gdp_detail::scan<512,true,false,false,true><<<kernels::kGdpHeads,512>>>(
          m,w.params,io,live_base,saved_base,nullptr,layer,{},slot_->gdp_map);
      HIP_OK(hipGetLastError());
    } else {
      kernels::gdp_detail::scan<512,false,false,false,true><<<kernels::kGdpHeads,512>>>(
          m,w.params,io,live_base,saved_base,nullptr,layer,{},slot_->gdp_map);
      HIP_OK(hipGetLastError());
    }
    if (native_) return NativeUpdate<1536>(native_out,m,nullptr);
    return Bf(a_->update,a_->heads,w.out,m,kWidth,1536);
  }
  const dim3 blocks(kernels::kGdpHeads+m,pass_ ? pass_->sequences : 1);
  auto run_scan=[&](auto route) {
    using RouteArg=decltype(route);
    auto launch=[&]<bool Batch,bool Save,bool Tree=false>() {
      gpu::ScanRoute<Save,Batch,Tree,true,RouteArg><<<blocks,512>>>(m,w.params,io,live_base,saved_base,
                                                Batch ? DevicePass()->gdp : nullptr,layer,route,fork_,slot_->gdp_map);
      HIP_OK(hipGetLastError());
    };
    if (pass_) {
      if (pass_->verify) launch.template operator()<true,true>();
      else launch.template operator()<true,false>();
    } else if (fork_.Branched()) launch.template operator()<false,true,true>();
    else if (verifying_) launch.template operator()<false,true>();
    else launch.template operator()<false,false>();
  };
  if (DynamicRouted(m)) {
    const auto plan=MakeFusedPlan(m,next);
    const auto scratch=RoutedScratch();
    run_scan(gpu::DynamicRouting{plan,{a_->indices,a_->weights,a_->routing,next->bias},scratch.slot_row,a_->down});
    if (native_) return NativeUpdate<1536>(native_out,m,next);
    const gpu::Projection wo=w.out.sidecar ? gpu::Projection{} : gpu::Projection{w.out.q8,a_->update};
    sidecar_.WithProjection(w.out.sidecar,a_->heads,a_->update,m,[&] {
      gpu::ProjectRoutedW1<6>(next->table,a_->indices,scratch,plan.Slots(),a_->down,a_->expert_mid,wo,a_->heads,m);
    });
    return;
  }
  run_scan(gpu::Routing{{a_->indices,a_->weights,a_->routing,UniformBiasPtr(*next,m)},a_->down});
  if (native_) return NativeUpdate<1536>(native_out,m,next);
  sidecar_.WithProjection(w.out.sidecar,a_->heads,a_->update,m,[&] {
    gpu::ProjectExperts<6,false>({next->table,a_->indices,a_->down,a_->expert_mid,&a_->gpu},
                                 {w.out.q8,a_->update},a_->heads,m);
  });
}

template<int Bits,bool Draft> inline void Network::DecodeMixture(const ExpertWeights& w,int m,size_t layer) {
  // The ordinary shared and routed W1 outputs alias each other. DSA keys
  // are already cached, so reuse their space for the shared activation.
  static_assert(gpu::kFusedRows*kInner<=kExactChunk*9216);
  auto* shared=a_->k;
  auto* packed=Bits==5 && m>6 && !w.shared.w2.sidecar ? reinterpret_cast<uint16_t*>(a_->mid) : nullptr;
  if constexpr (!Draft) {
    if (RouteDumpActive()) DumpGpuIndices(w.moe_index,m,DynamicRouted(m));
    if (native_) return NativeDecodeMixture(w,m,MixtureFinish(layer));
  }
  if (!Draft && DynamicRouted(m)) {
    // Routed W1 already ran during the preceding w.out and WideDecode prepared expert_mid.
    static_assert(gpu::kFusedRows<=kernels::routed::kSharedRows);
    const auto plan=MakeFusedPlan(m);
    const gpu::Projection sh=w.shared.w1.sidecar ? gpu::Projection{} : gpu::Projection{w.shared.w1.q8,shared};
    sidecar_.WithProjection(w.shared.w1.sidecar,a_->x,shared,m,[&] {
      gpu::ProjectRoutedW2<Bits>(w.table,a_->indices,RoutedScratch(),plan.Slots(),
                                 a_->expert_mid,a_->gpu.expert_out,sh,a_->x,packed,m,&a_->gpu);
    });
    HIP_OK(kernels::routed::LaunchMixNorm(plan,a_->mixture,a_->gpu.expert_out,a_->weights,w.norm,shared,packed));
  } else {
    sidecar_.WithProjection(w.shared.w1.sidecar,a_->x,shared,m,[&] {
      gpu::ProjectExperts<Bits,true>({w.table,a_->indices,a_->expert_mid,a_->gpu.expert_out,&a_->gpu},
                                    {w.shared.w1.q8,shared},a_->x,m);
    });
    gpu::MixAndNormalize(a_->mixture,a_->gpu.expert_out,a_->weights,w.norm,m,shared,packed);
  }
  if constexpr (Draft) {
    gpu::ProjectPair<Bits>(packed ? a_->mid : shared,{w.shared.w2.q8,a_->update},a_->mixture,{w.up.q8,a_->routed},m);
  } else {
    auto finish=MixtureFinish(layer);
    if (w.shared.w2.sidecar) {
      if (m==1) gpu::ProjectTrunkUp(*w.shared.w2.sidecar,shared,a_->update,a_->mixture,{w.up.q8,a_->routed});
      else sidecar_.WithProjection(w.shared.w2.sidecar,shared,a_->update,m,[&] {
        gpu::ProjectPair<Bits>(nullptr,{},a_->mixture,{w.up.q8,a_->routed},m);
      });
      gpu::FinishWide<true>(a_->update,a_->routed,m,finish);
      HIP_OK(hipGetLastError());
      return;
    }
    finish.packed=reinterpret_cast<uint16_t*>(a_->gpu.prepared);
    gpu::ProjectWide(packed ? a_->mid : shared,{w.shared.w2.q8,a_->update},a_->mixture,{w.up.q8,a_->routed},m,finish);
  }
}

inline void Network::DraftScores(float* logits,int rows,const float* h) {
  const float* hidden=h ? h : a_->feedback;
  // Rollback truncates logit_rows_ to the accepted prefix. Never rank
  // tail tokens with a rejected row or advance the target sampler.
  const float* prior = nullptr;
  if (slot_->prior.Data()) {
    Require(slot_->prior_valid,"proposal needs a target row");
    prior = reinterpret_cast<const float*>(slot_->prior.Data());
  } else {
    Require(logit_rows_>0,"proposal needs a target row");
    prior = a_->logits+(compacted_ ? 0 : logit_rows_-1)*kVocab;
  }
  if constexpr (wave18::draft_sign_shortlist && kVocab == kernels::draft_sign::kRows &&
                kWidth == kernels::draft_sign::kWidth) {
    namespace sign = kernels::draft_sign;
    auto& storage = plan_.draft_sign;
    if (rows <= 8 && (storage.Data() || storage.TryAllocate(sizeof(sign::ShortlistTable)))) {
      auto* table = reinterpret_cast<sign::ShortlistTable*>(storage.Data());
      if (!plan_.draft_sign_ready) {
        HIP_OK(sign::Build(ScreenFullMatrix(), table));
        plan_.draft_sign_ready = true;
      }
      HIP_OK(sign::Score(table, ScreenFullMatrix(), hidden, logits, rows));
      return;
    }
  }
  const auto head=DraftHeadMatrix();
  HIP_OK(kernels::g64::Draft(head,hidden,logits,rows,kVocab));
  HIP_OK(kernels::g64::DraftScreenBands(ScreenFullMatrix(),hidden,logits,prior,head.n,rows,true));
}

inline void Network::DecodeDraft(gpu::DraftSource src,int m,int pos,float* out) {
  // A teacher only populates the draft cache. It must not touch the
  // shortcut: that aliases the committed target hidden rows.
  gpu::DraftInput<<<dim3(m,2),256>>>(src,plan_.embed_norm,plan_.hidden_norm,a_->concat);
  Mx(a_->residual,a_->concat,plan_.input,m);
  gpu::DraftBranches<<<dim3(m,out ? 2 : 1),256>>>(a_->residual,plan_.attention_norm,plan_.shortcut_norm,
                                                 a_->x,a_->gpu.prepared,a_->shortcut);
  HIP_OK(hipGetLastError());
  const auto& w=plan_.draft_attention;
  if (!out) {
    gpu::ProjectInput<4,4>({a_->gpu.prepared,a_->x,nullptr,{},{w.k.q8,a_->k},{w.v.q8,a_->v},
                           {w.ik.q8,a_->ik},{},{}},m);
    gpu::CacheRows cache{slot_->kv[kDsa].Row(pos),pass_ ? DevicePass()->attention[kDsa].rows : nullptr};
    gpu::PackRoute<true><<<m,512>>>(cache,a_->k,a_->v,{nullptr,a_->ik,w.k_norm,w.k_bias,128,false},m,{});
    HIP_OK(hipGetLastError());
    return;
  }
  Attention(w,m,pos,kDsa,&plan_.draft_experts);
  gpu::DraftResidual(a_->residual,a_->update,nullptr,plan_.ffn_norm,a_->x,a_->expert_mid,m);
  DecodeMixture<4,true>(plan_.draft_experts,m);
  gpu::DraftResidual(a_->residual,a_->update,a_->routed,plan_.final_norm,out,nullptr,m);
}

inline void Network::Teach(std::span<const int> tokens, int pos, bool use_anchor) {
  // Only the draft KV and index keys survive teacher forcing. Skip attention
  // readout and the draft FFN, and project all committed predecessors together.
  const int m = int(tokens.size());
  if (!m) return;
  if (FuseDecode(m)) {
    if (m>1) Buffer::Upload(a_->gpu.tokens,tokens.data(),tokens.size_bytes());
    gpu::DraftSource src{m>1 ? plan_.embedding : Embedding(tokens[0]),m>1 ? a_->gpu.tokens : nullptr,
                         nullptr,a_->hidden,use_anchor ? slot_->Anchor() : nullptr};
    return DecodeDraft(src,m,pos,nullptr);
  }
  // The target hidden rows and optional predecessor are read-only here.
  // Each half has its own RMS. Emit directly in the draft input format.
  if (wave12::teacher && native_ && !exact_ && override_rows_.empty()) {
    Buffer::Upload(a_->gpu.tokens,tokens.data(),tokens.size_bytes());
    gpu::DraftSource src{plan_.embedding,a_->gpu.tokens,nullptr,a_->hidden,use_anchor ? slot_->Anchor() : nullptr};
    gpu::DraftInput<<<dim3(m,2),256>>>(src,plan_.embed_norm,plan_.hidden_norm,a_->concat);
    HIP_OK(hipGetLastError());
    Mx(a_->residual,a_->concat,plan_.input,m);
  } else {
    Embed(a_->temp,tokens,1);
    if (!override_rows_.empty())
      gpu::ScatterEmbedOverrides(a_->temp, vision_ws_, override_rows_, override_embeds_, 1, use_anchor ? 0 : 1, m);
    Norm(a_->temp,a_->temp,plan_.embed_norm,m);
    if (!use_anchor) {
      Buffer::Copy(a_->x,a_->hidden,m*kWidth*sizeof(float));
    } else {
      Buffer::Copy(a_->x,slot_->Anchor(),kWidth*sizeof(float));
      if (m>1) Buffer::Copy(a_->x+kWidth,a_->hidden,(m-1)*kWidth*sizeof(float));
    }
    Norm(a_->x,a_->x,plan_.hidden_norm,m);
    gpu::Concat<<<dim3(kWidth/256,m),256>>>(a_->concat,a_->temp,a_->x);
    Mx(a_->residual,Prepare(a_->concat,m*2*kWidth),plan_.input,m);
  }
  Norm(a_->x,a_->residual,plan_.attention_norm,m);
  Keys(plan_.draft_attention,Prepare(a_->x,m*kWidth),m);
  slot_->kv[kDsa].StoreDraft(a_->k,a_->v,a_->ik,pos,m);
}

inline void Network::ReadHead(const float* h,float* y,int rows) {
  auto* work=reinterpret_cast<uint32_t*>(a_->gpu.prepared);
  if (native_) HIP_OK(kernels::screen::Readout(plan_.head,h,y,rows,work));
  else HIP_OK(kernels::g64::Readout(plan_.target_head,plan_.target_tail,h,y,rows,work));
}

// The draft needs a score in every band, even if the target sampler
// excludes the entire band. Store coarse scores as the draft prior and
// put only exact scores in the selection buffer. Never expose either
// through Logits(). An ineligible row sends the whole batch to Readout.
// The packets hold the tail masses of wide races, and SelectTarget and
// BatchHead only write their items. Without a mass, the tail must be zero.
inline const float* Network::TargetScores(const float* h,float* prior,int rows) {
  static_assert(sizeof(a_->x)>=kernels::screen::max_rows*kVocab*sizeof(float));
  const bool wide=wave17::rabitq_head && wave18::screen_bound_topp && native_;
  double margin=0;
  bool tail=false;
  kernels::screen::rabitq::BoundRule rules[kernels::screen::max_rows];
  screened_=rows<=(native_ ? kernels::screen::max_rows : 8);
  for (int i=0;i<rows;++i) {
    const auto& race=pass_ ? pass_->races[i] : slot_->race;
    tail|=race.tail;
    screened_=screened_ && race.screen && race.margin>=(race.wide && wide ? kWideMargin : -6) && race.margin<=0;
    if (!screened_) continue;
    margin=std::min(margin,race.margin);
    rules[i]={race.margin,race.tail ? float(1/race.temperature) : 0};
  }
  const auto clear=[&] { if (tail) HIP_OK(hipMemsetAsync(a_->gpu.packets,0,rows*sizeof(Packet),nullptr)); };
  if (!screened_) {
    ReadHead(h,prior,rows);  // Its scratch overlaps the packets.
    clear();
    return prior;
  }
  clear();
  if (wide && (tail || margin<-6))
    HIP_OK(kernels::screen::ProjectBounded(plan_.head,Screen(),h,prior,a_->x,rows,rules,&a_->gpu.packets->tail,
                                           sizeof(Packet)/sizeof(a_->gpu.packets->tail)));
  else if (native_) HIP_OK(kernels::screen::Project(plan_.head,Screen(),h,prior,a_->x,rows,margin));
  else HIP_OK(kernels::screen::Project(plan_.target_head,plan_.target_tail,Screen(),h,prior,a_->x,rows,margin));
  return a_->x;
}
}  // namespace crucible::nemochonk
