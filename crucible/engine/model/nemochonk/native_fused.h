// SPDX-License-Identifier: Apache-2.0
// The fused decode schedule over the checkpoint weights. See fused_decode.h for the grids that these replace.
#pragma once
#include "kernels/native_decode.h"

namespace crucible::nemochonk::gpu {
namespace nd=k::native_decode;

// Wide output projections need more registers than routed W1. Keep the low-register W1 grid
// separate for them. The routed W2 grid already has room for a full-width shared W1.
// Ten is a real strand bucket. The wide W1 queue still works in
// groups of eight, with an ordered second trip for longer descriptors.
template<int Rows> inline constexpr bool kShareUpdate=Rows<=8 || (wave9::ten && Rows==10);
template<int R> inline constexpr bool kWideUpdate=wave7::dispatch && R>4 && kShareUpdate<R>;
template<int R> __host__ __device__ constexpr int WideGroups(int rows) {
  return kWideUpdate<R> ? (rows*kTop+31)/32 : 0;
}

template<int Rows>
__device__ __forceinline__ void NativeW1Block(ExpertGrid e,int rows,int groups) {
  if (blockIdx.y<unsigned(groups)) return ExpertBlock<Rows>(e,rows,groups);
  if constexpr (kWideUpdate<Rows>)
    k::linear::DecodeQueue<kLatent,kInner,false,8,2,true>(e.table,e.scratch->tiles,e.scratch->perm,
        e.x,e.y,true,rows*kTop,blockIdx.y-groups,WideGroups<Rows>(rows));
}

// Keep the strand projection's registers and LDS out of the side grid.
template<int Rows>
__global__ void __launch_bounds__(k::linear::kNemoThreads) QueuedW1(ExpertGrid e,int rows,int groups) {
  NativeW1Block<Rows>(e,rows,groups);
}

inline void ProjectNativeW1(ExpertGrid e,int rows,hipStream_t stream) {
  if (rows>1) HIP_OK(k::GroupRoutes<true>(e.ids,rows*kTop,e.scratch->tiles,e.scratch->perm,e.scratch->ordinal,stream));
  HIP_OK(nd::DecodeWidth(rows,[&]<int R>() {
    const int groups=ExpertRows<R>(rows);
    const dim3 grid(kInner/(k::linear::kWaves*2),groups+WideGroups<R>(rows));
    QueuedW1<R><<<grid,k::linear::kNemoThreads,0,stream>>>(e,rows,groups);
    HIP_OK(hipGetLastError());
    if constexpr (!kWideUpdate<R>) WideExperts<R>(e,rows,stream);
  }));
}

// Routed W1 beside the output projection of the GDP layer (K=1536) or DSA layer (K=4096) in front of the experts.
template<int Rows,int K>
__global__ void __launch_bounds__(k::linear::kNemoThreads) NativeUpdate(ExpertGrid e,nd::Strands p,int rows,int groups) {
  const int first=groups+WideGroups<Rows>(rows);
  if (blockIdx.y<unsigned(first)) return NativeW1Block<Rows>(e,rows,groups);
  if constexpr (kShareUpdate<Rows>)
    nd::ProjectBlock<K,Rows,false,K==4096,k::linear::kWaves>(p,(blockIdx.y-first)*gridDim.x+blockIdx.x,rows);
}

// A layer without experts, or with their routes in another grid, has a null ExpertGrid.
template<int K>
inline void ProjectNativeUpdate(const ExpertGrid* e,nd::Strands p,int rows,bool grouped=false) {
  Require(p.w.k==K && p.w.mx==(K==4096),"unexpected update projection");
  HIP_OK(nd::DecodeWidth(rows,[&]<int R>() {
    constexpr int threads=k::linear::kNemoThreads, columns=kInner/(k::linear::kWaves*2);
    if (e) {
      if (R>1 && !grouped)
        HIP_OK(k::GroupRoutes<true>(e->ids,rows*kTop,e->scratch->tiles,e->scratch->perm,e->scratch->ordinal,nullptr));
      const int groups=ExpertRows<R>(rows), blocks=kShareUpdate<R> ? nd::Blocks<K,k::linear::kWaves>(p.w) : 0;
      NativeUpdate<R,K><<<dim3(columns,groups+WideGroups<R>(rows)+(blocks+columns-1)/columns),threads>>>(*e,p,rows,groups);
      HIP_OK(hipGetLastError());
      if constexpr (!kWideUpdate<R>) WideExperts<R>(*e,rows);
      if (blocks) return;
    }
    nd::Alone<K,R,false,K==4096><<<nd::Blocks<K,nd::kWaves>(p.w),nd::kStrandThreads>>>(p,rows);
  }));
}

// Routed W2 beside the shared W1. The routes need all the LDS of a block, so the strands reuse it.
template<int Rows>
__global__ void __launch_bounds__(k::sparse::kSparseThreads) NativeShared(ExpertGrid e,nd::Strands p,int rows,int groups) {
  using namespace k::sparse;
  auto& folds=SparseFolds<Rows>();
  if (blockIdx.y<unsigned(groups)) {
    if constexpr (kWideUpdate<Rows>)
      return Direct(e.table,e.scratch->tiles,e.scratch->perm,groups,e.x,e.y,folds);
    else return SparseBlock<Rows>(e,rows,groups,folds);
  }
  {
    using Local=nd::BlockLocal<Rows,kSparseWaves>;
    static_assert(sizeof(Local)<=sizeof(folds) && alignof(Local)<=16);
    nd::ProjectBlock<3072,Rows,true,true,kSparseWaves>(p,(blockIdx.y-groups)*gridDim.x+blockIdx.x,rows,
                                                       reinterpret_cast<Local&>(folds));
  }
}
inline void ProjectNativeShared(ExpertGrid e,nd::Strands p,int rows) {
  Require(p.w.k==3072 && p.w.mx,"unexpected shared projection");
  HIP_OK(nd::DecodeWidth(rows,[&]<int R>() {
    constexpr int threads=k::sparse::kSparseThreads, columns=k::w2::kLines;
    const int groups=kWideUpdate<R> ? rows*kTop : ExpertRows<R>(rows);
    const int blocks=nd::Blocks<3072,k::sparse::kSparseWaves>(p.w);
    NativeShared<R><<<dim3(columns,groups+(blocks+columns-1)/columns),threads>>>(e,p,rows,groups);
    HIP_OK(hipGetLastError());
  }));
}

// Long-context indexer. Keep the two 256-thread reductions and their
// original rounding points. Each query wave owns whole 32-element MX groups.
__global__ void IndexNormPack(vector_ops::Normalize key,vector_ops::Normalize query,uint16_t* mx,int rows) {
  if (blockIdx.x<unsigned(rows)) {
    vector_ops::NormRow(key,blockIdx.x,[=](int i,float v) { key.y[i]=v; });
  } else {
    vector_ops::NormRow(query,blockIdx.x-rows,[=](int i,float v) {
      k::g64::StoreDecodeBits(mx,i,k::linear::InputBits<false>(k::format::Bfloat(v),true));
    });
  }
}

// WideMx with packed BF16 rows for the native grids. MXFP8 projections take MX groups. The DSA indexer takes the rows
// as read: raw is not null there, and the FP32 rows stay for the normalization of long contexts.
template<bool Two,bool Extra,bool Ablate=false>
__global__ void __launch_bounds__(256) NativeWideMx(float* streams,k::WideRead a,k::WideRead b,k::WideWrite w,
                                                    k::WideFactors factors,uint16_t* mx,uint16_t* raw,float* mid,int rows) {
  if (blockIdx.x>=unsigned(rows)) {
    const int i=(blockIdx.x-rows)*256+threadIdx.x;
    mid[i]=k::format::Expand(k::linear::InputValue<false>(mid,i,true));
    return;
  }
  k::gdp_detail::WideBody<Two,Extra,false,0,Ablate>(streams,a,b,w,factors,[=](int r,float* y,size_t i,float value) {
    const auto bits=k::format::Bfloat(value);
    if (r) return k::g64::StoreDecodeBits(reinterpret_cast<uint16_t*>(y),i,bits);
    if (raw) {
      y[i]=value;
      k::g64::StoreDecodeBits(raw,i,bits);
    }
    k::g64::StoreDecodeBits(mx,i,k::linear::InputBits<false>(bits,true));
  });
}

inline void NativeWideDecode(float* streams,k::WideRead a,k::WideRead b,k::WideWrite w,k::WideFactors factors,
                             uint16_t* mx,uint16_t* raw,float* mid,int rows,int mid_slots=0) {
  const int slots=mid_slots>0 ? mid_slots : rows*kTop;
  const int blocks=rows+(mid ? slots*kInner/256 : 0);
  auto launch=[&]<bool Two,bool Extra>() {
    if (w.ablate.rank>0) NativeWideMx<Two,Extra,true><<<blocks,256>>>(streams,a,b,w,factors,mx,raw,mid,rows);
    else NativeWideMx<Two,Extra><<<blocks,256>>>(streams,a,b,w,factors,mx,raw,mid,rows);
  };
  if (b.output) {
    if (w.extra) launch.template operator()<true,true>();
    else launch.template operator()<true,false>();
  } else if (w.extra) launch.template operator()<false,true>();
  else launch.template operator()<false,false>();
  HIP_OK(hipGetLastError());
}
}  // namespace crucible::nemochonk::gpu
