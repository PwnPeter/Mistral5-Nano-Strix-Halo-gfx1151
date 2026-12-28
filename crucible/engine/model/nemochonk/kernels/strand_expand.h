// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "native_decode.h"

namespace crucible::nemochonk::kernels::native_decode {
struct GdpStack { strand::View q, k, v, gate; };

// Native GDP input projections keep one lossless image. The eight waves
// restore 32 output channels at a time, in either of the two consumer layouts.
// The row-major fallback feeds the original four-chain FP32 HeadKernel.
template<bool Panel>
static __global__ void __launch_bounds__(256) ExpandGdp(GdpStack src,U32x4* __restrict__ out) {
  constexpr unsigned k=3072, cols=strand::Outputs(k), steps=k/kBlock;
  static_assert(cols==4 && kWaves==8);
  // Output panels follow the global block number. Input starts and the
  // Huffman table are relative to the selected matrix, uniformly per block.
  unsigned block=blockIdx.x;
  auto w=src.q;
  if constexpr (Panel) {
    if (block>=w.n/32) { block-=w.n/32; w=src.k; }
    if (block>=w.n/32) { block-=w.n/32; w=src.v; }
    if (block>=w.n/32) { block-=w.n/32; w=src.gate; }
  }
  const unsigned lane=threadIdx.x%32, wave=threadIdx.x/32, id=block*kWaves+wave;
  const unsigned begin=w.starts[id], end=w.starts[id+1];
  const auto data=StreamRsrc(w.words+size_t(begin)*strand::kLine,(end-begin)*strand::kLine*4);
  auto& local=Local<1,kWaves>();
  CodeStream codes{data,local.table,local.ring[wave],lane,steps*cols*256};
  codes.Load();
  StageTable<256>(w.table,local.table);
  Raw<false> raw[cols];
  ReadStrip<false,cols>(data,0,lane,raw);
#pragma unroll 1
  for (unsigned t=0;t<steps;++t) {
    U32x4 values[cols];
    // Hide the next two literal loads behind the independent prefix
    // decode. Only the tiled consumer has a long enough steady state.
    constexpr bool early=Panel && wave8::gdp && wave10::restore;
    Raw<false> current[cols];
    __builtin_memcpy(current,raw,sizeof(raw));
    if constexpr (early) if (t+1<steps) ReadStrip<false,cols>(data,t+1,lane,raw);
    DecodeStrip<false,cols>(codes,current,[&](unsigned c,unsigned i,uint32_t v) { values[c][i]=v; });
    if constexpr (!early) if (t+1<steps) ReadStrip<false,cols>(data,t+1,lane,raw);
    if constexpr (Panel) {
      if constexpr (wave8::gdp) {
        // A wave owns four adjacent channels. Exchange only within it:
        // eight groups of four lanes each write one aligned 64-byte run.
        // Fold the channel into bits 1..2 to spread eight b128 readers.
        __shared__ U32x4 planes[kWaves][4][32];
        if (t) linear::WaveSync();
#pragma unroll
        for (unsigned c=0;c<cols;++c) planes[wave][c][lane^(2*c)]=values[c];
        linear::WaveSync();
#pragma unroll
        for (unsigned j=0;j<4;++j) {
          const unsigned p=lane/4+j*8, c=lane%4;
          out[((blockIdx.x/4)*(k/8)+t*32+p)*128+(blockIdx.x%4)*32+wave*4+c]=planes[wave][c][p^(2*c)];
        }
      } else {
        // Transpose 32 planes by 32 rows. XOR spreads both directions over
        // the eight 128-bit LDS bank groups. The final store spans 32 rows.
        __shared__ U32x4 exchange[32][32];
        if (t) linear::PanelSync();
#pragma unroll
        for (unsigned c=0;c<cols;++c) exchange[lane][lane^(wave*cols+c)]=values[c];
        linear::PanelSync();
#pragma unroll
        for (unsigned c=0;c<cols;++c) {
          const unsigned p=wave*cols+c;
          out[((blockIdx.x/4)*(k/8)+t*32+p)*128+(blockIdx.x%4)*32+lane]=exchange[p][lane^p];
        }
      }
    } else {
#pragma unroll
      for (unsigned c=0;c<cols;++c) out[(id*cols+c)*(k/8)+t*32+lane]=values[c];
    }
  }
}

inline bool GdpSource(strand::View w) {
  return w.words && w.starts && w.table && !w.mx && w.k==3072 && w.n && w.n%128==0;
}
inline hipError_t RestoreGdpRow(strand::View w,uint16_t* dst,hipStream_t stream=nullptr) {
  if (!GdpSource(w) || !dst) return hipErrorInvalidValue;
  const GdpStack src{w,{},{},{}};
  ExpandGdp<false><<<w.n/32,256,0,stream>>>(src,reinterpret_cast<U32x4*>(dst));
  return hipGetLastError();
}
inline hipError_t RestoreGdpPanels(GdpStack src,uint16_t* dst,hipStream_t stream=nullptr) {
  if (!dst || !GdpSource(src.q) || !GdpSource(src.k) || !GdpSource(src.v) || !GdpSource(src.gate))
    return hipErrorInvalidValue;
  const unsigned rows=src.q.n+src.k.n+src.v.n+src.gate.n;
  ExpandGdp<true><<<rows/32,256,0,stream>>>(src,reinterpret_cast<U32x4*>(dst));
  return hipGetLastError();
}
}  // namespace crucible::nemochonk::kernels::native_decode
