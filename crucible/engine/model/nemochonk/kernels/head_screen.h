// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "g64.h"
#include "native_decode.h"
#include "rabitq_screen.h"

#ifndef NEMOCHONK_SCREEN_VOCAB  // Only a kernel test sets a shorter vocabulary.
#define NEMOCHONK_SCREEN_VOCAB 262144
#endif

namespace crucible::nemochonk::kernels::screen {
constexpr int vocab=NEMOCHONK_SCREEN_VOCAB, seeds=256;

// This table never replaces the target. It bounds the score of each
// vocabulary row in the checkpoint's BF16 head, or in the Q8_G64 and
// Q6_G32 matrices of the optional packed head.
struct Table {
  uint8_t codes[vocab*kScreenWidth/2];
  uint16_t scales[vocab*kScreenWidth/64];
  uint32_t packed[max_rows*kScreenWidth/2];
  float hidden[max_rows*kScreenWidth];  // Unmodified input for a later full-logit request.
  float radius[vocab];
  float peaks[max_rows][seeds];
  float2 cutoff[max_rows];
  rabitq::Index<vocab> rabitq;  // Of the checkpoint head only.
};
constexpr size_t kBytes=sizeof(Table);
// The original reservation charges a BF16 head. Both target matrices,
// the draft prefix and this table with its RaBitQ index together still fit in that allocation.
static_assert(vocab!=262144 ||
              kBytes+65536ULL*kScreenWidth*33/32+196608ULL*kScreenWidth*13/16+16384ULL*kScreenWidth*17/32<=2ULL*vocab*kScreenWidth);

// Inputs and scales must already be BF16. With magnitudes in [2^-30,
// 2^30] or zero, products, squared errors, reductions and unscaled FMAs
// stay in normal FP32 range or equal zero. Rescore other values.
__device__ __forceinline__ bool Safe(float v) {
  const unsigned bits=__float_as_uint(v)&0x7fffffff;
  return !bits || (!(bits&0xffff) && bits>=0x30800000 && bits<=0x4e800000);
}

// Bits=16 takes row-major BF16 values.
template<int Bits>
__global__ void Pack(g64::Matrix src,Table* dst,int first) {
  __shared__ float2 partial[4];
  const int t=threadIdx.x, lane=t%32, row=blockIdx.x, id=row+first;
  float ww=0,ee=0;
  for (int j=2*t;j<kScreenWidth;j+=256) {
    float scale,u,v;
    if constexpr (Bits==16) {
      const auto* w=reinterpret_cast<const uint16_t*>(src.values)+size_t(row)*kScreenWidth+j;
      float pair[2]={format::Expand(w[0]),format::Expand(w[1])};
#pragma unroll
      for (float& value:pair) {
        // A weight below the safe range counts as an error of 2^-30. It is always larger than the weight.
        if (value && fabsf(value)<0x1p-30f) { ee+=0x1p-60f; value=0; }
      }
      u=pair[0], v=pair[1];
      scale=Safe(u) && Safe(v) ? 1.f : INFINITY;
    } else if constexpr (Bits==8) {
      scale=format::Expand(src.scales[(row*kScreenWidth+j)/64]);
      u=int8_t(src.values[row*kScreenWidth+j])*scale;
      v=int8_t(src.values[row*kScreenWidth+j+1])*scale;
    } else {
      const g64::Block<6> b(src,row,j&~15);
      scale=b.scale;
      u=b.Value(j%16)*scale;
      v=b.Value(j%16+1)*scale;
    }
    if (!Safe(scale)) { ee=INFINITY; u=v=0; }
    float peak=fabsf(u)>fabsf(v) ? u : v;
#pragma unroll
    for (int d=16;d;d/=2) {
      const float z=__shfl_xor(peak,d,32);
      if (fabsf(z)>fabsf(peak) || (fabsf(z)==fabsf(peak) && z<peak)) peak=z;
    }
    auto code=[](float x,float s) {
      return s ? int(fminf(7.f,fmaxf(-8.f,rintf(x/s)))) : 0;
    };
    float s=-peak/7.5f;
    for (int iter=0;iter<3;++iter) {
      const int a=code(u,s),b=code(v,s);
      float xy=a*u+b*v, xx=a*a+b*b;
#pragma unroll
      for (int d=16;d;d/=2) {
        xy+=__shfl_xor(xy,d,32);
        xx+=__shfl_xor(xx,d,32);
      }
      s=xx ? xy/xx : 0;
    }
    s=format::Expand(format::Bfloat(s));
    if (!Safe(s)) { ee=INFINITY; s=0; }
    const int a=code(u,s), b=code(v,s);
    if (!lane) dst->scales[(id*kScreenWidth+j)/64]=format::Bfloat(s);
    dst->codes[(id*kScreenWidth+j)/2]=(a&15)|((b&15)<<4);
    const float x=u-a*s,y=v-b*s;
    ee+=x*x+y*y;
    ww+=u*u+v*v;
  }
  const float2 sum{linear::Sum(ee),linear::Sum(ww)};
  if (!lane) partial[t/32]=sum;
  __syncthreads();
  if (t) return;
  ee=ww=0;
  for (auto p:partial) { ee+=p.x; ww+=p.y; }
  // Let E=W-Q. Each decoded integer times a BF16 scale is exact in
  // FP32. Both score trees have fewer than 32 roundings per leaf. The
  // error of each dot is bounded by gamma(32)*||x||*||W|| (or ||Q||).
  // Norm reductions have fewer than 128 roundings per leaf. gamma(128)
  // is below 8e-6. Inflate both factors and use ||Q|| <= ||W||+||E||.
  dst->radius[id]=1.0005f*sqrtf(ee)+0.0005f*sqrtf(ww);
}
inline hipError_t Build(g64::Matrix hi,g64::Matrix lo,Table* table) {
  if (!table || !g64::HeadShape(hi,lo) || hi.n+lo.n!=vocab) return hipErrorInvalidValue;
  Pack<8><<<hi.n,128>>>(hi,table,0);
  auto status=hipGetLastError();
  if (status!=hipSuccess) return status;
  Pack<6><<<lo.n,128>>>(lo,table,hi.n);
  return hipGetLastError();
}

// The build for the checkpoint head. It expands as many rows at a time as fit in scratch. The RaBitQ codes need the
// statistics of all rows, so they take a second pass. norm: the BF16 output norm, or null. It only tightens the bounds.
inline hipError_t Build(huffman::View head,Table* table,uint16_t* scratch,size_t capacity,const uint16_t* norm=nullptr) {
  const int part=int(std::min<size_t>(capacity/kScreenWidth,vocab));
  if (!table || !scratch || head.rows!=unsigned(vocab) || !part) return hipErrorInvalidValue;
  auto* index=&table->rabitq;
  auto status=wave17::rabitq_head ? rabitq::Begin(index) : hipSuccess;
  for (int first=0;first<vocab && status==hipSuccess;first+=part) {
    const int n=std::min(part,vocab-first);
    status=huffman::ExpandRows(head,first,n,scratch,nullptr);
    if (status!=hipSuccess) return status;
    Pack<16><<<n,128>>>({reinterpret_cast<uint8_t*>(scratch),nullptr,n,kScreenWidth},table,first);
    status=hipGetLastError();
    if (status==hipSuccess && wave17::rabitq_head) status=rabitq::AddStats(scratch,index,n);
  }
  if (status!=hipSuccess || !wave17::rabitq_head) return status;
  status=rabitq::FitStats(index,norm);
  for (int first=0;first<vocab && status==hipSuccess;first+=part) {
    const int n=std::min(part,vocab-first);
    status=huffman::ExpandRows(head,first,n,scratch,nullptr);
    if (status==hipSuccess) status=rabitq::AddCodes(scratch,index,first,n);
  }
  return status;
}

// All scores, for a request that needs more than the likely winners. work holds 16 packed rows.
inline hipError_t Readout(huffman::View head,const float* x,float* y,int rows,uint32_t* work) {
  if (head.rows!=unsigned(vocab) || rows<1 || !work) return hipErrorInvalidValue;
  for (int first=0;first<rows;first+=native_decode::kMaxRows) {
    const int n=std::min(native_decode::kMaxRows,rows-first);
    g64::PackDecode<<<(n*kScreenWidth+2047)/2048,256>>>(x+size_t(first)*kScreenWidth,work,n*kScreenWidth);
    const native_decode::Huffman job{head,work,y+size_t(first)*vocab,vocab,false};
    const auto status=native_decode::ProjectHead(job,n);
    if (status!=hipSuccess) return status;
  }
  return hipSuccess;
}

// A head gives the exact score of one vocabulary row to lane zero of a wave. The score has the bits of the full readout.
struct NativeHead {
  huffman::View w;
  const uint32_t* lut=nullptr;
  template<int Threads=128> __device__ __forceinline__ void Open() {
    __shared__ uint32_t table[huffman::kTableSize];
    native_decode::StageTable<Threads>(w.table,table);
    lut=table;
  }
  __device__ __forceinline__ float Score(const float* x,int id) const {
    float y=0;
    native_decode::HuffmanRow<kScreenWidth,1,false>({w,x,&y,0,false},lut,id,0,threadIdx.x%32,1);
    return y;
  }
};
struct PackedHead {
  g64::Matrix hi,lo;
  __device__ __forceinline__ void Open() {}
  // Replay precisely the four FMA chains, group scale and reduction of
  // Dot and LowDot. Only lane zero has the target score.
  __device__ __forceinline__ float Score(const float* x,int id) const {
    const int lane=threadIdx.x%32;
    float sum=0;
#pragma unroll 2
    for (int j=lane*16;j<kScreenWidth;j+=512) {
      float p[4]={},scale;
      if (id<hi.n) {
        const int off=id*kScreenWidth+j;
        const auto w=*reinterpret_cast<const U32x4*>(hi.values+off);
        scale=format::Expand(hi.scales[off/64]);
#pragma unroll
        for (int i=0;i<16;++i) p[i%4]=fmaf(g64::Signed<false>(w[i/4],i%4),x[j+i],p[i%4]);
      } else {
        const g64::Block<6,true> b(lo,id-hi.n,j);
        scale=b.scale;
#pragma unroll
        for (int i=0;i<16;++i) p[i%4]=fmaf(b.Value(i),x[j+i],p[i%4]);
      }
      sum=fmaf((p[0]+p[1])+(p[2]+p[3]),scale,sum);
    }
    return linear::Sum(sum);
  }
};

// Any exact score lower-bounds the maximum. Use one candidate from
// each shard so the lower bound stays tight even with a close race.
template<class Head> __global__ void Seed(Head head,const float* x,const float* rough,Table* table) {
  const int r=blockIdx.y, shard=blockIdx.x*4+threadIdx.x/32;
  const int first=shard*(vocab/seeds), lane=threadIdx.x%32;
  // Preserve the input for lazy full readout before teacher forcing
  // reuses the workspace. Each lane copies at most one element.
  static_assert(seeds*32>=kScreenWidth);
  const int col=shard*32+lane;
  if (col<kScreenWidth) table->hidden[r*kScreenWidth+col]=x[r*kScreenWidth+col];
  int id=first+lane;
  float best=-INFINITY;
#pragma unroll
  for (int i=first+lane;i<first+vocab/seeds;i+=32) {
    float v=rough[r*vocab+i];
    if (v>best) { best=v; id=i; }
  }
#pragma unroll
  for (int d=16;d;d/=2) {
    float v=__shfl_down(best,d,32);
    int i=__shfl_down(id,d,32);
    if (v>best) { best=v; id=i; }
  }
  head.Open();
  const float score=head.Score(x+r*kScreenWidth,__shfl(id,0,32));
  if (!lane) table->peaks[r][shard]=score;
}

static __global__ void Prepare(const float* x,Table* table) {
  const int r=blockIdx.x,t=threadIdx.x;
  float xx=0,peak=-INFINITY;
  for (int j=t;j<kScreenWidth;j+=32) {
    const float v=x[r*kScreenWidth+j];
    xx=Safe(v) ? fmaf(v,v,xx) : INFINITY;
  }
  for (int i=t;i<seeds;i+=32) peak=fmaxf(peak,table->peaks[r][i]);
  xx=linear::Sum(xx);
#pragma unroll
  for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_down(peak,d,32));
  if (!t) table->cutoff[r]={peak,1.0005f*sqrtf(xx)};
}

// Form the upper score first. Rounding cannot move it below an exact
// FP32 target. Then subtract the seed as in Gather. Subtracting the
// seed first can lose the allowance for a very small target score.
__host__ __device__ inline bool MayWin(float coarse,float peak,float norm,float radius,double margin) {
  const double upper=double(coarse)+double(norm)*radius;
  const double delta=upper-peak;
  return !(delta<margin && delta>-INFINITY);
}

template<class Head>
__global__ void Rescore(Head head,const float* x,const float* rough,float* y,const Table* table,double margin) {
  const int r=blockIdx.y,i=blockIdx.x*128+threadIdx.x,lane=i%32;
  const auto bound=table->cutoff[r];
  // Keep ties and invalid candidates. The ordinary sampler handles them.
  unsigned mask=__ballot(MayWin(rough[r*vocab+i],bound.x,bound.y,table->radius[i],margin));
  float v=-INFINITY;
  if constexpr (wave14::sparse_rescore && std::is_same_v<Head,NativeHead>) {
    // All four waves must agree before bypassing StageTable's barrier.
    __shared__ unsigned hits[4];
    if (!lane) hits[threadIdx.x/32]=mask;
    __syncthreads();
    if (!(hits[0] | hits[1] | hits[2] | hits[3])) {
      y[r*vocab+i]=v;
      return;
    }
  }
  head.Open();
  while (mask) {
    const int j=__ffs(mask)-1;
    const float total=head.Score(x+r*kScreenWidth,(i&~31)+j);
    const float score=__shfl(total,0,32);
    if (lane==j) v=score;
    mask&=mask-1;
  }
  y[r*vocab+i]=v;
}

// Reuse activation loads across several vocabulary rows and let each
// batch row use the same 16-value FMA chains as the full low-bit path.
template<int Rows>
__global__ void Coarse(g64::Matrix a,const float* x,float* y,int rows) {
  constexpr bool packed=Rows>4;
  const unsigned row=(blockIdx.x*4+threadIdx.x/32)*g64::kLowCols<4,Rows,packed>;
  g64::LowDot<4,Rows,packed,false,true>(a,x,y,row,rows,vocab,false);
}
template<class Head>
inline hipError_t ProjectHead(Head head,Table* table,const float* x,float* rough,float* sparse,int rows,double margin) {
  if (!table || rows<1 || rows>max_rows) return hipErrorInvalidValue;
  g64::Matrix a{table->codes,table->scales,vocab,kScreenWidth,false,4};
  auto launch=[&]<int R>() {
    constexpr int blocks=vocab/(4*g64::kLowCols<4,R,(R>4)>);
    if constexpr (R>4) {
      g64::PackDecode<<<(rows*kScreenWidth+2047)/2048,256>>>(x,table->packed,rows*kScreenWidth);
      Coarse<R><<<blocks,128>>>(a,reinterpret_cast<float*>(table->packed),rough,rows);
    } else Coarse<R><<<blocks,128>>>(a,x,rough,rows);
    return hipGetLastError();
  };
  hipError_t status;
  switch (rows) {
    case 1: status=g64::Draft(a,x,rough); break;
    case 2: status=launch.template operator()<2>(); break;
    case 3: status=launch.template operator()<3>(); break;
    case 4: status=launch.template operator()<4>(); break;
    case 5: status=launch.template operator()<5>(); break;
    case 6: status=launch.template operator()<6>(); break;
    default:
      if (rows<=8) status=launch.template operator()<8>();
      else if (wave9::ten && rows<=10) status=launch.template operator()<10>();
      else status=launch.template operator()<16>();
      break;
  }
  if (status!=hipSuccess) return status;
  Seed<<<dim3(seeds/4,rows),128>>>(head,x,rough,table);
  Prepare<<<rows,32>>>(x,table);
  Rescore<<<dim3(vocab/128,rows),128>>>(head,x,rough,sparse,table,margin);
  return hipGetLastError();
}
inline hipError_t Project(g64::Matrix hi,g64::Matrix lo,Table* table,const float* x,float* rough,
                          float* sparse,int rows,double margin) {
  if (!g64::HeadShape(hi,lo) || hi.n+lo.n!=vocab) return hipErrorInvalidValue;
  return ProjectHead(PackedHead{hi,lo},table,x,rough,sparse,rows,margin);
}
inline hipError_t Project(huffman::View head,Table* table,const float* x,float* rough,float* sparse,int rows,double margin) {
  if (head.rows!=unsigned(vocab) || !table) return hipErrorInvalidValue;
  if constexpr (wave17::rabitq_head)
    return rabitq::Project(NativeHead{head},&table->rabitq,table->hidden,x,rough,sparse,rows,margin);
  return ProjectHead(NativeHead{head},table,x,rough,sparse,rows,margin);
}
// Project with a margin for each row that can be wider, and the mass of the rows outside it: see rabitq::ProjectBounded.
inline hipError_t ProjectBounded(huffman::View head,Table* table,const float* x,float* rough,float* sparse,int rows,
                                 const rabitq::BoundRule* rules,unsigned long long* tail,int stride) {
  if (head.rows!=unsigned(vocab) || !table) return hipErrorInvalidValue;
  return rabitq::ProjectBounded(NativeHead{head},&table->rabitq,table->hidden,x,rough,sparse,rows,rules,tail,stride);
}
}  // namespace crucible::nemochonk::kernels::screen
