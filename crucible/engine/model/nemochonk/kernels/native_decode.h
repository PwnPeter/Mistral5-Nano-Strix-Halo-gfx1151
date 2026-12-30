// SPDX-License-Identifier: Apache-2.0
// Decode projections that read the checkpoint weights without loss, as strands. The head keeps the Huffman format, which
// can start at any row.
//
// Each wave computes four or eight outputs for up to sixteen inputs. All K columns of each dot stay in the
// same wave, so every pass width preserves the same FP32 order with no K synchronization.
#pragma once
#include "g64.h"
#include "huffman_device.h"
#include "strand.h"

#include <span>

namespace crucible::nemochonk::kernels::native_decode {
constexpr int kMaxRows=16, kCold=6, kBlock=256;  // kBlock: the columns that one step of a wave covers.

// y[r,i] = w[i] . x[r]. Each input is a BF16 value: an FP32 row, or a row that StoreDecodeBits packed.
template<class Matrix> struct Job {
  Matrix w;
  const void* x;
  float* y;
  int stride;  // Of y.
  bool round;  // Round y to BF16.
};
using Huffman=Job<huffman::View>;
using Strands=Job<strand::View>;
using Words2=unsigned __attribute__((ext_vector_type(2)));

// The weight rows that share the input loads of a wave. The inputs of a wide pass exceed the L0 cache.
template<int Rows> inline constexpr int kHuffmanCols=Rows<=4 ? 1 : Rows<=8 ? 2 : 4;

using BfPair=__bf16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float Dot(uint32_t x,uint32_t w,float sum) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(BfPair,x),__builtin_bit_cast(BfPair,w),sum,false);
}
__device__ __forceinline__ uint32_t HighHalves(uint32_t lo,uint32_t hi) {
  return __builtin_amdgcn_perm(hi,lo,0x07060302u);
}

// The eight inputs of a lane in one block of columns.
template<int K,bool Packed>
__device__ __forceinline__ U32x4 Input8(__amdgpu_buffer_rsrc_t x,unsigned lane,unsigned block,unsigned row) {
  // Put the row in the bounds-checked vector offset. The uniform offset names a strip within a row.
  static_assert(!Packed || K%512==0);
  const unsigned base=row*K*(Packed ? 2 : 4);
  // StoreDecodeBits keeps them side by side, in one half of a 512-column strip.
  if constexpr (Packed) return LoadB128<0>(x,base+lane%2*512+lane/2*16,block/2*1024+block%2*256);
  const auto a=LoadB128<0>(x,base+lane*32,block*1024), b=LoadB128<0>(x,base+lane*32+16,block*1024);
  return {HighHalves(a[0],a[1]),HighHalves(a[2],a[3]),HighHalves(b[0],b[1]),HighHalves(b[2],b[3])};
}
template<bool Packed>
__device__ __forceinline__ __amdgpu_buffer_rsrc_t InputRsrc(const void* x,int rows,int k) {
  // The descriptor masks the rows that a pass does not have.
  return StreamRsrc(static_cast<const uint32_t*>(x),unsigned(rows)*k*(Packed ? 2 : 4));
}

// Add one block of columns to the sums of all rows. Four inputs at a time bound the live registers.
template<int K,bool Packed,int Cols,int Rows>
__device__ __forceinline__ void Accumulate(float (&sum)[Cols][Rows],const U32x4 (&w)[Cols],__amdgpu_buffer_rsrc_t x,
                                           unsigned lane,unsigned block,int rows) {
  constexpr int slice=Rows<4 ? Rows : 4;
#pragma unroll
  for (int first=0;first<Rows;first+=slice) {
    if (first>=rows) continue;
    U32x4 in[slice];
#pragma unroll
    for (int r=0;r<slice;++r)
      if (first+r<Rows) in[r]=Input8<K,Packed>(x,lane,block,first+r);
#pragma unroll
    for (int r=0;r<slice;++r)
#pragma unroll
      for (int c=0;c<Cols;++c)
#pragma unroll
        for (int i=0;i<4;++i)
          if (first+r<Rows) sum[c][first+r]=Dot(in[r][i],w[c][i],sum[c][first+r]);
  }
}

// K=768. DecodeStrip may cross the half boundary mid-codeword group.
// Consume each four-column half in place without restarting the decoder.
// The six-row case issues one input row at a time, wider variants issue two.
template<int K,bool Packed,int Cols,int Rows>
__device__ __forceinline__ void AccumulateHalf(float (&sum)[Cols][Rows],int col_base,const U32x4 (&w)[4],
                                               __amdgpu_buffer_rsrc_t x,unsigned lane,unsigned block,int rows) {
  constexpr int slice=(Rows<=6 ? 1 : 2);
#pragma unroll
  for (int first=0;first<Rows;first+=slice) {
    if (first>=rows) continue;
    U32x4 in[slice];
#pragma unroll
    for (int r=0;r<slice;++r)
      if (first+r<Rows) in[r]=Input8<K,Packed>(x,lane,block,first+r);
#pragma unroll
    for (int r=0;r<slice;++r)
#pragma unroll
      for (int c=0;c<4;++c)
#pragma unroll
        for (int i=0;i<4;++i)
          if (first+r<Rows) sum[col_base+c][first+r]=Dot(in[r][i],w[c][i],sum[col_base+c][first+r]);
  }
}

// One reduction for all widths.
template<int Rows>
__device__ __forceinline__ void Store(float (&sum)[Rows],float* y,int stride,bool round,unsigned lane,int rows,bool live) {
  const float v=linear::ExpertFold<16>(sum);
  const unsigned r=linear::FoldRow(lane);
  if (live && r<unsigned(rows)) y[size_t(r)*stride]=round ? format::Expand(format::Bfloat(v)) : v;
#pragma unroll
  for (int r=0;r<Rows;++r) sum[r]=0;
}

struct Header { U32x4 start; uint32_t lengths; };
__device__ __forceinline__ Header LoadHeader(const huffman::View& w,unsigned row,unsigned lane) {
  const auto index=StreamRsrc(reinterpret_cast<const uint32_t*>(w.index),w.rows*unsigned(sizeof(huffman::Row)));
  const unsigned at=(row<w.rows ? row : 0)*unsigned(sizeof(huffman::Row));
  return {LoadB128<kCold>(index,at,0),__builtin_amdgcn_raw_buffer_load_b32(index,at+16+lane*4,0,kCold)};
}

// Decode Cols index rows of 3072 values each, stream after stream. That is the column order, so K=1536 and K=768
// only end their rows earlier.
template<int K,int Rows,int Cols,bool Packed,bool Raw>
__device__ __forceinline__ void HuffmanRows(const Huffman& p,const Header (&head)[Cols],const uint32_t* lut,
                                            unsigned row,unsigned lane,int rows) {
  constexpr unsigned per=huffman::kCols/K, part=huffman::kCols/huffman::kStreams;
  const auto data=StreamRsrc(p.w.words,p.w.word_count*4);
  const auto x=InputRsrc<Packed>(p.x,rows,K);
  uint32_t even[Cols], odd[Cols];
  if constexpr (!Raw) {
#pragma unroll
    for (int c=0;c<Cols;++c) {
      even[c]=huffman::Exclusive(head[c].lengths&0x00ff00ff,lane);
      odd[c]=huffman::Exclusive((head[c].lengths>>8)&0x00ff00ff,lane);
    }
  }
  // A narrow pass has the registers to load a whole row at once. A wide pass has more rows in flight instead.
  constexpr bool ahead=!Raw && Cols==1;
  huffman::Window stream[Cols][ahead ? huffman::kStreams : 1];
  U32x4 low[ahead ? huffman::kSlices : 1][2];
  const auto open=[&](unsigned g,int c) {
    const unsigned bit=((g%2 ? odd[c] : even[c])>>(g/2*16))&65535;
    auto& s=stream[c][ahead ? g : 0];
    s=__builtin_bit_cast(huffman::Window,LoadB128<kCold>(data,(head[c].start[g]+bit/32)*4,0));
    s.Advance(bit&31);
  };
  // The low bytes come before the streams. Two streams share each 16-byte group.
  if constexpr (ahead) {
#pragma unroll
    for (unsigned j=0;j<2*huffman::kSlices;++j)
      low[j/2][j%2]=LoadB128<kCold>(data,head[0].start[0]*4-huffman::kCols+lane*16,j*512);
#pragma unroll
    for (unsigned g=0;g<huffman::kStreams;++g) open(g,0);
  }
  float sum[Cols][Rows]={};
#pragma unroll
  for (unsigned g=0;g<huffman::kStreams;++g) {
    if constexpr (!Raw && !ahead) {
#pragma unroll
      for (int c=0;c<Cols;++c) open(g,c);
    }
    constexpr int unroll=ahead ? huffman::kSlices : 1;
#pragma clang loop unroll_count(unroll)
    for (unsigned t=0;t<huffman::kSlices;++t) {
      const unsigned block=g*huffman::kSlices+t;
      U32x4 w[Cols];
#pragma unroll
      for (int c=0;c<Cols;++c) {
        const unsigned base=head[c].start[0]*4+lane*16;
        if constexpr (Raw) w[c]=LoadB128<kCold>(data,base,block*512);
        else {
          uint32_t bytes[2];
          if constexpr (ahead) bytes[0]=low[t][g/2][g%2*2], bytes[1]=low[t][g/2][g%2*2+1];
          else {
            const auto pair=__builtin_amdgcn_raw_buffer_load_b64(data,base-huffman::kCols,(2*t+g/2)*512+g%2*8,kCold);
            bytes[0]=pair[0], bytes[1]=pair[1];
          }
#pragma unroll
          for (int i=0;i<4;++i) w[c][i]=stream[c][ahead ? g : 0].Next(lut,p.w.escape_bits,bytes[i/2],i%2);
        }
      }
      Accumulate<K,Packed>(sum,w,x,lane,block%(K/kBlock),rows);
    }
    if ((g+1)*part%K==0) {
#pragma unroll
      for (int c=0;c<Cols;++c)
        Store(sum[c],p.y+(row+c)*per+g*part/K,p.stride,p.round,lane,rows,row+c<p.w.rows);
    }
  }
}

// Copy the code table of a matrix to LDS. Only LDS needs the fence, so earlier header loads stay in flight.
template<int Threads>
__device__ __forceinline__ void StageTable(const uint32_t* table,uint32_t* lut) {
  constexpr unsigned size=huffman::kTableSize/4;
#pragma unroll
  for (unsigned i=0;i<(size+Threads-1)/Threads;++i) {
    const unsigned at=threadIdx.x+i*Threads;
    if (at>=size) break;
    const auto entry=reinterpret_cast<const U32x4*>(table)[at];
#pragma unroll
    for (unsigned j=0;j<4;++j) lut[4*at+j]=entry[j];
  }
  linear::PanelSync();
}

// One index row, compressed or in BF16. out is its place in y.
template<int K,int Rows,bool Packed>
__device__ __forceinline__ void HuffmanRow(const Huffman& p,const uint32_t* lut,unsigned row,unsigned out,unsigned lane,int rows) {
  const Header head[1]={LoadHeader(p.w,row,lane)};
  if (__builtin_amdgcn_readfirstlane(head[0].start[0]==head[0].start[1]))
    HuffmanRows<K,Rows,1,Packed,true>(p,head,lut,out,lane,rows);
  else HuffmanRows<K,Rows,1,Packed,false>(p,head,lut,out,lane,rows);
}

// A block works on one matrix and keeps its code table in LDS.
template<int K,int Rows,bool Packed,int Threads,int Cols=kHuffmanCols<Rows>>
__device__ __forceinline__ void HuffmanBlock(const Huffman& p,unsigned block,int rows) {
  __shared__ uint32_t lut[huffman::kTableSize];
  static_assert(3072%K==0);
  const unsigned t=threadIdx.x, lane=t%32, row=(block*(Threads/32)+t/32)*Cols;
  if (block*(Threads/32)*Cols>=p.w.rows) return;  // A grid row can end in blocks without work.
  Header head[Cols];
#pragma unroll
  for (int c=0;c<Cols;++c) head[c]=LoadHeader(p.w,row+c,lane);
  StageTable<Threads>(p.w.table,lut);
  if (row>=p.w.rows) return;
  unsigned raw=0;
#pragma unroll
  for (int c=0;c<Cols;++c) raw|=__builtin_amdgcn_readfirstlane(head[c].start[0]==head[c].start[1]);
  if (!raw) return HuffmanRows<K,Rows,Cols,Packed,false>(p,head,lut,row,lane,rows);
  // The encoder keeps a row in BF16 when a stream of a lane exceeds its window. That is rare: take the rows one by one.
#pragma unroll 1
  for (unsigned c=0;c<Cols;++c) {
    if (row+c>=p.w.rows) break;
    HuffmanRow<K,Rows,Packed>(p,lut,row+c,row+c,lane,rows);
  }
}

// Two banks per wave. A refill occurs with fewer than 32 words left,
// so appending 64 or 128 consecutive words never overwrites a live word.
// The strand descriptor is rounded to a 128-byte line, including its tail.
template<unsigned Words> struct ExponentStream {
  static_assert(Words==2 || Words==4);
  static constexpr unsigned kBurst=Words*strand::kLanes, kRing=2*kBurst;
  __amdgpu_buffer_rsrc_t data;
  const uint32_t* table;
  uint32_t* ring;
  unsigned lane, next;         // next: the byte offset of the words that have no load yet.
  unsigned taken=0, stored=0;  // Words of the wave.
  unsigned held=0;             // Bits of the lane.
  uint64_t bits=0;
  std::conditional_t<Words==4,U32x4,Words2> ahead{};

  __device__ __forceinline__ void Load() {
    // The descriptor ends with the strand and checks the lane offset, so no load goes past it.
    if constexpr (Words==4) ahead=LoadB128<kCold>(data,next+lane*16,0);
    else ahead=__builtin_amdgcn_raw_buffer_load_b64(data,next+lane*8,0,kCold);
    next+=kBurst*4;
  }
  // The lanes that want a word take the next ones in lane order.
  __device__ __forceinline__ uint32_t Take(bool want) {
    if (stored-taken<strand::kLanes) {
      __builtin_memcpy(ring+stored%kRing+Words*lane,&ahead,sizeof(ahead));
      stored+=kBurst;
      Load();
    }
    const uint32_t lanes=__ballot(want);
    const unsigned at=__builtin_amdgcn_mbcnt_lo(lanes,taken);
    taken+=__popc(lanes);
    return want ? ring[at%kRing] : 0;
  }
  // The exponents of the next pairs, in place. A literal has all bits of its pair.
  __device__ __forceinline__ void Next(uint32_t (&e)[strand::kGroup],unsigned count) {
    const bool low=held<=32;
    bits|=uint64_t(Take(low))<<(held&63);
    // After refill at least 32 bits are valid. A group uses at most 30,
    // so only one wide shift is needed, off the serial LDS lookup chain.
    static_assert(strand::kGroup * strand::kTableBits <= 32);
    uint32_t prefix=uint32_t(bits), sum=0, any=0;
#pragma unroll
    for (unsigned i=0;i<count;++i) {
      const uint32_t entry=table[prefix&(strand::kTableSize-1)];
      prefix>>=entry&strand::kLength;
      sum+=entry;
      any|=entry;
      e[i]=entry&(strand::kExponents|strand::kEscape);
    }
    bits>>=sum&strand::kLength;
    held+=(low ? 32 : 0)-(sum&strand::kLength);
    if (__ballot((any&strand::kEscape)!=0)) {
#pragma unroll
      for (unsigned i=0;i<count;++i) e[i]=(e[i]&strand::kExponents)|Take((e[i]&strand::kEscape)!=0);
    }
  }
};

using CodeStream=ExponentStream<2>;  // GDP expansion and narrow grids.
// The eight-row GDP update shares a kernel with the wide expert queue.
// The larger ring and extra live strip pushed it from 144 to 162 VGPRs.
// Keep the ten-row schedule independent of this occupancy tradeoff.
template<int Rows> inline constexpr bool kLookAhead=
    wave9::ahead && ((Rows==8 && !wave10::compact_eight) || Rows==10);
template<int Rows> using RowCodes=ExponentStream<kLookAhead<Rows> ? 4 : 2>;

// The table is read-only after one cooperative load. Each wave then owns its ring and all K steps of its outputs.
template<int Rows,int Waves> struct BlockLocal {
  uint32_t table[strand::kTableSize], ring[Waves][RowCodes<Rows>::kRing];
};
template<int Rows,int Waves> __device__ __forceinline__ BlockLocal<Rows,Waves>& Local() {
  __shared__ BlockLocal<Rows,Waves> local;
  return local;
}
template<int K,int Waves> __host__ __device__ constexpr unsigned Blocks(const strand::View& w) {
  constexpr unsigned span=Waves*strand::Outputs(K);
  return (w.n+span-1)/span;
}

template<bool Mx> using Raw=std::conditional_t<Mx,uint32_t,Words2>;

template<bool Mx,unsigned Cols>
__device__ __forceinline__ void ReadStrip(__amdgpu_buffer_rsrc_t data,unsigned t,unsigned lane,Raw<Mx> (&raw)[Cols]) {
  constexpr unsigned group=Mx ? 4 : 2;
  static_assert(Cols%group==0);
  if constexpr (wave7::vectors) {
#pragma unroll
    for (unsigned c=0;c<Cols;c+=group) {
      const auto v=LoadB128<kCold>(data,lane*16,(t*Cols+c)*(32*sizeof(Raw<Mx>)));
      __builtin_memcpy(raw+c,&v,16);
    }
  } else {
#pragma unroll
    for (unsigned c=0;c<Cols;++c) {
      if constexpr (Mx) raw[c]=__builtin_amdgcn_raw_buffer_load_b32(data,lane*4,(t*Cols+c)*128,kCold);
      else raw[c]=__builtin_amdgcn_raw_buffer_load_b64(data,lane*8,(t*Cols+c)*256,kCold);
    }
  }
}

template<bool Mx,unsigned Cols,class Stream,class Emit>
__device__ __forceinline__ void DecodeStrip(Stream& codes,const Raw<Mx> (&raw)[Cols],Emit emit) {
  constexpr unsigned pairs=Cols*4;
#pragma unroll
  for (unsigned p=0;p<pairs;p+=strand::kGroup) {
    uint32_t e[strand::kGroup];
    const unsigned count=min(pairs-p,strand::kGroup);
    codes.Next(e,count);
#pragma unroll
    for (unsigned j=p;j<p+count;++j) {
      const unsigned c=j/4;
      uint32_t pair;
      if constexpr (Mx) {
        pair=(__builtin_amdgcn_alignbit(raw[c],raw[c],j%4*4)&strand::kMxBits)|e[j-p];
      } else {
        const uint32_t bytes=raw[c][j%4/2];
        pair=(__builtin_amdgcn_perm(bytes,bytes,j%2 ? 0x03030202u : 0x01010000u)&~strand::kExponents)|
             (e[j-p]&strand::kExponents);
      }
      emit(c,j%4,pair);
    }
  }
}

// Traverse K once, across complete 256-column strips. Independent accumulator chains reuse the same
// input vector. Each chain keeps the ascending-K dot order, including for dense W2 and a 16-row verification.
// There is no cross-wave exchange of weights or partial sums. The last, short strand has one store mask.
template<int K,int Rows,bool Packed,bool Mx,int Waves,class Emit>
__device__ __forceinline__ void StrandBlock(const strand::View& w,const void* x,unsigned block,int rows,
                                            BlockLocal<Rows,Waves>& local,Emit emit) {
  static_assert(K%kBlock==0 && kBlock==strand::kStep);
  constexpr unsigned cols=strand::Outputs(K), steps=K/kBlock;
  const unsigned lane=threadIdx.x%32, wave=__builtin_amdgcn_readfirstlane(threadIdx.x/32);
  if (block*Waves*cols>=w.n) return;
  const unsigned id=block*Waves+wave, first=id*cols;
  const uint32_t* start=w.starts+(first<w.n ? id : 0);
  const unsigned begin=__builtin_amdgcn_readfirstlane(start[0]), end=__builtin_amdgcn_readfirstlane(start[1]);
  const auto data=StreamRsrc(w.words+size_t(begin)*strand::kLine,(end-begin)*strand::kLine*4);
  const auto inputs=InputRsrc<Packed>(x,rows,K);
  constexpr unsigned line=32*sizeof(Raw<Mx>);
  RowCodes<Rows> codes{data,local.table,local.ring[wave],lane,steps*cols*line};
  codes.Load();
  StageTable<Waves*32>(w.table,local.table);
  if (first>=w.n) return;

  // Stage the next literal strip while this wave follows the current
  // variable-length exponent stream. Never prefetch outside this strand.
  constexpr bool ahead=kLookAhead<Rows> && K>=1536;
  Raw<Mx> next[cols];
  if constexpr (ahead) ReadStrip<Mx,cols>(data,0,lane,next);
  float sum[cols][Rows]={};
#pragma unroll 1
  for (unsigned t=0;t<steps;++t) {
    Raw<Mx> raw[cols];
    if constexpr (ahead) {
      __builtin_memcpy(raw,next,sizeof(raw));
      if (t+1<steps) ReadStrip<Mx,cols>(data,t+1,lane,next);
    } else ReadStrip<Mx,cols>(data,t,lane,raw);
    // Bound the live inputs and decoded weights on the eight-output up projection.
    constexpr bool half_sliced=cols==8 && ((wave13::compact_outputs && Rows>=6) ||
                                         (wave15::small_outputs && (Rows==4 || Rows==5)));
    constexpr bool sliced=!half_sliced && cols==8 && Rows>=8;
    if constexpr (half_sliced) {
      static_assert(cols==8);
      U32x4 dec[4];
      DecodeStrip<Mx,cols>(codes,raw,[&](unsigned c,unsigned i,uint32_t pair) {
        dec[c&3][i]=pair;
        if ((c&3)==3 && i==3) AccumulateHalf<K,Packed>(sum,c&4,dec,inputs,lane,t,rows);
      });
    } else {
      U32x4 in[sliced ? 1 : Rows], decoded[cols];
      if constexpr (!sliced) {
#pragma unroll
        for (unsigned r=0;r<Rows;++r) {
          in[r]=Input8<K,Packed>(inputs,lane,t,r);
          if constexpr (!Packed && Rows>8) {
            if (r%4==3) {
#pragma unroll
              for (int i=0;i<4;++i) asm volatile("" : "+v"(in[r-i]));
            }
          }
        }
      }
      DecodeStrip<Mx,cols>(codes,raw,[&](unsigned c,unsigned i,uint32_t pair) {
        if constexpr (sliced) decoded[c][i]=pair;
        else {
#pragma unroll
          for (int r=0;r<Rows;++r) sum[c][r]=Dot(in[r][i],pair,sum[c][r]);
        }
      });
      if constexpr (sliced) Accumulate<K,Packed>(sum,decoded,inputs,lane,t,rows);
    }
  }
  const unsigned r=linear::FoldRow(lane);
#pragma unroll
  for (unsigned c=0;c<cols;++c) {
    const float v=linear::ExpertFold<16>(sum[c]);
    if (r<unsigned(rows) && first+c<w.n) emit(r,first+c,v);
  }
}

// A block of a projection that stores its products in y.
template<int K,int Rows,bool Packed,bool Mx,int Waves>
__device__ __forceinline__ void ProjectBlock(const Strands& p,unsigned block,int rows,
                                             BlockLocal<Rows,Waves>& local=Local<Rows,Waves>()) {
  StrandBlock<K,Rows,Packed,Mx,Waves>(p.w,p.x,block,rows,local,[&](unsigned r,unsigned i,float v) {
    p.y[size_t(r)*p.stride+i]=p.round ? format::Expand(format::Bfloat(v)) : v;
  });
}

template<class Launch> inline hipError_t DecodeWidth(int rows,Launch launch) {
  switch (rows) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    case 5: launch.template operator()<5>(); break;
    case 6: launch.template operator()<6>(); break;
    default:
      if (rows<1 || rows>kMaxRows) return hipErrorInvalidValue;
      if (rows<=8) launch.template operator()<8>();
      else if (wave9::ten && rows<=10) launch.template operator()<10>();
      else if (rows<=12) launch.template operator()<12>();
      else launch.template operator()<16>();
  }
  return hipGetLastError();
}

constexpr int kStrandThreads=256, kWaves=kStrandThreads/32, kMaxInputs=11;
struct InputGrid { Strands jobs[kMaxInputs]; };

// The projections of the residual reader: K=3072 and packed inputs. GDP has no MXFP8 matrices.
template<int Rows,bool Dsa>
__global__ void __launch_bounds__(kStrandThreads) Inputs(InputGrid p,int rows) {
  unsigned block=blockIdx.x;
  int i=0;
#pragma unroll 1
  for (unsigned blocks;block>=(blocks=Blocks<3072,kWaves>(p.jobs[i].w));++i) block-=blocks;
  if constexpr (Dsa) {
    if (p.jobs[i].w.mx) return ProjectBlock<3072,Rows,true,true,kWaves>(p.jobs[i],block,rows);
  }
  ProjectBlock<3072,Rows,true,false,kWaves>(p.jobs[i],block,rows);
}
inline hipError_t ProjectInputs(std::span<const Strands> jobs,int rows,hipStream_t stream=nullptr) {
  if (jobs.empty() || jobs.size()>kMaxInputs) return hipErrorInvalidValue;
  InputGrid grid{};
  std::copy(jobs.begin(),jobs.end(),grid.jobs);
  unsigned blocks=0;
  bool mx=false;
  for (const auto& j : jobs) {
    if (j.w.k!=3072) return hipErrorInvalidValue;
    blocks+=Blocks<3072,kWaves>(j.w);
    mx|=j.w.mx;
  }
  return DecodeWidth(rows,[&]<int R>() {
    if (mx) Inputs<R,true><<<blocks,kStrandThreads,0,stream>>>(grid,rows);
    else Inputs<R,false><<<blocks,kStrandThreads,0,stream>>>(grid,rows);
  });
}

// One projection in its own grid.
template<int K,int Rows,bool Packed,bool Mx>
__global__ void __launch_bounds__(kStrandThreads) Alone(Strands p,int rows) {
  ProjectBlock<K,Rows,Packed,Mx,kWaves>(p,blockIdx.x,rows);
}

// A single packed projection needs neither the heterogeneous job table nor its per-block search.
inline hipError_t ProjectPacked(Strands p,int rows,hipStream_t stream=nullptr) {
  if (p.w.k!=3072 || !p.w.mx || !p.w.n) return hipErrorInvalidValue;
  return DecodeWidth(rows,[&]<int R>() {
    Alone<3072,R,true,true><<<Blocks<3072,kWaves>(p.w),kStrandThreads,0,stream>>>(p,rows);
  });
}

// Every score of the head.
template<int Rows>
__global__ void __launch_bounds__(kStrandThreads) HeadRows(Huffman p,int rows) {
  HuffmanBlock<3072,Rows,true,kStrandThreads>(p,blockIdx.x,rows);
}
inline hipError_t ProjectHead(Huffman p,int rows,hipStream_t stream=nullptr) {
  return DecodeWidth(rows,[&]<int R>() {
    constexpr unsigned columns=kWaves*kHuffmanCols<R>;
    HeadRows<R><<<(p.w.rows+columns-1)/columns,kStrandThreads,0,stream>>>(p,rows);
  });
}

// The shared W2 and the routed up-projection of an MoE layer write separate updates.
template<int Rows>
__global__ void __launch_bounds__(kStrandThreads) Outputs(Strands shared,Strands up,int rows) {
  const unsigned blocks=Blocks<4096,kWaves>(shared.w);
  if (blockIdx.x<blocks) return ProjectBlock<4096,Rows,true,true,kWaves>(shared,blockIdx.x,rows);
  ProjectBlock<768,Rows,false,false,kWaves>(up,blockIdx.x-blocks,rows);
}
inline hipError_t ProjectOutputs(Strands shared,Strands up,int rows,hipStream_t stream=nullptr) {
  if (shared.w.k!=4096 || !shared.w.mx || up.w.k!=768 || up.w.mx) return hipErrorInvalidValue;
  return DecodeWidth(rows,[&]<int R>() {
    Outputs<R><<<Blocks<4096,kWaves>(shared.w)+Blocks<768,kWaves>(up.w),kStrandThreads,0,stream>>>(shared,up,rows);
  });
}

// Dense W1. A block has all 32 outputs of an MX group: activate them in LDS and store packed BF16 inputs of W2.
template<int Rows>
__global__ void __launch_bounds__(kStrandThreads) DenseActivated(strand::View w,const void* x,uint16_t* out,int rows) {
  constexpr unsigned span=kWaves*strand::Outputs(3072);
  static_assert(span%32==0);
  __shared__ float tile[Rows*span];
  StrandBlock<3072,Rows,true,true,kWaves>(w,x,blockIdx.x,rows,Local<Rows,kWaves>(),[&](unsigned r,unsigned i,float v) {
    tile[r*span+i%span]=format::Expand(format::Bfloat(v));
  });
  linear::PanelSync();
  const unsigned first=blockIdx.x*span;
  for (unsigned i=threadIdx.x;i<unsigned(rows)*span;i+=kStrandThreads) {
    const unsigned col=first+i%span;
    if (col<w.n) g64::StoreDecodeBits(out,i/span*w.n+col,linear::InputValue<true>(tile,i,true));
  }
}
inline hipError_t ActivateDense(strand::View w,const void* x,uint16_t* out,int rows,hipStream_t stream=nullptr) {
  if (w.n%32 || w.k!=3072 || !w.mx) return hipErrorInvalidValue;
  return DecodeWidth(rows,[&]<int R>() {
    DenseActivated<R><<<Blocks<3072,kWaves>(w),kStrandThreads,0,stream>>>(w,x,out,rows);
  });
}

// A single dispatch also covers the full 12,288-column reduction.
template<int Rows>
__global__ void __launch_bounds__(kStrandThreads) DenseDown(Strands p,int rows) {
  ProjectBlock<linear::kMaxDenseK,Rows,true,true,kWaves>(p,blockIdx.x,rows);
}
inline hipError_t ProjectDense(Strands p,int rows,hipStream_t stream=nullptr) {
  if (p.w.k!=linear::kMaxDenseK || !p.w.mx) return hipErrorInvalidValue;
  return DecodeWidth(rows,[&]<int R>() {
    DenseDown<R><<<Blocks<linear::kMaxDenseK,kWaves>(p.w),kStrandThreads,0,stream>>>(p,rows);
  });
}
}  // namespace crucible::nemochonk::kernels::native_decode
