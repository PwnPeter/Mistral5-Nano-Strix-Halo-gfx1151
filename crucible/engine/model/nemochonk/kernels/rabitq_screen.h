// SPDX-License-Identifier: Apache-2.0 AND MIT
//
// The three-stage screen of the native output head: one-bit and two-bit codes of the rotated vocabulary rows bound every
// score, and only the rows that can still win get the exact BF16 score of the full readout.
//
// Adapted from strigid-ai/strigid and gufo-org/gufo (nemochonk_head_screen.hip), under the MIT License:
//   Copyright (c) 2026 gufo contributors
//   Copyright (c) 2026 Strigid contributors
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
// persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and
// this permission notice shall be included in all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// Codes. D scales each column and M = I + (0.3 - 1) u u' the part along the unit mean row u. The input takes the exact
// inverses, so <M D w, M^-1 D^-1 x> = <w, x>. R is an orthonormal pseudorandom rotation, so it keeps the product as well.
// The code c of a rotated row v holds the signs of its values, or +-1 and +-3, and has the scale f = |v|^2 / (c . v).
// Then e = f c - v is orthogonal to v.
//
// Bound. With the input rounded to k delta, v . x - f c . (k delta) = f c . (x - k delta) - e . x. Only the part of x
// across v meets e. The rotation spreads its direction, which gives e . x a deviation of |e| |x| / sqrt(K - 1). The
// dithered rounding errors are independent with mean zero. The sum passes kSigmas deviations with a probability of about
// 2^-50 for one row and one input. This is a statistical bound over the rotation, not the worst case of the Q4 screen.
#pragma once
#include "../../../gfx1151/cache_hints.h"
#include "formats.h"
#include "wave7.h"

#include <algorithm>
#include <iterator>
#include <vector>

#ifdef __HIPCC__
#define RABITQ_BOTH __host__ __device__ __forceinline__
#else
#define RABITQ_BOTH inline
#endif

namespace crucible::nemochonk::kernels::screen {
constexpr int kScreenWidth=3072, max_rows=16;

namespace rabitq {
constexpr int kRabitqThreads=256, kWaves=kRabitqThreads/32;
constexpr int kPoints=4*kRabitqThreads, kThirds=kScreenWidth/kPoints;  // The rotation transforms each third by itself.
static_assert(kThirds==3 && kThirds*kPoints==kScreenWidth);
constexpr int kWords=kScreenWidth/32;                                 // Sign words of a row.
constexpr int kPrefixWords=64, kPrefixSteps=kPrefixWords/4;           // Those of stage 1.
constexpr int kSignWords=kWords-kPrefixWords, kRestWords=kSignWords+kWords;  // The other signs, then the second bits.
constexpr int kPlanes=5, kInputMax=(1<<(kPlanes-1))-1;                // Bits of a rotated input value.
constexpr int kShardBlocks=4;     // Each shard of this many stage 1 blocks gives one exact score to the threshold.
constexpr int kRestBlocks=64, kExactBlocks=256;
constexpr int kBoundBlocks=160, kBoundRows=4;  // The blocks and the most inputs of a launch that bounds every row.
constexpr float kMeanScale=0.3f;
constexpr float kStep=0.996f;     // The second bit splits |v| here, in root mean squares.
constexpr float kSigmas=8.3256f;  // sqrt(100 ln 2): exp(-z^2/2) = 2^-50.
// Rounding relative to |v| |x|. The readout has fewer than 106 roundings per leaf, 6.4e-6 of |w| |x|. The mean scale can
// make |v| |x| smaller by 0.3 at most. The rotations, the scales and the bounds add a few 1e-6.
constexpr float kRounding=5e-5f;
// Squared norms where every product and sum above stays normal. Other rows and inputs have no bound: score them exactly.
constexpr float kMinSquare=1e-20f, kMaxSquare=1e20f;

RABITQ_BOTH bool Usable(float square) { return square>=kMinSquare && square<=kMaxSquare; }  // False for a NaN.

// The bits of position i in stream r: the finalizer of MurmurHash3 on a counter. They depend on no weight and no input.
RABITQ_BOTH uint32_t Random(int r,int i) {
  uint32_t h=uint32_t(r*kScreenWidth+i+1)*0x9e3779b9u;
  h=(h^h>>16)*0x85ebca6bu;
  h=(h^h>>13)*0xc2b2ae35u;
  return h^h>>16;
}
RABITQ_BOTH float Flip(float v,int round,int i) {
  return __builtin_bit_cast(float,__builtin_bit_cast(uint32_t,v)^(Random(round,i)&0x80000000u));
}
// Round v up with the probability of its fraction. |v| <= kInputMax.
RABITQ_BOTH int Dither(float v,int i) {
  const int k=int(floorf(v+float(Random(2,i)>>8)*0x1p-24f));
  return k<kInputMax ? k : kInputMax;
}
// Between the rounds, position i takes this value. It spreads the thirds into each other.
RABITQ_BOTH int Source(int i) { return i%kThirds*kPoints+i/kThirds; }
// Element i of the radix-4 step of thread t over base-4 digit p.
RABITQ_BOTH int Radix(int t,int p,int i) {
  return t>>(2*p)<<(2*p+2) | i<<(2*p) | (t&((1<<(2*p))-1));
}
RABITQ_BOTH void Hadamard(float (&v)[4]) {
  const float s0=v[0]+v[1], d0=v[0]-v[1], s1=v[2]+v[3], d1=v[2]-v[3];
  v[0]=0.5f*(s0+s1), v[1]=0.5f*(d0+d1), v[2]=0.5f*(s0-s1), v[3]=0.5f*(d0-d1);
}

// Two bits hold -3, -1, 1 and 3 as 0 to 3. The upper one is the sign.
RABITQ_BOTH unsigned Code(float v,float step) {
  const unsigned up=v>=0, far=fabsf(v)>=step;
  return up<<1 | unsigned(far==up);
}

// Sums over a rotated row v: |v|^2, c . v for the prefix, one-bit and two-bit codes, and |c|^2 of the latter.
struct Moments { float square,dot[3],codes; };
// The scale f of each code, and in units of f the length of the code error and of the row.
struct Scales { float f[3],slack[3][2]; };
RABITQ_BOTH Scales Fit(const Moments& m) {
  Scales s{};
  if (m.dot[1]==0) return s;  // A zero row scores zero.
  if (!Usable(m.square) || !(m.dot[0]>0)) {
    for (float& f:s.f) f=NAN;  // Its bounds are NaN, so each stage keeps this row.
    return s;
  }
  const float codes[3]={32.f*kPrefixWords,float(kScreenWidth),m.codes};
  for (int c=0;c<3;++c) {
    s.f[c]=m.square/m.dot[c];
    const float v=m.square/(s.f[c]*s.f[c]);
    s.slack[c][0]=sqrtf(fmaxf(codes[c]-v,0.f));
    s.slack[c][1]=sqrtf(v);
  }
  return s;
}
// What a bound adds to a sum over the input before the scale of the row. slack: the maxima over all rows.
RABITQ_BOTH float Allowance(float error,float length,float norm,float delta) {
  const float code=error*norm/sqrtf(float(kScreenWidth-1));
  const float input=0.5f*delta*sqrtf(error*error+length*length);  // Hoeffding. |c|^2 = |v/f|^2 + |e/f|^2.
  return kSigmas*sqrtf(code*code+input*input)+kRounding*length*norm;
}
// The largest float that is not above peak + margin.
RABITQ_BOTH float Threshold(float peak,double margin) {
  const double t=double(peak)+margin;
  const float f=float(t);
  return double(f)>t ? nextafterf(f,-INFINITY) : f;
}
// Keep ties, and keep each row whose bound is not a number.
RABITQ_BOTH bool MayReach(float bound,float threshold) { return !(bound<threshold); }
// A wide race wants the scores within margin of the maximum, and the mass of the other rows for 1/temperature = rate. A
// zero rate wants no mass.
struct BoundRule { double margin; float rate; };
// An upper bound on the weight exp((score - maximum) * rate) of a row that a list of the scores within margin omits. Such
// a row has a bound below the threshold, or an exact score that only some other exact score keeps off the list. The peak
// is at most the maximum.
RABITQ_BOTH float TailWeight(bool exact,float bound,float peak,const BoundRule& rule) {
  return expf(rule.rate*float(exact ? rule.margin : double(bound)-peak));
}
// A partial sum in units of 2^-32, rounded up past the errors of fewer than 1000 terms.
RABITQ_BOTH unsigned long long TailUnits(float mass) { return (unsigned long long)(double(mass)*(1.0001*0x1p32))+1; }
// The draft ranks these values, so every one must be finite.
RABITQ_BOTH float Finite(float v) { return fabsf(v)<=__FLT_MAX__ ? v : 0; }

// Column factors from the root mean square of the head's columns: any positive ones give the same scores. The bounds are
// tightest near sqrt(rms of the input / rms of the column). With the gain of the output norm, use the power-law fit of
// strigid for the inputs of this model. Without it, take all inputs as equal.
struct Factors { std::vector<float> columns,inverse,mean; };
inline Factors FitColumns(const double* sum,const double* square,int rows,const uint16_t* gain) {
  constexpr double kGain=2.36, kColumn=0.676, kRange=32;
  Factors f{std::vector<float>(kScreenWidth),std::vector<float>(kScreenWidth),std::vector<float>(kScreenWidth)};
  const auto usable=[](float v) { return v>0 && std::isfinite(v); };
  for (int i=0;i<kScreenWidth;++i) {
    const double rms=std::sqrt(square[i]/rows);
    f.columns[i]=float(gain ? std::sqrt(std::pow(std::fabs(double(format::Expand(gain[i]))),kGain)*std::pow(rms,kColumn-1))
                            : 1/std::sqrt(rms));
  }
  std::vector<float> sorted;
  std::copy_if(f.columns.begin(),f.columns.end(),std::back_inserter(sorted),usable);
  float median=1.f;
  if (!sorted.empty()) {
    const auto middle=sorted.begin()+sorted.size()/2;
    std::nth_element(sorted.begin(),middle,sorted.end());
    median=*middle;
  }
  double length=0;
  for (int i=0;i<kScreenWidth;++i) {
    float& c=f.columns[i];
    c=usable(c) ? float(std::clamp(double(c)/median,1/kRange,kRange)) : 1.f;
    f.inverse[i]=1/c;
    length+=std::pow(sum[i]*c,2);
  }
  // A unit vector makes the two mean scales exact inverses. Zero turns them off.
  const bool some=length>0 && std::isfinite(length);
  for (int i=0;i<kScreenWidth;++i) f.mean[i]=some ? float(sum[i]*f.columns[i]/std::sqrt(length)) : 0.f;
  return f;
}

// The scalar reference of the kernels below, with the same functions. The host test runs it against exact scores.
namespace host {
struct Index {
  int rows;
  Factors factors;
  std::vector<uint32_t> prefix,rest;  // [rows][kPrefixWords] and [rows][kRestWords].
  std::vector<Scales> scales;
  float slack[3][2]={};
};
struct Survivors { int rest=0,refined=0,exact=0; };  // The rows that enter stage 2, stage 3 and the exact score.

inline std::vector<float> RotateHost(const std::vector<float>& x) {
  auto from=x, a=x;
  for (int round=0;round<2;++round) {
    for (int i=0;i<kScreenWidth;++i) a[i]=Flip(from[round ? Source(i) : i],round,i);
    for (int p=4;p>=0;--p)
      for (int third=0;third<kThirds;++third)
        for (int t=0;t<kRabitqThreads;++t) {
          float v[4];
          for (int i=0;i<4;++i) v[i]=a[third*kPoints+Radix(t,p,i)];
          Hadamard(v);
          for (int i=0;i<4;++i) a[third*kPoints+Radix(t,p,i)]=v[i];
        }
    from=a;
  }
  return a;
}
// v D, then the scale of the part along the mean.
inline std::vector<float> ScaleHost(const float* v,const std::vector<float>& columns,const std::vector<float>& mean,float scale) {
  std::vector<float> out(kScreenWidth);
  float along=0;
  for (int i=0;i<kScreenWidth;++i) along=fmaf(out[i]=v[i]*columns[i],mean[i],along);
  along*=scale-1;
  for (int i=0;i<kScreenWidth;++i) out[i]=fmaf(along,mean[i],out[i]);
  return out;
}

inline void PackRowHost(Index& index,const uint16_t* w,int row) {
  std::vector<float> v(kScreenWidth);
  for (int i=0;i<kScreenWidth;++i) v[i]=format::Expand(w[i]);
  v=RotateHost(ScaleHost(v.data(),index.factors.columns,index.factors.mean,kMeanScale));
  Moments m{};
  for (int i=0;i<kScreenWidth;++i) {
    m.square=fmaf(v[i],v[i],m.square);
    m.dot[1]+=fabsf(v[i]);
    if (i<32*kPrefixWords) m.dot[0]+=fabsf(v[i]);
  }
  const float step=kStep*sqrtf(m.square/kScreenWidth);
  auto *prefix=&index.prefix[size_t(row)*kPrefixWords], *rest=&index.rest[size_t(row)*kRestWords];
  for (int i=0;i<kScreenWidth;++i) {
    const float size=fabsf(v[i])>=step ? 3.f : 1.f;
    m.dot[2]=fmaf(size,fabsf(v[i]),m.dot[2]);
    m.codes+=size*size;
    const unsigned code=Code(v[i],step), word=i/32;
    (word<kPrefixWords ? prefix[word] : rest[word-kPrefixWords])|=(code>>1)<<i%32;
    rest[kSignWords+word]|=(code&1)<<i%32;
  }
  const auto s=index.scales[row]=Fit(m);
  for (int c=0;c<3;++c)
    for (int j=0;j<2;++j) index.slack[c][j]=std::max(index.slack[c][j],s.slack[c][j]);
}

inline Index BuildHost(const uint16_t* w,int rows,const uint16_t* gain=nullptr) {
  std::vector<double> sum(kScreenWidth), square(kScreenWidth);
  for (int r=0;r<rows;++r)
    for (int i=0;i<kScreenWidth;++i) {
      const double v=format::Expand(w[size_t(r)*kScreenWidth+i]);
      sum[i]+=v, square[i]+=v*v;
    }
  Index index{rows,FitColumns(sum.data(),square.data(),rows,gain),std::vector<uint32_t>(size_t(rows)*kPrefixWords),
              std::vector<uint32_t>(size_t(rows)*kRestWords),std::vector<Scales>(rows)};
  for (int r=0;r<rows;++r) PackRowHost(index,w+size_t(r)*kScreenWidth,r);
  return index;
}

// prior and out have a value for each row. exact(row) is the target's score. With a tail, this is ScreenBoundKernel: no row
// stops at an earlier bound, and the tail gets the mass of the rows that a list within margin omits.
template<class Exact>
inline Survivors ScreenHost(const Index& index,const float* x,double margin,float* prior,float* out,const Exact& exact,
                            float rate=0,unsigned long long* tail=nullptr) {
  const auto a=RotateHost(ScaleHost(x,index.factors.inverse,index.factors.mean,1/kMeanScale));
  float square=0,top=0;
  for (float v:a) square=fmaf(v,v,square), top=fmaxf(top,fabsf(v));
  const bool valid=Usable(square);
  const float delta=valid ? top/kInputMax : 0, inverse=valid ? 1/delta : 0;
  std::vector<int> k(kScreenWidth);
  if (valid) for (int i=0;i<kScreenWidth;++i) k[i]=Dither(a[i]*inverse,i);
  float add[3];
  for (int c=0;c<3;++c) add[c]=valid ? Allowance(index.slack[c][0],index.slack[c][1],sqrtf(square),delta) : INFINITY;
  // sum of k times +-1, for the bits of words [first,last).
  const auto dot=[&](const uint32_t* bits,int first,int last) {
    int s=0;
    for (int i=32*first;i<32*last;++i) s+=(bits[i/32-first]>>i%32&1) ? k[i] : -k[i];
    return delta*float(s);
  };
  Survivors n;
  std::vector<float> first(index.rows);
  float peak=-INFINITY;
  for (int shard=0;shard<index.rows;shard+=kShardBlocks*kRabitqThreads) {
    int best=shard;
    for (int r=shard;r<std::min(index.rows,shard+kShardBlocks*kRabitqThreads);++r) {
      first[r]=dot(&index.prefix[size_t(r)*kPrefixWords],0,kPrefixWords);
      prior[r]=Finite(index.scales[r].f[0]*first[r]);
      if (prior[r]>prior[best]) best=r;
    }
    const float v=exact(best);
    if (v>peak) peak=v;
  }
  const float threshold=Threshold(peak,margin);
  for (int r=0;r<index.rows;++r) {
    const auto& f=index.scales[r].f;
    const auto* rest=&index.rest[size_t(r)*kRestWords];
    out[r]=-INFINITY;
    if (!tail && !MayReach(f[0]*(first[r]+add[0]),threshold)) continue;
    ++n.rest;
    const float one=first[r]+dot(rest,kPrefixWords,kWords);
    prior[r]=Finite(f[1]*one);
    if (!tail && !MayReach(f[1]*(one+add[1]),threshold)) continue;
    ++n.refined;
    const float two=2*one+dot(rest+kSignWords,0,kWords);
    prior[r]=Finite(f[2]*two);
    const float bound=f[2]*(two+add[2]);
    const bool keep=MayReach(bound,threshold);
    if (tail) *tail+=TailUnits(TailWeight(keep,bound,peak,{margin,rate}));
    if (!keep) continue;
    ++n.exact;
    out[r]=exact(r);
    prior[r]=Finite(out[r]);
  }
  return n;
}
}  // namespace host

#ifdef __HIPCC__
// Of a rotated input: its integers in bit planes, and in the form that stage 1 and stage 2 sum. With k = 2 h + l, and for
// word c of step j, halves[j][0][c] has the bits l, and halves[j][1+g][c] the four-bit h of values g, g+4, ..., g+28.
struct alignas(16) Query {
  uint32_t planes[kWords/4][kPlanes][4];
  uint32_t halves[kWords/4][5][4];
  float delta,add[3];  // Allowances of the prefix, one-bit and two-bit sums.
  int prefix_sum,sum;
};
struct Best { float score; int id; };

// The codes of a head with Vocab rows, and the workspace of a pass.
template<int Vocab> struct Index {
  static constexpr int kVocab=Vocab, kBlocks=Vocab/kRabitqThreads, kPeakShards=(kBlocks+kShardBlocks-1)/kShardBlocks;
  static constexpr int kGroups=16;  // Partial sums of the column statistics.
  static_assert(Vocab%kRabitqThreads==0 && size_t(kGroups)*2*kScreenWidth<=size_t(max_rows)*Vocab);
  Query query[max_rows];  // First: with a small offset, the compiler can merge the scalar loads of a step.
  alignas(16) uint32_t prefix[size_t(Vocab)*kPrefixWords];  // [kBlocks][kPrefixSteps][kRabitqThreads rows][4].
  alignas(16) uint32_t rest[size_t(Vocab)*kRestWords];
  float prefix_scales[Vocab];
  float2 scales[Vocab];  // One-bit and two-bit.
  float columns[kScreenWidth],inverse[kScreenWidth],mean[kScreenWidth];
  uint32_t slack[3][2];  // Bits of nonnegative floats, so an integer maximum orders them.
  uint32_t peak[max_rows];   // Key of the best exact score so far.
  float threshold[max_rows]; // Rounded-down threshold(peak, margin) published by ScreenSelect.
  int left[max_rows],count;  // Rows on the two lists.
  int candidates[size_t(max_rows)*Vocab];  // The rows that stage 1 leaves, for each input.
  int list[size_t(max_rows)*Vocab];        // The rows that stage 2 leaves, for all inputs: input * Vocab + row.
  Best best[size_t(max_rows)*kBlocks];
  RABITQ_BOTH float* Partial() { return reinterpret_cast<float*>(candidates); }  // [kGroups][2][kScreenWidth], in the build only.
};

// Exchange lanes with register moves, without LDS.
template<int D,class T> __device__ __forceinline__ T XorLane(T x) {
  const int v=__builtin_bit_cast(int,x);
  if constexpr (D<16) return __builtin_bit_cast(T,__builtin_amdgcn_update_dpp(0,v,0x160|D,15,15,false));
  else return __builtin_bit_cast(T,__builtin_amdgcn_permlanex16(v,v,0x76543210,0xfedcba98,false,false));
}
template<class T,class Op> __device__ __forceinline__ T WaveFold(T v,Op op) {
  v=op(v,XorLane<16>(v));
  v=op(v,XorLane<8>(v));
  v=op(v,XorLane<4>(v));
  v=op(v,XorLane<2>(v));
  return op(v,XorLane<1>(v));
}
struct Add { template<class T> __device__ __forceinline__ T operator()(T a,T b) const { return a+b; } };
struct Max { __device__ __forceinline__ float operator()(float a,float b) const { return fmaxf(a,b); } };
// Fold N values of each thread over the block. All threads get the results.
template<class T,int N,class Op>
__device__ __forceinline__ void BlockFold(T (&v)[N],uint32_t (&part)[kWaves][4],Op op) {
  static_assert(N<=4);
#pragma unroll
  for (int i=0;i<N;++i) {
    v[i]=WaveFold(v[i],op);
    if (threadIdx.x%32==0) part[threadIdx.x/32][i]=__builtin_bit_cast(uint32_t,v[i]);
  }
  __syncthreads();
#pragma unroll
  for (int i=0;i<N;++i) {
    v[i]=__builtin_bit_cast(T,part[0][i]);
#pragma unroll
    for (int w=1;w<kWaves;++w) v[i]=op(v[i],__builtin_bit_cast(T,part[w][i]));
  }
  __syncthreads();
}

// An unsigned key with the order of the floats, for an atomic maximum.
__device__ __forceinline__ uint32_t Key(float v) {
  const uint32_t u=__float_as_uint(v);
  return u&0x80000000u ? ~u : u|0x80000000u;
}
__device__ __forceinline__ float Unkey(uint32_t k) { return __uint_as_float(k&0x80000000u ? k&0x7fffffffu : ~k); }

// The rotation of value(i) into LDS, for a block of kRabitqThreads. It ends with a barrier.
template<class Load>
__device__ __forceinline__ void Rotate(float (&a)[kScreenWidth],const Load& value) {
  float v[kThirds][4];
#pragma unroll
  for (int round=0;round<2;++round) {
#pragma unroll
    for (int p=4;p>=0;--p) {
#pragma unroll
      for (int c=0;c<kThirds;++c)
#pragma unroll
        for (int i=0;i<4;++i) {
          const int j=c*kPoints+Radix(threadIdx.x,p,i);
          v[c][i]=p<4 ? a[j] : Flip(round ? a[Source(j)] : value(j),round,j);
        }
      if (p==4 && round) __syncthreads();
#pragma unroll
      for (int c=0;c<kThirds;++c) {
        Hadamard(v[c]);
#pragma unroll
        for (int i=0;i<4;++i) a[c*kPoints+Radix(threadIdx.x,p,i)]=v[c][i];
      }
      __syncthreads();
    }
  }
}

// Column sums of n expanded rows. Each block owns its partial sums, so the result does not depend on the schedule.
template<class Index>
__global__ void __launch_bounds__(kRabitqThreads) ColumnStats(const uint16_t* w,Index* index,int n) {
  const int col=blockIdx.x*kRabitqThreads+threadIdx.x;
  float sum=0,square=0;
#pragma clang loop unroll_count(4)
  for (int row=blockIdx.y;row<n;row+=Index::kGroups) {
    const float v=format::Expand(w[size_t(row)*kScreenWidth+col]);
    sum+=v;
    square=fmaf(v,v,square);
  }
  auto* partial=index->Partial()+blockIdx.y*2*kScreenWidth+col;
  partial[0]+=sum;
  partial[kScreenWidth]+=square;
}

// The codes of one expanded row in a block.
template<class Index>
__global__ void __launch_bounds__(kRabitqThreads) Encode(const uint16_t* w,Index* index,int first) {
  __shared__ float a[kScreenWidth];
  __shared__ uint32_t part[kWaves][4];
  const int t=threadIdx.x, row=first+blockIdx.x;
  w+=size_t(blockIdx.x)*kScreenWidth;
  const auto scaled=[&](int i) { return format::Expand(w[i])*index->columns[i]; };
  float along[1]={};
#pragma unroll
  for (int i=t;i<kScreenWidth;i+=kRabitqThreads) along[0]=fmaf(scaled(i),index->mean[i],along[0]);
  BlockFold(along,part,Add{});
  along[0]*=kMeanScale-1;
  Rotate(a,[&](int i) { return fmaf(along[0],index->mean[i],scaled(i)); });
  float sums[3]={};  // |v|^2, c . v of the prefix and of the one-bit code.
#pragma unroll
  for (int i=t;i<kScreenWidth;i+=kRabitqThreads) {
    sums[0]=fmaf(a[i],a[i],sums[0]);
    sums[2]+=fabsf(a[i]);
    if (i<32*kPrefixWords) sums[1]+=fabsf(a[i]);
  }
  BlockFold(sums,part,Add{});
  const float step=kStep*sqrtf(sums[0]/kScreenWidth);
  float two[2]={};
#pragma unroll
  for (int i=t;i<kScreenWidth;i+=kRabitqThreads) {
    const float size=fabsf(a[i])>=step ? 3.f : 1.f;
    two[0]=fmaf(size,fabsf(a[i]),two[0]);
    two[1]+=size*size;
  }
  BlockFold(two,part,Add{});
  if (t<kWords) {
    uint32_t sign=0,low=0;
#pragma unroll 4
    for (int i=0;i<32;++i) {
      const unsigned code=Code(a[32*t+i],step);
      sign|=(code>>1)<<i;
      low|=(code&1)<<i;
    }
    auto* rest=index->rest+size_t(row)*kRestWords;
    const size_t line=size_t(row/kRabitqThreads*kPrefixSteps+t/4)*kRabitqThreads+row%kRabitqThreads;
    if (t<kPrefixWords) index->prefix[line*4+t%4]=sign;
    else rest[t-kPrefixWords]=sign;
    rest[kSignWords+t]=low;
  }
  if (t) return;
  const auto s=Fit({sums[0],{sums[1],sums[2],two[0]},two[1]});
  index->prefix_scales[row]=s.f[0];
  index->scales[row]={s.f[1],s.f[2]};
#pragma unroll
  for (int c=0;c<3;++c)
#pragma unroll
    for (int j=0;j<2;++j) atomicMax(&index->slack[c][j],__float_as_uint(s.slack[c][j]));
}

// The build: Begin, AddStats for all rows, FitStats, then AddCodes for all rows.
template<class Index> inline hipError_t Begin(Index* index) {
  const auto status=hipMemsetAsync(index->Partial(),0,sizeof(float)*Index::kGroups*2*kScreenWidth,nullptr);
  return status==hipSuccess ? hipMemsetAsync(index->slack,0,sizeof(index->slack),nullptr) : status;
}
template<class Index> inline hipError_t AddStats(const uint16_t* w,Index* index,int n) {
  ColumnStats<<<dim3(kScreenWidth/kRabitqThreads,Index::kGroups),kRabitqThreads>>>(w,index,n);
  return hipGetLastError();
}
template<class Index> inline hipError_t AddCodes(const uint16_t* w,Index* index,int first,int n) {
  Encode<<<n,kRabitqThreads>>>(w,index,first);
  return hipGetLastError();
}
// gain: the BF16 output norm on the device, or null.
template<class Index> inline hipError_t FitStats(Index* index,const uint16_t* gain) {
  std::vector<float> partial(size_t(Index::kGroups)*2*kScreenWidth);
  std::vector<uint16_t> norm(gain ? kScreenWidth : 0);
  auto status=hipMemcpy(partial.data(),index->Partial(),partial.size()*sizeof(float),hipMemcpyDeviceToHost);
  if (status==hipSuccess && gain) status=hipMemcpy(norm.data(),gain,norm.size()*sizeof(uint16_t),hipMemcpyDeviceToHost);
  if (status!=hipSuccess) return status;
  std::vector<double> total(2*kScreenWidth);
  for (size_t i=0;i<partial.size();++i) total[i%total.size()]+=partial[i];
  const auto f=FitColumns(total.data(),total.data()+kScreenWidth,Index::kVocab,gain ? norm.data() : nullptr);
  constexpr size_t bytes=kScreenWidth*sizeof(float);
  status=hipMemcpy(index->columns,f.columns.data(),bytes,hipMemcpyHostToDevice);
  if (status==hipSuccess) status=hipMemcpy(index->inverse,f.inverse.data(),bytes,hipMemcpyHostToDevice);
  if (status==hipSuccess) status=hipMemcpy(index->mean,f.mean.data(),bytes,hipMemcpyHostToDevice);
  return status;
}

// Rotate and round one input in a block, and reset its part of the workspace.
template<class Index>
__global__ void __launch_bounds__(kRabitqThreads) ScreenPrepare(const float* x,Index* index,float* hidden) {
  __shared__ float a[kScreenWidth];
  __shared__ uint32_t part[kWaves][4];
  const int r=blockIdx.x, t=threadIdx.x;
  x+=r*kScreenWidth;
  float along[1]={};
#pragma unroll
  for (int i=t;i<kScreenWidth;i+=kRabitqThreads) {
    hidden[r*kScreenWidth+i]=x[i];  // Unmodified, for a lazy full readout.
    along[0]=fmaf(x[i]*index->inverse[i],index->mean[i],along[0]);
  }
  BlockFold(along,part,Add{});
  along[0]*=1/kMeanScale-1;
  Rotate(a,[&](int i) { return fmaf(along[0],index->mean[i],x[i]*index->inverse[i]); });
  float square[1]={}, top[1]={};
#pragma unroll
  for (int i=t;i<kScreenWidth;i+=kRabitqThreads) {
    square[0]=fmaf(a[i],a[i],square[0]);
    top[0]=fmaxf(top[0],fabsf(a[i]));
  }
  BlockFold(square,part,Add{});
  BlockFold(top,part,Max{});
  // An input without a bound leaves zero codes and infinite allowances. Each row then gets its exact score.
  const bool valid=Usable(square[0]);
  const float delta=valid ? top[0]/kInputMax : 0, inverse=valid ? 1/delta : 0;
  const auto level=[&](int i) { return valid ? Dither(a[i]*inverse,i) : 0; };
  int sums[2]={};
#pragma unroll
  for (int i=t;i<kScreenWidth;i+=kRabitqThreads) {
    const int k=level(i);
    sums[0]+=k;
    if (i<32*kPrefixWords) sums[1]+=k;
  }
  BlockFold(sums,part,Add{});
  auto& q=index->query[r];
  if (t<kWords) {
    uint32_t planes[kPlanes]={}, high[4]={};
#pragma unroll 4
    for (int i=0;i<32;++i) {
      const int k=level(32*t+i);
#pragma unroll
      for (int b=0;b<kPlanes;++b) planes[b]|=(uint32_t(k>>b)&1)<<i;
      high[i%4]|=(uint32_t(k>>1)&15)<<(i/4*4);
    }
#pragma unroll
    for (int b=0;b<kPlanes;++b) q.planes[t/4][b][t%4]=planes[b];
    q.halves[t/4][0][t%4]=planes[0];
#pragma unroll
    for (int g=0;g<4;++g) q.halves[t/4][1+g][t%4]=high[g];
  }
  if (t) return;
  q.delta=delta;
  q.sum=sums[0];
  q.prefix_sum=sums[1];
#pragma unroll
  for (int c=0;c<3;++c)
    q.add[c]=valid ? Allowance(__uint_as_float(index->slack[c][0]),__uint_as_float(index->slack[c][1]),sqrtf(square[0]),delta)
                   : INFINITY;
  index->peak[r]=Key(-INFINITY);
  index->left[r]=0;
  if (!r) index->count=0;
}

// A word of the codes or a scale. A pass reads each once.
template<class T> __device__ __forceinline__ T Once(const T* p) {
  if constexpr (wave18::load_once) return LoadOnce(p);
  else return *p;
}

// n += popcount(x & plane). As an expression, the scheduler moves all ANDs before the counts and spills.
__device__ __forceinline__ void CountBits(uint32_t x,uint32_t plane,int& n) {
  uint32_t both;
  asm("v_and_b32_e32 %1, %2, %3\n\tv_bcnt_u32_b32 %0, %1, %0" : "+v"(n), "=&v"(both) : "s"(plane), "v"(x));
}
// n += the products of the eight unsigned nibbles of x and the signed ones of y.
__device__ __forceinline__ void DotNibbles(uint32_t x,uint32_t y,int& n) {
  asm("v_dot8_i32_iu4 %0, %1, %2, %0 neg_lo:[0,1,0]" : "+v"(n) : "v"(x), "s"(y));
}
// Constant for the launch and the same for a wave: scalar loads.
using ScalarWord=const __attribute__((address_space(4))) uint32_t;
// Add the input's low bits and high halves under four sign words.
__device__ __forceinline__ void AddSigns(const U32x4& signs,const uint32_t (&halves)[5][4],int& low,int& high) {
  // Without this barrier, the scheduler loads the inputs of all steps first and spills scalar registers.
  __builtin_amdgcn_sched_barrier(0);
  auto* half=(ScalarWord*)&halves[0][0];
#pragma unroll
  for (int w=0;w<4;++w) CountBits(signs[w],half[w],low);
#pragma unroll
  for (int g=0;g<4;++g)
#pragma unroll
    for (int w=0;w<4;++w) DotNibbles(signs[w]>>g&0x11111111u,half[4+4*g+w],high);
}

// Stage 1, a lane for each row: the estimate from the first signs in prior, its bound in sparse, and the block's best row.
template<int Rows,class Index>
__global__ void __launch_bounds__(kRabitqThreads) ScreenKernel(Index* index,float* prior,float* sparse) {
  __shared__ Best top[kWaves][Rows];
  const int t=threadIdx.x, lane=t%32, row=blockIdx.x*kRabitqThreads+t;
  // The waves of a block read neighboring addresses together.
  const auto* signs=reinterpret_cast<const U32x4*>(index->prefix)+size_t(blockIdx.x)*kPrefixSteps*kRabitqThreads+t;
  const float f=Once(&index->prefix_scales[row]);
  constexpr int chunk=Rows<=4 ? kPrefixSteps : Rows<=8 ? kPrefixSteps/2 : kPrefixSteps/4;  // Fits the instruction cache.
  int low[Rows]={}, high[Rows]={};
#pragma nounroll
  for (int from=0;from<kPrefixSteps;from+=chunk) {
    U32x4 c[chunk];
#pragma unroll
    for (int j=0;j<chunk;++j) c[j]=Once(&signs[(from+j)*kRabitqThreads]);
#pragma unroll
    for (int j=0;j<chunk;++j)
#pragma unroll
      for (int r=0;r<Rows;++r) AddSigns(c[j],index->query[r].halves[from+j],low[r],high[r]);
  }
#pragma unroll
  for (int r=0;r<Rows;++r) {
    const auto& q=index->query[r];
    const float dot=q.delta*float(2*(2*high[r]+low[r])-q.prefix_sum);
    float v=Finite(f*dot);
    const size_t at=size_t(r)*Index::kVocab+row;
    prior[at]=v;
    sparse[at]=f*(dot+q.add[0]);
    int id=row;
    const auto better=[&](float other,int peer) {
      if (other>v || (other==v && peer<id)) v=other, id=peer;
    };
    better(XorLane<16>(v),XorLane<16>(id));
    better(XorLane<8>(v),XorLane<8>(id));
    better(XorLane<4>(v),XorLane<4>(id));
    better(XorLane<2>(v),XorLane<2>(id));
    better(XorLane<1>(v),XorLane<1>(id));
    if (!lane) top[t/32][r]={v,id};
  }
  __syncthreads();
  if (t>=Rows) return;
  auto best=top[0][t];
#pragma unroll
  for (int w=1;w<kWaves;++w)
    if (top[w][t].score>best.score) best=top[w][t];
  index->best[size_t(t)*Index::kBlocks+blockIdx.x]=best;
}

// The threshold of an input is the largest exact score among the best rows of the shards. The maximum is at least that.
template<class Head,class Index>
__global__ void __launch_bounds__(kRabitqThreads) ScreenPeak(Head head,const float* x,Index* index) {
  const int r=blockIdx.y, lane=threadIdx.x%32, shard=blockIdx.x*kWaves+threadIdx.x/32;
  head.template Open<kRabitqThreads>();
  if (shard>=Index::kPeakShards) return;
  const auto* best=index->best+size_t(r)*Index::kBlocks;
  Best top=best[shard*kShardBlocks];
#pragma unroll
  for (int b=shard*kShardBlocks+1;b<(shard+1)*kShardBlocks;++b)
    if (b<Index::kBlocks && best[b].score>top.score) top=best[b];
  const float score=head.Score(x+r*kScreenWidth,top.id);
  if (!lane && score==score) atomicMax(&index->peak[r],Key(score));
}

// The rows that can still win go to the list of their input. All others are final.
template<class Index>
__global__ void __launch_bounds__(kRabitqThreads) ScreenSelect(Index* index,float* sparse,double margin) {
  const int r=blockIdx.x, row=blockIdx.y*kRabitqThreads+threadIdx.x, lane=threadIdx.x%32;
  float* score=sparse+size_t(r)*Index::kVocab+row;
  const float threshold=Threshold(Unkey(index->peak[r]),margin);
  if (!blockIdx.y && !threadIdx.x) index->threshold[r]=threshold;
  const bool keep=MayReach(*score,threshold);
  if (!keep) *score=-INFINITY;
  const uint32_t mask=__ballot(keep);
  if (!mask) return;
  int at=0;
  if (!lane) at=atomicAdd(&index->left[r],__popc(mask));  // One reservation for a wave.
  at=__builtin_amdgcn_readfirstlane(at);
  if (keep) index->candidates[size_t(r)*Index::kVocab+__builtin_amdgcn_mbcnt_lo(mask,at)]=row;
}

// Stage 2, a lane for each candidate: the other signs. It takes the sum of stage 1 back from its bound.
template<class Index>
__global__ void __launch_bounds__(kRabitqThreads) ScreenRest(Index* index,float* prior,float* sparse) {
  constexpr int steps=kSignWords/4;
  const int r=blockIdx.x, lane=threadIdx.x%32, count=index->left[r];
  const float threshold=index->threshold[r];
  const auto& q=index->query[r];
  const size_t base=size_t(r)*Index::kVocab;
  for (int j=blockIdx.y*kRabitqThreads+threadIdx.x;j-lane<count;j+=kRestBlocks*kRabitqThreads) {
    const bool live=j<count;
    const int row=index->candidates[base+(live ? j : j-lane)];
    const auto* signs=reinterpret_cast<const U32x4*>(index->rest+size_t(row)*kRestWords);
    U32x4 c[steps];
#pragma unroll
    for (int i=0;i<steps;++i) c[i]=Once(&signs[i]);
    int low=0,high=0;
#pragma unroll
    for (int i=0;i<steps;++i) AddSigns(c[i],q.halves[kPrefixSteps+i],low,high);
    const float f0=Once(&index->prefix_scales[row]), f=Once(&index->scales[row]).x;
    const float first=f0>0 ? sparse[base+row]/f0-q.add[0] : 0;
    const float one=first+q.delta*float(2*(2*high+low)-(q.sum-q.prefix_sum));
    const float bound=f*(one+q.add[1]);
    const bool keep=live && MayReach(bound,threshold);
    if (live) {
      prior[base+row]=Finite(f*one);
      sparse[base+row]=keep ? bound : -INFINITY;
    }
    const uint32_t mask=__ballot(keep);
    if (!mask) continue;
    int at=0;
    if (!lane) at=atomicAdd(&index->count,__popc(mask));
    at=__builtin_amdgcn_readfirstlane(at);
    if (keep) index->list[__builtin_amdgcn_mbcnt_lo(mask,at)]=r*Index::kVocab+row;
  }
}

// Stage 3, a wave for each candidate: the second bits, and then the score of the target for the rows that remain. An
// excluded row leaves an estimate below the threshold in prior, so the draft also sees the winner on top.
template<class Head,class Index>
__global__ void __launch_bounds__(kRabitqThreads) ScreenExact(Head head,const float* x,Index* index,float* prior,float* sparse) {
  constexpr int words=kWords/32;
  const int lane=threadIdx.x%32, count=index->count;
  if (int(blockIdx.x)*kWaves>=count) return;
  head.template Open<kRabitqThreads>();
#pragma unroll 1
  for (int j=blockIdx.x*kWaves+threadIdx.x/32;j<count;j+=kExactBlocks*kWaves) {
    const int id=index->list[j], r=id/Index::kVocab, row=id%Index::kVocab;
    const auto& q=index->query[r];
    const auto* bits=index->rest+size_t(row)*kRestWords+kSignWords;
    int s=0;
#pragma unroll
    for (int w=lane;w<kWords;w+=32) {
      const uint32_t c=Once(&bits[w]);
#pragma unroll
      for (int b=0;b<kPlanes;++b) {
        const int ones=__popc(c&q.planes[w/4][b][w%4])<<b;
        s+=b==kPlanes-1 ? -ones : ones;
      }
    }
    static_assert(words*32==kWords);
    s=2*WaveFold(s,Add{})-q.sum;
    const auto f=Once(&index->scales[row]);
    const float one=f.x>0 ? sparse[id]/f.x-q.add[1] : 0;
    const float two=2*one+q.delta*float(s);
    float v=-INFINITY, rough=f.y*two;
    if (__builtin_amdgcn_readfirstlane(MayReach(f.y*(two+q.add[2]),index->threshold[r])))
      rough=v=head.Score(x+r*kScreenWidth,row);
    if (lane) continue;
    prior[id]=Finite(rough);
    sparse[id]=v;
  }
}

// Stages 2 and 3 for a wide margin, a wave for each row of the head: its two-bit bound, or its exact score where the bound
// reaches the threshold. One pass over the codes in order is cheaper than long lists, and the bounds of all other rows give
// the mass that they can have at most.
template<int Rows> struct BoundRules { BoundRule row[Rows]; };
template<int Rows,class Head,class Index>
__global__ void __launch_bounds__(kRabitqThreads) ScreenBoundKernel(Head head,const float* x,Index* index,float* prior,float* sparse,
                                                                  BoundRules<Rows> rules,int first,unsigned long long* tail,int stride) {
  static_assert(kRestWords==4*32 && kSignWords%4==0);
  const int lane=threadIdx.x%32;
  // Four words for each lane: the signs that stage 1 left out, which count twice, or second bits.
  const bool sign=lane<kSignWords/4;
  const int word=4*lane+(sign ? kPrefixWords : -kSignWords);
  float peak[Rows], threshold[Rows], mass[Rows]={};
#pragma unroll
  for (int r=0;r<Rows;++r) {
    peak[r]=Unkey(index->peak[first+r]);
    threshold[r]=Threshold(peak[r],rules.row[r].margin);
  }
  head.template Open<kRabitqThreads>();
#pragma unroll 1
  for (int row=blockIdx.x*kWaves+threadIdx.x/32;row<Index::kVocab;row+=kBoundBlocks*kWaves) {
    const U32x4 bits=Once(reinterpret_cast<const U32x4*>(index->rest+size_t(row)*kRestWords)+lane);
    const float f0=Once(&index->prefix_scales[row]), f=Once(&index->scales[row]).y;
    unsigned hits=0;
#pragma nounroll
    for (int r=0;r<Rows;++r) {
      const auto& q=index->query[first+r];
      int s=0;
#pragma unroll
      for (int b=0;b<kPlanes;++b) {
        int ones=0;
#pragma unroll
        for (int i=0;i<4;++i) ones+=__popc(bits[i]&q.planes[word/4][b][i]);
        s+=b==kPlanes-1 ? -(ones<<b) : ones<<b;
      }
      s=WaveFold(sign ? 2*s : s,Add{});
      const size_t at=size_t(first+r)*Index::kVocab+row;
      const float one=f0>0 ? sparse[at]/f0-q.add[0] : 0;  // Of the prefix, from the bound of stage 1.
      const float two=2*one+q.delta*float(2*(s+q.prefix_sum)-3*q.sum), bound=f*(two+q.add[2]);
      const bool keep=__builtin_amdgcn_readfirstlane(MayReach(bound,threshold[r]));
      hits|=unsigned(keep)<<r;
      mass[r]+=TailWeight(keep,bound,peak[r],rules.row[r]);
      if (lane || keep) continue;
      prior[at]=Finite(f*two);
      sparse[at]=-INFINITY;
    }
#pragma nounroll
    for (;hits;hits&=hits-1) {  // One copy of the score for all inputs: it needs most of the registers.
      const int r=first+__ffs(hits)-1;
      const float v=head.Score(x+r*kScreenWidth,row);
      if (lane) continue;
      prior[size_t(r)*Index::kVocab+row]=Finite(v);
      sparse[size_t(r)*Index::kVocab+row]=v;
    }
  }
  if (lane) return;
#pragma unroll
  for (int r=0;r<Rows;++r)
    if (rules.row[r].rate>0) atomicAdd(tail+size_t(first+r)*stride,TailUnits(mass[r]));
}

// Stage 1 and the thresholds, for both passes below.
template<class Head,class Index>
inline void Sketch(Head head,Index* index,float* hidden,const float* x,float* prior,float* sparse,int rows) {
  ScreenPrepare<<<rows,kRabitqThreads>>>(x,index,hidden);
  [&]<int... R>(std::integer_sequence<int,R...>) {
    ((rows==R+1 ? ScreenKernel<R+1><<<Index::kBlocks,kRabitqThreads>>>(index,prior,sparse) : void()),...);
  }(std::make_integer_sequence<int,max_rows>());
  ScreenPeak<<<dim3((Index::kPeakShards+kWaves-1)/kWaves,rows),kRabitqThreads>>>(head,x,index);
}

// Project for wide races: sparse and prior get the same kinds of values, with a margin for each row. For a rate above zero,
// tail[row * stride], which must be zero before, gets the sum of TailWeight in units of 2^-32.
template<class Head,class Index>
inline hipError_t ProjectBounded(Head head,Index* index,float* hidden,const float* x,float* prior,float* sparse,int rows,
                                 const BoundRule* rules,unsigned long long* tail,int stride) {
  if (!index || rows<1 || rows>max_rows || !tail) return hipErrorInvalidValue;
  for (int r=0;r<rows;++r) if (!(rules[r].margin<=0) || !(rules[r].rate>=0)) return hipErrorInvalidValue;
  Sketch(head,index,hidden,x,prior,sparse,rows);
  const auto launch=[&]<int Rows>(int first) {
    BoundRules<Rows> part;
    std::copy_n(rules+first,Rows,part.row);
    ScreenBoundKernel<Rows><<<kBoundBlocks,kRabitqThreads>>>(head,x,index,prior,sparse,part,first,tail,stride);
  };
  for (int first=0;first<rows;first+=kBoundRows)
    [&]<int... R>(std::integer_sequence<int,R...>) {
      ((std::min(kBoundRows,rows-first)==R+1 ? launch.template operator()<R+1>(first) : void()),...);
    }(std::make_integer_sequence<int,kBoundRows>());
  return hipGetLastError();
}

// sparse gets the exact score of each row that can come within margin of the maximum, and minus infinity elsewhere. prior
// gets a finite estimate of every score.
template<class Head,class Index>
inline hipError_t Project(Head head,Index* index,float* hidden,const float* x,float* prior,float* sparse,int rows,double margin) {
  if (!index || rows<1 || rows>max_rows || !(margin<=0)) return hipErrorInvalidValue;
  Sketch(head,index,hidden,x,prior,sparse,rows);
  ScreenSelect<<<dim3(rows,Index::kBlocks),kRabitqThreads>>>(index,sparse,margin);
  ScreenRest<<<dim3(rows,kRestBlocks),kRabitqThreads>>>(index,prior,sparse);
  ScreenExact<<<kExactBlocks,kRabitqThreads>>>(head,x,index,prior,sparse);
  return hipGetLastError();
}
#endif
}  // namespace rabitq
}  // namespace crucible::nemochonk::kernels::screen
#undef RABITQ_BOTH
