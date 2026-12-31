#pragma once
#include "model.h"

namespace crucible::nemochonk::gpu {
// Windows always follow request order. The draft grid indexes them by descending
// depth, then the target grid concatenates them in the original order.
struct Window {
  int input[kLookupRows];
  int first=0, count=1, kept=0;
};
using Windows=std::array<Window,kMaxSlots>;

// A teacher pass can reuse the device metadata. Carry the accepted row
// indices and destinations by value, independently of draft grid order.
struct AcceptedRows {
  struct Destination { float* anchor; float* prior; int last; } slot[kMaxSlots];
};

// Exact verification keeps linear windows. Only multi-row windows have
// snapshots. Compact those independently of the request-ordered anchors.
struct AcceptedBatch {
  AcceptedRows rows;
  struct Prefix { float* live; const float* saved; int row; } gdp[kMaxSlots];
  int count=0, restores=0;

  int Append(const Window& w,float* anchor,float* prior,uint8_t* live,const uint8_t* saved) {
    const int last=w.first+w.kept-1;
    rows.slot[count++]={anchor,prior,last};
    if (live && w.count>1)
      gdp[restores++]={reinterpret_cast<float*>(live),reinterpret_cast<const float*>(saved),w.kept-1};
    return last;
  }
};

#ifdef __HIPCC__
// A linear prefix has three consecutive history taps. Tree commits keep
// AcceptPrefix's explicit ancestor slots. One block copies 512 floats.
inline constexpr int kAcceptSpan=512;
static __global__ void AcceptBatch(AcceptedBatch plan,const float* hidden) {
  constexpr int matrix=k::kGdpMatrix, ch=k::kGdpChannels, words=k::kGdpLiveFloats;
  static_assert(kWidth%kAcceptSpan==0 && matrix%kAcceptSpan==0 && ch%kAcceptSpan==0);
  const int at=blockIdx.x*kAcceptSpan, offset=threadIdx.x*4;
  if (at<plan.count*kWidth) {
    const auto dst=plan.rows.slot[at/kWidth];
    const int i=at%kWidth+offset;
    __builtin_memcpy(dst.anchor+i,hidden+dst.last*kWidth+i,4*sizeof(float));
    return;
  }
  const int base=at-plan.count*kWidth, layer=base/words%kGdp;
  const auto dst=plan.gdp[base/(words*kGdp)];
  const int i=base%words+offset;
  const float* src=dst.saved+layer*kSnapshotFloats;
  src+=i<matrix ? dst.row*matrix+i : kLookupRows*matrix+dst.row*ch+(i-matrix);
  __builtin_memcpy(dst.live+layer*words+i,src,4*sizeof(float));
}

inline void PublishExact(const AcceptedBatch& plan,const float* hidden) {
  const int words=plan.count*kWidth+plan.restores*kGdp*k::kGdpLiveFloats;
  AcceptBatch<<<words/kAcceptSpan,kAcceptSpan/4>>>(plan,hidden);
  HIP_OK(hipGetLastError());
}

static __global__ void PublishRows(AcceptedRows plan, const float* hidden, const float* scores) {
  constexpr int span=256*4;
  static_assert(kWidth%span==0 && kVocab%span==0);
  const auto dst=plan.slot[blockIdx.y];
  const int at=blockIdx.x*span+threadIdx.x*4;
  const bool anchor=at<kWidth;
  const int i=anchor ? at : at-kWidth;
  const float* src=anchor ? hidden+size_t(dst.last)*kWidth : scores+size_t(dst.last)*kVocab;
  __builtin_memcpy((anchor ? dst.anchor : dst.prior)+i,src+i,4*sizeof(float));
}

inline void Publish(AcceptedRows plan, const float* hidden, const float* scores, int count) {
  PublishRows<<<dim3((kWidth+kVocab)/1024,count),256>>>(plan,hidden,scores);
  HIP_OK(hipGetLastError());
}

struct Pass {
  AttentionMap attention[kDsa+1];
  k::GdpWindow gdp[kMaxSlots];
  Race races[kBatchRows];
  int positions[kBatchRows], tokens[kBatchRows];
  const float* source[kBatchRows];
  const float* prior[kMaxSlots];
  int sequences=0, count=0;
  bool sampled=false, verify=false;

  void Append(int token, int pos, Race race) {
    Require(count<kBatchRows,"too many decode rows");
    tokens[count]=token;
    positions[count]=pos;
    races[count++]=race;
    sampled|=race.temperature>0;
  }
};

// DevicePass has space for 32 rows at nine attention layers. On C4, send
// just the live inputs in the launch argument and populate the same device
// arrays on the consumer stream. Counts and context stay in the host Pass.
inline constexpr int kMaxC4Rows = 10;
struct DraftMetadata {
  CacheRow cache[kMaxC4Rows];
  Race race[kMaxC4Rows];
  int token[kMaxC4Rows], position[kMaxC4Rows];
  const float *source[kMaxC4Rows], *prior[kMaxC4Rows];
  int count;
};
struct TargetMetadata {
  CacheRow base[4][kDsa];
  k::GdpWindow window[4];
  Race race[4];
  int token[kMaxC4Rows];
};
static_assert(sizeof(DraftMetadata)<=2048 && sizeof(TargetMetadata)<=2048);
static_assert(kMaxSlots>=kMaxC4Rows && kDsa>0 && 4*kDsa<=32);

static __global__ void StageDraft(Pass* dst,DraftMetadata src) {
  const int r=threadIdx.x;
  if (r>=src.count) return;
  dst->attention[kDsa].rows[r]=src.cache[r];
  dst->source[r]=src.source[r];
  dst->prior[r]=src.prior[r];
  dst->races[r]=src.race[r];
  dst->tokens[r]=src.token[r];
  dst->positions[r]=src.position[r];
}

// Each wave expands one window, up to four positions at eight layers.
// Cache::Row varies only in pos, including across physical page boundaries.
static __global__ void StageTarget(Pass* dst,TargetMetadata src) {
  const int t=threadIdx.x, i=t/32, j=t%32/kDsa, l=t%kDsa;
  const auto& w=src.window[i];
  if (!(t%32)) dst->gdp[i]=w;
  if (j>=w.count) return;
  const int r=w.first+j;
  auto c=src.base[i][l];
  c.pos+=j;
  dst->attention[l].rows[r]=c;
  if (!l) {
    dst->races[r]=src.race[i];
    dst->positions[r]=c.pos;
    dst->tokens[r]=src.token[r];
  }
}

inline void StageC4Draft(Pass* dst,const Pass& p) {
  DraftMetadata src{};
  Require(p.count>0 && p.count<=kMaxC4Rows,"invalid C4 draft metadata");
  src.count=p.count;
  for (int r=0;r<p.count;++r) {
    src.cache[r]=p.attention[kDsa].rows[r];
    src.source[r]=p.source[r];
    src.prior[r]=p.prior[r];
    src.race[r]=p.races[r];
    src.token[r]=p.tokens[r];
    src.position[r]=p.positions[r];
  }
  StageDraft<<<1,32>>>(dst,src);
  HIP_OK(hipGetLastError());
}

inline void StageC4Target(Pass* dst,const Pass& p) {
  TargetMetadata src{};
  Require(p.sequences==4 && p.count<=kMaxC4Rows,"invalid C4 target metadata");
  for (int i=0;i<4;++i) {
    const auto& w=p.gdp[i];
    Require(w.count>=1 && w.count<=4 && w.first>=0 && w.first<=p.count-w.count,"invalid C4 window");
    src.window[i]=w;
    src.race[i]=p.races[w.first];
    for (int l=0;l<kDsa;++l) src.base[i][l]=p.attention[l].rows[w.first];
  }
  std::copy_n(p.tokens,p.count,src.token);
  StageTarget<<<1,128>>>(dst,src);
  HIP_OK(hipGetLastError());
}

// The source pointers are to the previous pass. Read the entire batch
// before the next draft step reuses any of those locations.
__global__ void GatherRows(float* out, const float* const* sources, int width) {
  const int i=blockIdx.x*256+threadIdx.x;
  out[blockIdx.y*width+i]=sources[blockIdx.y][i];
}

inline void DraftInputs(const Pass* plan, const uint16_t* embedding,
                        float* tokens, float* hidden, int count) {
  const dim3 grid(kWidth/256,count);
  EmbedRows<<<grid,256>>>(tokens,embedding,plan->tokens,1);
  GatherRows<<<grid,256>>>(hidden,plan->source,kWidth);
  HIP_OK(hipGetLastError());
}

// Use the same four-row Huffman kernel as the exact oracle. Expanding the
// weights into a dense matrix would change the summation order.
inline void ExactHead(Lossless head, const float* h, float* out, int count) {
  for (int i=0;i<count;i+=kMaxVerify)
    HIP_OK(k::huffman::Project(head,h+i*kWidth,out+i*kVocab,std::min(kMaxVerify,count-i),nullptr));
}

// One wave ranks a min-p packet with the same absolute-position noise as RankDraft.
// Only the two proposed ids feed the next layer. Target selection never reads this state.
static __global__ void RankProposal(const Packet* packets,DraftChain* out,Race race,int position,int step) {
  const int lane=threadIdx.x;
  const auto& p=packets[blockIdx.x];
  const int n=min(p.count,Packet::capacity);
  __shared__ double scores[Packet::capacity];
  double peak=-INFINITY;
  for (int i=lane;i<n;i+=32) peak=fmax(peak,double(p.items[i].value));
  for (int d=16;d;d/=2) peak=fmax(peak,__shfl_xor(peak,d,32));
  for (int i=lane;i<n;i+=32) {
    const auto item=p.items[i];
    double score=item.value-peak;
    if (race.temperature>0)
      score=score/race.temperature-log(-log(sampling::KeyedUniform(race.seed,position,item.id)));
    scores[i]=score;
  }
  struct Choice { int id; double value; };
  auto best=[&](int exclude) {
    double high=-INFINITY;
    int id=-1;
    auto add=[&](int j,double v) {
      if (j!=exclude && (v>high || (v==high && j<id))) { high=v; id=j; }
    };
    for (int i=lane;i<n;i+=32) add(p.items[i].id,scores[i]);
    for (int d=16;d;d/=2) {
      const int j=__shfl_xor(id,d,32);
      const double v=__shfl_xor(high,d,32);
      add(j,v);
    }
    return Choice{id,high};
  };
  const auto first=best(-1),second=best(first.id);
  const double beta=fmax(.25,.7-.1*step);
  double mass=0;
  for (int i=lane;i<n;i+=32) mass+=exp(beta*(scores[i]-first.value));
  for (int d=16;d;d/=2) mass+=__shfl_xor(mass,d,32);
  if (!lane) {
    DraftPair pair{};
    if (first.id>=0 && isfinite(first.value) && mass>0) {
      const double side=second.id<0 ? 0. : exp(beta*(second.value-first.value));
      pair={first.id,second.id,float(1./mass),float(side/mass)};
    }
    out->choices[blockIdx.x ? kTreeDepth : step]=pair;
    if (!blockIdx.x) {
      out->next[0]=max(pair.first,0);
      out->next[1]=max(pair.second,0);
    }
  }
}

// A single wave finishes the block argmax, including the runner-up block used by PlanDraft.
// All earlier stages (including the noise for sampled rows) write matching maxima and winner ids.
static __global__ void AdvanceProposal(Pass* p,const float* maxima,const int* ids,DraftStep* out,const float* hidden) {
  const int row=blockIdx.x,lane=threadIdx.x;
  float best=-INFINITY,second=-INFINITY;
  int token=0;
  auto merge=[&](int id,float a,float b) {
    if (a>best || (a==best && id<token)) token=id;
    second=fmaxf(fmaxf(second,b),fminf(best,a));
    best=fmaxf(best,a);
  };
#pragma unroll
  for (int i=lane;i<kCandidates;i+=32) {
    const int at=row*kCandidates+i;
    merge(ids[at],fmaxf(-INFINITY,maxima[at]),-INFINITY);
  }
  for (int d=16;d;d/=2) {
    const int id=__shfl_xor(token,d,32);
    const float a=__shfl_xor(best,d,32),b=__shfl_xor(second,d,32);
    merge(id,a,b);
  }
  if (!lane) {
    out[row]={token,best-second};
    if (!p) return;  // A scalar draft consumes the token field directly.
    p->tokens[row]=token;
    p->source[row]=hidden+row*kWidth;
    ++p->positions[row];
    ++p->attention[kDsa].rows[row].pos;
    if (!row) ++p->attention[kDsa].context;
  }
}

inline void SelectDraft(Scratch* a, const float* logits, int n, const Pass* plan, bool sampled, bool finish,
                        Race race={}, int position=0) {
  const dim3 first(kCandidates,n), last(1,n);
  auto* maxima=a->result.maxima;
  Argmax<false><<<first,256>>>(logits,nullptr,maxima,a->winners);
  if (sampled) {
    Argmax<true><<<last,256>>>(maxima,a->winners,nullptr,a->result.ids);
    if (plan) Argmax<false,false,true,true><<<first,256>>>(logits,a->result.ids,maxima,a->winners,{},0,plan->races,plan->positions);
    else Argmax<false,false,true><<<first,256>>>(logits,a->result.ids,maxima,a->winners,race,position);
  }
  if (finish) Argmax<true><<<last,256>>>(maxima,a->winners,nullptr,a->result.ids);
  HIP_OK(hipGetLastError());
}
#endif
}  // namespace crucible::nemochonk::gpu
