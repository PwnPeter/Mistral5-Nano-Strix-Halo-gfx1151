#include "../../engine/model/nemochonk/gpu_forward.h"
#include "kernel_fixture.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace crucible::nemochonk;
namespace {
void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
struct Vectors {
  float streams[3*kWidth], x[kWidth], out[kWidth], delta[kWidth];
  float router[4*kExperts], bias[kExperts], weights[4*kTop], experts[4*kTop*kLatent];
  uint16_t read[3], write[3], keep[3], gain[kWidth];
  int selected[4*kTop];
};

template<class V> void run(Vectors* a) {
  V::Read(a->x,a->streams,a->read,1,kWidth);
  V::Norm(a->out,a->x,a->gain,nullptr,1,kWidth);
  V::Add(a->delta,a->delta,a->out,kWidth,false);
  V::Write(a->streams,a->delta,a->write,a->keep,1,kWidth);
  V::Activate(a->delta,kWidth,true);
  V::Route(a->selected,a->weights,a->router,a->bias,4);
  V::Mix(a->x,a->experts,a->weights,kLatent,4);
  V::Norm(a->x,a->x,a->gain,nullptr,1,kLatent,true);
}

template<size_t N> void compare(const float (&cpu)[N], const float (&gpu)[N], const char* label) {
  float worst = 0;
  for (size_t i=0; i<N; ++i) {
    float error = std::abs(cpu[i]-gpu[i]);
    if (!(error <= 1.e-5f)) {
      std::fprintf(stderr,"%s[%zu]: CPU=%a, GPU=%a\n",label,i,cpu[i],gpu[i]);
      throw std::runtime_error("NemoChonk vector mismatch");
    }
    worst = std::max(worst,error);
  }
  std::printf("%s max_abs=%.9g\n",label,worst);
}
void CheckRouteWidths() {
  constexpr int rows=4;
  std::vector<float> scores(rows*kExperts),bias(kExperts);
  for (int i=kExperts;i<rows*kExperts;++i) scores[i]=(i*37%73-36)*.03125f;
  bias[511]=1;
  fixture::Buffer<float> logits(scores),offset(bias);
  for (int k : {1,8,10,12,14,16,31,32}) for (bool alpha : {false,true}) {
    const int slots=rows*k;
    std::vector<int> ref(slots);
    std::vector<float> factors(slots);
    CpuOps::Route(ref.data(),factors.data(),scores.data(),bias.data(),rows,{k,alpha});
    fixture::Buffer<int> ids(slots);
    fixture::Buffer<float> weights(slots);
    GpuOps::Route(ids.ptr,weights.ptr,logits.ptr,offset.ptr,rows,{k,alpha});
    check(hipGetLastError());
    if (ids.Get()!=ref) throw std::runtime_error("routed rank or stride mismatch");
    const auto actual=weights.Get();
    for (int i=0;i<slots;++i)
      if (!(std::abs(actual[i]-factors[i])<1e-6f)) throw std::runtime_error("routed weight mismatch");
  }
}

void CheckFusedMixture() {
  // Exercise entire ties, including a smaller ID in a different wave, and
  // nonuniform route weights. Compare the FP32 bits before the up projection.
  constexpr int m=32;
  std::vector<float> scores(m*kExperts),bias(kExperts),input(m*kLatent),output(m*kTop*kLatent);
  for (int i=0;i<m*kExperts;++i) scores[i]=(i/kExperts%3 ? (i*37)%73-36 : 0)*0.03125f;
  for (int i=0;i<m*kLatent;++i) input[i]=(i%127-63)*0.055f;
  for (int i=0;i<m*kTop*kLatent;++i) output[i]=(i%131-65)*0.037f;
  fixture::Buffer<float> logits(scores),offset(bias),x(input),raw(output),prepared(input.size());
  fixture::Buffer<float> weights(m*kTop),w(m*kTop),reference(m*kLatent),actual(m*kLatent);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(kLatent,0x3fc0));
  fixture::Buffer<int> ids(m*kTop),routes(m*kTop);
  GpuOps::Route(ids.ptr,weights.ptr,logits.ptr,offset.ptr,m);
  check(kernels::PrepareInput(x.ptr,prepared.ptr,input.size(),true,nullptr));
  GpuOps::Mix(reference.ptr,raw.ptr,weights.ptr,kLatent,m);
  GpuOps::Norm(reference.ptr,reference.ptr,gain.ptr,nullptr,m,kLatent,true);
  gpu::RouteAndPrepare(routes.ptr,w.ptr,logits.ptr,offset.ptr,x.ptr,m);
  fixture::Buffer<float> shared(output), activated(m*kInner);
  kernels::linear::InputKernel<true><<<m*kInner/256,256>>>(shared.ptr,activated.ptr,m*kInner,true);
  gpu::MixAndNormalize(actual.ptr,raw.ptr,w.ptr,gain.ptr,m,shared.ptr);
  check(hipGetLastError());
  auto ref=activated.Get(), result=shared.Get();
  if (!std::equal(ref.begin(),ref.end(),result.begin())) throw std::runtime_error("shared W2 input differs");
  if (ids.Get()!=routes.Get() || weights.Get()!=w.Get() || prepared.Get()!=x.Get() || reference.Get()!=actual.Get())
    throw std::runtime_error("fused expert preparation or reduction differs");
}

void CheckWideDecode() {
  // Use different streams, nontrivial retention and uneven MX groups. Both
  // the unquantized indexer input and the MX projection input must survive.
  constexpr int m=4, n=m*kWidth;
  std::vector<float> values(n*3), mid(m*kTop*kInner);
  for (int i=0;i<n*3;++i) values[i]=(i%103-51)*0.0137f;
  for (size_t i=0;i<mid.size();++i) mid[i]=(int(i%137)-68)*0.0271f;
  fixture::Buffer<float> ref(values),streams(values),update(values),extra(values),input(mid),expected(mid.size());
  fixture::Buffer<float> x(n),shortcut(n),prepared(n),y(n),second(n),packed(n);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(kWidth,0x3fc0));
  kernels::WideFactors factors{{{.25f,.5f,.75f},{.125f,.25f,.5f},{1.f,.75f,.25f},{.95f,.99f,.91f}}};
  kernels::WideWrite w{update.ptr,extra.ptr,nullptr,nullptr};
  check(kernels::ApplyWide(nullptr,m,ref.ptr,{nullptr,gain.ptr,x.ptr},{nullptr,gain.ptr,shortcut.ptr},w,factors));
  check(kernels::PrepareInput(x.ptr,prepared.ptr,n,true,nullptr));
  check(kernels::PrepareInput(input.ptr,expected.ptr,mid.size(),true,nullptr));
  gpu::WideDecode(streams.ptr,{nullptr,gain.ptr,y.ptr},{nullptr,gain.ptr,second.ptr},w,factors,packed.ptr,input.ptr,m);
  if (streams.Get()!=ref.Get() || x.Get()!=y.Get() || shortcut.Get()!=second.Get() ||
      packed.Get()!=prepared.Get() || input.Get()!=expected.Get())
    throw std::runtime_error("decode wide, shortcut or MX rounding differs");
}

// Exercise boundaries between projection grids. Include a 768-wide Q8
// input with a partial wave and both the panel and plain Q8 layouts.
struct DecodeProbe {
  fixture::Buffer<uint8_t> codes;
  fixture::Buffer<uint16_t> scales;
  fixture::Buffer<float> expected,actual;
  kernels::g64::Matrix w;
  DecodeProbe(int n,int k,int bits,bool panel=false) :
      codes(Codes(n*k*bits/8)), scales(std::vector<uint16_t>(n*k/(bits==8 ? 64 : 32),0x3a80)),
      expected(n*16),actual(n*16),w{codes.ptr,scales.ptr,n,k,panel,bits} {}
  static std::vector<uint8_t> Codes(int size) {
    std::vector<uint8_t> data(size);
    for (int i=0;i<size;++i) data[i]=uint8_t((i%1237)*47+(i/173)%229);
    return data;
  }
  gpu::Projection Target() { return {w,actual.ptr}; }
  void Clear() { check(hipMemsetAsync(actual.ptr,0,actual.n*sizeof(float),0)); }
  template<bool Round> void Compare(const float* x,int rows) {
    check(kernels::g64::Project<Round>(w,x,expected.ptr,rows,false,true));
    auto ref=expected.Get(), result=actual.Get();
    if (std::memcmp(ref.data(),result.data(),rows*w.n*sizeof(float)))
      throw std::runtime_error("decode projection grid differs");
  }
};

const float* PackWideInput(fixture::Buffer<float>& work,const float* x,int count,int m) {
  if (m<=6) return x;
  kernels::g64::PackDecode<<<(count+2047)/2048,256>>>(x,reinterpret_cast<uint32_t*>(work.ptr),count);
  check(hipGetLastError());
  return work.ptr;
}

__global__ void RunGdpExtras(gpu::GdpExtras extras) {
  extras(blockIdx.x * kernels::linear::kWaves + threadIdx.x / 32);
}

void CheckDecodeGrids() {
  std::vector<float> input(16*4096);
  for (size_t i=0;i<input.size();++i) input[i]=RoundBf((int(i%1031)-515)*0.0017f);
  fixture::Buffer<float> src(input),work(input.size());
  DecodeProbe q(384,kWidth,4), logits(96,kWidth,8), gate(kExperts,kWidth,8,true), down(kLatent,kWidth,8,true);
  DecodeProbe dsa_q(384,kWidth,6), dsa_k(256,kWidth,6), dsa_v(256,kWidth,6), dsa_ik(128,kWidth,8,true);
  DecodeProbe mtp_k(256,kWidth,4), mtp_v(256,kWidth,4), mtp_ik(128,kWidth,4), mtp_down(kLatent,kWidth,4);
  DecodeProbe shared(384,kInner,5), up(384,kLatent,8);
  for (int m=1;m<=16;++m) {
    const float *x=src.ptr, *shortcut=src.ptr+128;
    auto* packed=PackWideInput(work,x,m*4096,m);
    gpu::InputGrid gdp_grid{packed,x,shortcut,q.Target(),{},{},logits.Target(),gate.Target(),down.Target()};
    q.Clear(); logits.Clear(); gate.Clear(); down.Clear();
    gpu::ProjectInput<4,8>(gdp_grid,m);
    q.Compare<true>(x,m);
    logits.Compare<true>(x,m);
    gate.Compare<false>(shortcut,m);
    down.Compare<false>(shortcut,m);
    if (m==1) {
      logits.Clear(); gate.Clear(); down.Clear();
      gpu::GdpExtras extras{gdp_grid};
      RunGdpExtras<<<extras.Waves()/kernels::linear::kWaves,kernels::linear::kNemoThreads>>>(extras);
      check(hipGetLastError());
      logits.Compare<true>(x,1);
      gate.Compare<false>(shortcut,1);
      down.Compare<false>(shortcut,1);
    }
    dsa_q.Clear(); dsa_k.Clear(); dsa_v.Clear(); dsa_ik.Clear(); gate.Clear(); down.Clear();
    gpu::ProjectInput<6,8>({x,x,shortcut,dsa_q.Target(),dsa_k.Target(),dsa_v.Target(),
                            dsa_ik.Target(),gate.Target(),down.Target()},m);
    dsa_q.Compare<true>(x,m);
    dsa_k.Compare<true>(x,m);
    dsa_v.Compare<true>(x,m);
    dsa_ik.Compare<true>(x,m);
    gate.Compare<false>(shortcut,m);
    down.Compare<false>(shortcut,m);
    q.Clear(); mtp_k.Clear(); mtp_v.Clear(); mtp_ik.Clear(); gate.Clear(); mtp_down.Clear();
    gpu::ProjectInput<4,4>({x,x,shortcut,q.Target(),mtp_k.Target(),mtp_v.Target(),
                            mtp_ik.Target(),gate.Target(),mtp_down.Target()},m);
    q.Compare<true>(x,m);
    mtp_k.Compare<true>(x,m);
    mtp_v.Compare<true>(x,m);
    mtp_ik.Compare<true>(x,m);
    gate.Compare<false>(shortcut,m);
    mtp_down.Compare<false>(shortcut,m);
    gpu::ProjectPair<5>(packed,shared.Target(),shortcut,up.Target(),m);
    shared.Compare<true>(x,m);
    up.Compare<true>(shortcut,m);
  }
}

void CheckOutputWide() {
  std::vector<float> input(16*kWidth*3);
  for (size_t i=0;i<input.size();++i) input[i]=RoundBf((int(i%229)-114)*0.0071f);
  fixture::Buffer<float> work(input.size());
  fixture::Buffer<float> ref(input),streams(input),src(input),first(input),second(input),a(input),b(input);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(kWidth,0x3fc0));
  fixture::Buffer<unsigned> done(std::vector<unsigned>{0});
  DecodeProbe shared(kWidth,kInner,5), up(kWidth,kLatent,8);
  kernels::WideFactors factors{{{.25f,.5f,.75f},{.125f,.25f,.5f},{1.f,.75f,.25f},{.95f,.99f,.91f}}};
  kernels::WideWrite w{shared.actual.ptr,up.actual.ptr,nullptr,nullptr};
  for (int i=0;i<16;++i) {
    const int m=i+1;
    auto* x=src.ptr+i*32;
    auto* packed=PackWideInput(work,x,m*kInner,m);
    gpu::ProjectPair<5>(packed,shared.Target(),x+128,up.Target(),m);
    check(kernels::ApplyWide(nullptr,m,ref.ptr,{nullptr,gain.ptr,first.ptr},{nullptr,gain.ptr,second.ptr},w,factors));
    check(hipMemsetAsync(shared.actual.ptr,0,shared.actual.n*sizeof(float),0));
    check(hipMemsetAsync(up.actual.ptr,0,up.actual.n*sizeof(float),0));
    gpu::ProjectWide(packed,shared.Target(),x+128,up.Target(),m,
        {streams.ptr,{nullptr,gain.ptr,a.ptr},{nullptr,gain.ptr,b.ptr},factors,done.ptr});
    if (streams.Get()!=ref.Get() || a.Get()!=first.Get() || b.Get()!=second.Get() || done.Get()[0])
      throw std::runtime_error("last-block wide residual differs");
  }
}

void CheckDenseFinish() {
  std::vector<float> input(16*kDenseWidth);
  for (size_t i=0;i<input.size();++i) input[i]=RoundBf((int(i%137)-68)*0.0071f);
  fixture::Buffer<float> work(input.size());
  fixture::Buffer<float> ref(input),streams(input),src(input),first(input),second(input),a(input),b(input);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(kWidth,0x3fc0));
  fixture::Buffer<unsigned> done(std::vector<unsigned>{0});
  DecodeProbe dense(kWidth,kDenseWidth,5);
  kernels::WideFactors factors{{{.25f,.5f,.75f},{.125f,.25f,.5f},{1.f,.75f,.25f},{.95f,.99f,.91f}}};
  for (int m:{1,4,2,3,5,8,16,9,1}) {
    check(kernels::g64::Project<true>(dense.w,src.ptr,dense.expected.ptr,m,false,true));
    const kernels::WideWrite w{dense.expected.ptr,nullptr,nullptr,nullptr};
    check(kernels::ApplyWide(nullptr,m,ref.ptr,{nullptr,gain.ptr,first.ptr},{nullptr,gain.ptr,second.ptr},w,factors));
    gpu::ProjectWide<false>(PackWideInput(work,src.ptr,m*kDenseWidth,m),dense.Target(),nullptr,{},m,
        {streams.ptr,{nullptr,gain.ptr,a.ptr},{nullptr,gain.ptr,b.ptr},factors,done.ptr});
    if (streams.Get()!=ref.Get() || a.Get()!=first.Get() || b.Get()!=second.Get() || done.Get()[0])
      throw std::runtime_error("last-block dense residual differs");
  }
}

void CheckDenseAndEmbed() {
  constexpr int rows=16, n=rows*kWidth;
  std::vector<float> input(n);
  std::vector<uint16_t> embed(n);
  for (int i=0;i<n;++i) embed[i]=kernels::format::Bfloat(input[i]=(i%103-51)*0.015f);
  fixture::Buffer<float> ref(3*n),streams(3*n),x(input),first(n),actual(n),weights(std::vector<float>{1.f,-.25f,.75f});
  fixture::Buffer<uint16_t> e(embed),gain(std::vector<uint16_t>(kWidth,0x3fc0));
  fixture::Buffer<int> ids(std::vector<int>{2,1,3,0,4,5,4,2,8,9,3,15,14,11,10,7});
  gpu::EmbedRows<<<dim3(kWidth/256,rows),256>>>(ref.ptr,e.ptr,ids.ptr,3);
  check(kernels::LaunchWideResidual(nullptr,rows,ref.ptr,{weights.ptr,gain.ptr,first.ptr},{},{},true));
  gpu::EmbedWide<<<rows,256>>>(streams.ptr,e.ptr,ids.ptr,{weights.ptr,gain.ptr,actual.ptr});
  if (streams.Get()!=ref.Get() || actual.Get()!=first.Get()) throw std::runtime_error("embedding RMS differs");
  DecodeProbe dense(kDenseWidth,kWidth,5);
  fixture::Buffer<float> work(rows*kDenseWidth);
  for (int m=1;m<=rows;++m) {
    check(kernels::g64::Project<true>(dense.w,x.ptr,dense.expected.ptr,m,false,true));
    kernels::linear::InputKernel<true><<<m*kDenseWidth/256,256>>>(dense.expected.ptr,dense.expected.ptr,m*kDenseWidth,true);
    gpu::DenseInput(dense.w,x.ptr,dense.actual.ptr,m);
    PackWideInput(work,dense.expected.ptr,m*kDenseWidth,m);
    auto a=dense.actual.Get(),b=m>6 ? work.Get() : dense.expected.Get();
    if (std::memcmp(a.data(),b.data(),m*kDenseWidth*(m>6 ? sizeof(uint16_t) : sizeof(float))))
      throw std::runtime_error("dense W1 pack differs");
  }
}

void CheckDraftNorm() {
  constexpr int m=4, n=m*kWidth;
  std::vector<float> x(n);
  std::vector<uint16_t> bits(n);
  for (int i=0;i<n;++i) bits[i]=kernels::format::Bfloat(x[i]=(i%251-125)*0.029f);
  fixture::Buffer<float> row(x),update(x),routed(x),mix(n),ref(n),expected(n),dst(n),hidden(n),embed(n);
  fixture::Buffer<uint16_t> e(bits),gain(std::vector<uint16_t>(kWidth,0x3fb0));
  fixture::Buffer<float> packed(2*n),pair(2*n);
  fixture::Buffer<int> ids(std::vector<int>{2,1,3,0});
  gpu::DraftInput<<<dim3(m,2),256>>>({e.ptr,ids.ptr,nullptr,row.ptr,nullptr},gain.ptr,gain.ptr,packed.ptr);
  gpu::EmbedRows<<<dim3(kWidth/256,m),256>>>(embed.ptr,e.ptr,ids.ptr,1);
  GpuOps::Norm(hidden.ptr,row.ptr,gain.ptr,nullptr,m,kWidth,true);
  GpuOps::Norm(embed.ptr,embed.ptr,gain.ptr,nullptr,m,kWidth,true);
  gpu::Concat<<<dim3(kWidth/256,m),256>>>(pair.ptr,embed.ptr,hidden.ptr);
  check(kernels::PrepareInput(pair.ptr,pair.ptr,2*n,true,nullptr));
  if (pair.Get()!=packed.Get()) throw std::runtime_error("draft input norm or concatenation differs");
  // Chunk continuation reads the predecessor before hidden[0..m-2].
  gpu::DraftInput<<<dim3(m,2),256>>>({e.ptr,ids.ptr,nullptr,row.ptr,row.ptr+(m-1)*kWidth},
                                     gain.ptr,gain.ptr,packed.ptr);
  auto shifted=x;
  std::rotate(shifted.begin(),shifted.end()-kWidth,shifted.end());
  fixture::Buffer<float> predecessors(shifted);
  GpuOps::Norm(hidden.ptr,predecessors.ptr,gain.ptr,nullptr,m,kWidth,true);
  gpu::Concat<<<dim3(kWidth/256,m),256>>>(pair.ptr,embed.ptr,hidden.ptr);
  check(kernels::PrepareInput(pair.ptr,pair.ptr,2*n,true,nullptr));
  if (pair.Get()!=packed.Get() || row.Get()!=x)
    throw std::runtime_error("draft teacher predecessor differs or source overwritten");
  for (bool final:{false,true}) {
    if (final) GpuOps::Add(mix.ptr,update.ptr,routed.ptr,n,true);
    GpuOps::Add(ref.ptr,row.ptr,final ? mix.ptr : update.ptr,n,false);
    GpuOps::Norm(expected.ptr,ref.ptr,gain.ptr,nullptr,m,kWidth,true);
    if (!final) {
      GpuOps::Round(ref.ptr,n);
      check(kernels::PrepareInput(expected.ptr,expected.ptr,n,true,nullptr));
    }
    gpu::DraftResidual(row.ptr,update.ptr,final ? routed.ptr : nullptr,gain.ptr,dst.ptr,nullptr,m);
    if (expected.Get()!=dst.Get() || (!final && ref.Get()!=row.Get()))
      throw std::runtime_error("draft residual or RMS order differs");
  }
}

void CheckWinners() {
  fixture::Buffer<gpu::Scratch> scratch(1);
  std::vector<float> scores(kVocab,-10.f);
  for (int id : {kVocab-1, 131071, 65536, 4095, 255, 31, 0}) {
    scores[id] = -2;
    fixture::Buffer<float> logits(scores);
    if (gpu::Winner(scratch.ptr,logits.ptr)!=id) throw std::runtime_error("draft argmax tie order");
  }
  // An invalid uncommitted row must not affect an earlier valid winner.
  scores.resize(4*kVocab,-INFINITY);
  scores[kVocab+37]=1;
  scores[kVocab+91]=1;
  scores[2*kVocab+19]=NAN;
  scores[2*kVocab+20]=2;
  scores[3*kVocab]=INFINITY;
  fixture::Buffer<float> logits(scores);
  std::array<int,4> ids;
  gpu::SelectTarget(scratch.ptr,logits.ptr,4,ids.data());
  if (ids!=std::array<int,4>{0,37,-1,-1}) throw std::runtime_error("target argmax row or tie order");
  std::array<Packet,4> packets;
  gpu::SelectTarget(scratch.ptr,logits.ptr,4,ids.data(),packets.data(),{1,-8,1257});
  // Row zero includes all ties at the threshold. Overflow and invalid rows
  // must trigger a full draw instead of sampling a truncated packet.
  if (packets[0].count!=kVocab || packets[1].count!=2 || packets[2].count || packets[3].count)
    throw std::runtime_error("invalid min-p packet");
  // In a mixed batch, the winners of the greedy rows arrive in the same transfer.
  fixture::Buffer<Race> races(std::vector<Race>{{},{1,-8,1257},{},{}});
  gpu::TargetWinners(scratch.ptr,logits.ptr,4);
  gpu::Gather<true><<<dim3(gpu::kCandidates,4),256>>>(logits.ptr,scratch.ptr->result.ids,scratch.ptr->packets,0,races.ptr);
  Buffer::Fetch(packets.data(),scratch.ptr->packets,sizeof(packets));
  for (int row : {0,2,3}) if (packets[row].count || packets[row].items[0].id!=ids[row])
    throw std::runtime_error("greedy winner is missing from the packets");
  if (packets[1].count!=2 || packets[1].items[0].id+packets[1].items[1].id!=37+91)
    throw std::runtime_error("a greedy row changed the min-p packet");
  for (int pos=1;pos<=64;++pos) {
    gpu::Select(scratch.ptr,logits.ptr+kVocab,scratch.ptr->tokens,{1,-8,1257},pos);
    int picked;
    Buffer::Fetch(&picked,scratch.ptr->tokens,sizeof(picked));
    auto noise = [&](int id) { return crucible::sampling::KeyedUniform(1257,pos,id); };
    if (picked!=(noise(37)>noise(91) ? 37 : 91)) throw std::runtime_error("wrong keyed draft");
  }
}

struct OwnedCache : gpu::Cache {
  void Allocate(int rows, bool draft) {
    const int pages = (rows + 2 + 63) / 64;
    const size_t row_bytes = draft ? sizeof(kernels::DsaDraftRow) : sizeof(kernels::DsaKvRow);
    rows_buf_ = std::make_unique<fixture::Buffer<uint8_t>>(size_t(pages) * 64 * row_bytes);
    pages_buf_ = std::make_unique<fixture::Buffer<kernels::DsaIndexPage>>(size_t(pages));
    host_ids_.resize(size_t(pages));
    for (int i = 0; i < pages; ++i) host_ids_[size_t(i)] = i;
    dev_ids_ = std::make_unique<fixture::Buffer<int32_t>>(host_ids_);
    Bind(rows_buf_->ptr, pages_buf_->ptr, dev_ids_->ptr, &host_ids_);
  }
  std::unique_ptr<fixture::Buffer<uint8_t>> rows_buf_;
  std::unique_ptr<fixture::Buffer<kernels::DsaIndexPage>> pages_buf_;
  std::vector<int32_t> host_ids_;
  std::unique_ptr<fixture::Buffer<int32_t>> dev_ids_;
};

void CheckRaggedAttention() {
  // Two disjoint sequences cross the sparse cutoff in different passes.
  // With all index scores tied, the earliest 2048 values must win.
  constexpr int count=6, prefix=kernels::kDsaTopK;
  OwnedCache slots[2];
  fixture::Buffer<gpu::AttentionScratch> scratch(1);
  fixture::Buffer<float> zero(std::vector<float>(prefix*256)), out(count*4096);
  std::vector<float> values(count*256);
  for (int i=0;i<count;++i) std::fill_n(values.data()+i*256,256,float(i+1));
  fixture::Buffer<float> input(values), past(std::vector<float>(prefix*256,16.f));
  for (bool sparse : {false,true}) {
    const int pos=sparse ? prefix : 1;
    const int split=4;
    if (!sparse) for (auto& slot:slots) slot.Allocate(prefix+count,true);
    slots[0].StoreDraft(zero.ptr,past.ptr,zero.ptr,0,pos);
    gpu::AttentionMap map{};
    for (int r=0;r<count;++r) map.Add(slots[r>=split],r<split ? pos+r : r-split);
    gpu::AttendBatch(map,scratch.ptr,zero.ptr,zero.ptr,input.ptr,zero.ptr,zero.ptr,zero.ptr,out.ptr,true);
    auto y=out.Get();
    for (int r=0;r<count;++r) {
      float mean = r>=split ? (r+6)*.5f : sparse ? 16.f : (16.f+(r+1)*(r+2)*.5f)/(r+2);
      for (int j=0;j<4096;++j)
        if (!(std::abs(y[r*4096+j]-mean)<1e-5f)) throw std::runtime_error("cross-slot attention");
    }
  }
}

// Consecutive rows across different mappings must remain independent.
// Cover a ragged 3+1+2+2 pass, including a sibling on a new page.
void CheckIndexRuns() {
  using namespace kernels;
  constexpr int context=100003, pages=(context+63)/64, n=8;
  std::vector<DsaIndexPage> keys(pages);
  std::vector<DsaIndexQuery> q(gpu::kFusedRows);
  unsigned seed=471;
  auto byte=[&] {
    seed=1664525u*seed+1013904223u;
    return uint8_t((seed>>24)&0xfeu);
  };
  for (auto& pg:keys) {
    for (auto& row:pg.k) for (auto& v:row) v=byte();
    for (auto& scale:pg.scale) scale=std::ldexp(1.f,int(byte()%7)-12);
  }
  for (auto& query:q) {
    for (auto& row:query.q) for (auto& v:row) v=byte();
    for (auto& w:query.weight) w=(int(byte())-128)*0x1p-22f;
  }
  fixture::Buffer<DsaIndexPage> storage(keys);
  fixture::Buffer<DsaIndexQuery> queries(q);
  std::vector<int32_t> map(4*pages);
  for (int i=0;i<4*pages;++i) map[i]=(i%pages+17*(i/pages))%pages;
  fixture::Buffer<int32_t> ids(map);
  const int slot[]={0,0,0,1,2,2,3,3};
  const int pos[]={65535,65536,65537,65538,65539,65540,100001,100002};
  std::vector<gpu::CacheRow> rows(n);
  for (int i=0;i<n;++i) rows[i]={nullptr,storage.ptr,nullptr,nullptr,ids.ptr+slot[i]*pages,pos[i]};
  fixture::Buffer<gpu::CacheRow> device(rows);
  gpu::AttentionView view{device.ptr,context};
  gpu::IndexRuns plan{view,{}};
  if (plan.Group(rows.data(),n)!=(wave12::multi_index ? 4 : 5)) throw std::runtime_error("cross-slot index grouping");
  if constexpr (wave12::multi_index) {
    if (plan.runs[0]!=64 || plan.runs[1]!=3 || plan.runs[2]!=36 || plan.runs[3]!=38)
      throw std::runtime_error("ragged index descriptor");
    std::array<gpu::CacheRow,gpu::kBatchRows> same{};
    for (int i=0;i<gpu::kBatchRows;++i) same[i].pos=i;
    if (plan.Group(same.data(),gpu::kBatchRows)!=8 || plan.runs[7]!=124)
      throw std::runtime_error("quad run tail");
    same[2].pages=storage.ptr;
    same[4].page_ids=ids.ptr;
    if (plan.Group(same.data(),6)!=5) throw std::runtime_error("index run crossed a mapping");
    gpu::IndexPairs one{};
    for (int width=1;width<=kLookupRows;++width)
      if (one.Group(width)!=1 || one.runs[0]!=(width-1)*32) throw std::runtime_error("single-slot run");
  }
  fixture::Buffer<float> want(n*context),got(n*context+16);
  check(hipMemset(got.ptr,0xa5,got.n*sizeof(float)));
  if constexpr (wave16::fast_index_100k)
    dsa_detail::index_scores_f16<6,gpu::AttentionView><<<dim3(pages,n),128>>>(queries.ptr,nullptr,want.ptr,view);
  else
    dsa_detail::index_scores<6,gpu::AttentionView><<<dim3(pages,n),128>>>(queries.ptr,nullptr,want.ptr,view);
  gpu::ScoreBatch<false>(queries.ptr,got.ptr,view,rows.data(),n);
  check(hipGetLastError());
  const auto a=want.Get(),b=got.Get();
  for (int i=0;i<n;++i)
    if (std::memcmp(a.data()+i*context,b.data()+i*context,(pos[i]+1)*sizeof(float)))
      throw std::runtime_error("paired index scores differ");
  for (size_t i=a.size();i<b.size();++i)
    if (std::bit_cast<unsigned>(b[i])!=0xa5a5a5a5u) throw std::runtime_error("paired index overrun");
  if constexpr (wave16::fast_index_100k) {
    // Two runs share one dispatch. The second crosses a page boundary.
    for (int width : {9,15,16}) {
      constexpr int end=130;
      const DsaBatch batch{width,end,end-width,ids.ptr};
      gpu::IndexPairs runs{batch,{},{}};
      const int groups=runs.Group(width);
      fixture::Buffer<float> separate(width*end), together(width*end);
      check((launch_dsa_index_scores_f16<6,false>(queries.ptr,storage.ptr,separate.ptr,batch,nullptr)));
      dsa_detail::index_scores_f16<6,gpu::IndexPairs><<<dim3((end+63)/64,groups),128>>>(
          queries.ptr,storage.ptr,together.ptr,runs);
      check(hipGetLastError());
      if (std::memcmp(separate.Get().data(),together.Get().data(),width*end*sizeof(float)))
        throw std::runtime_error("wide index run scores differ");
    }
    // Also verify FP16 fdot2 accuracy against exact int64_t reference and DraftPairs n=2 bit parity.
    fixture::Buffer<float> ref64(n*context);
    dsa_detail::index_scores<6,gpu::AttentionView><<<dim3(pages,n),128>>>(queries.ptr,nullptr,ref64.ptr,view);
    check(hipGetLastError());
    const auto exact=ref64.Get();
    for (int i=0;i<n;++i) {
      float peak=1e-6f;
      for (int p=0;p<=pos[i];++p) peak=std::max(peak,std::abs(exact[size_t(i)*context+p]));
      for (int p=0;p<=pos[i];++p) {
        const float err=std::abs(b[size_t(i)*context+p]-exact[size_t(i)*context+p]);
        if (!(err/peak<1e-5f)) throw std::runtime_error("fdot2 index accuracy exceeded 1e-5 relative");
      }
    }
    const DsaBatch db{2,context,context-2,ids.ptr,nullptr,nullptr};
    fixture::Buffer<float> draft_single(2*context), draft_paired(2*context);
    check((launch_dsa_index_scores_f16<6,true>(queries.ptr,storage.ptr,draft_single.ptr,db,nullptr)));
    gpu::DraftPairs dp{db,{uint8_t(1u<<5)}};
    dsa_detail::index_scores_f16<6,gpu::DraftPairs,true><<<dim3(pages,1),128>>>(queries.ptr,storage.ptr,draft_paired.ptr,dp);
    check(hipGetLastError());
    const auto ds=draft_single.Get(), dpv=draft_paired.Get();
    if (std::memcmp(ds.data(),dpv.data(),ds.size()*sizeof(float)))
      throw std::runtime_error("DraftPairs n=2 scores differ from single draft fdot2");
  }
  std::puts("paired DSA 100003 context 3+1+2+2 scores bit-identical");
}

void CheckQueue(const fixture::Buffer<kernels::Tile>& tiles,const fixture::Buffer<int>& perm,
                const fixture::Buffer<int>& ids,const fixture::Buffer<int>& ordinal,int slots) {
  if (!wave11::attention_queue)
    check(kernels::GroupRoutes<true>(ids.ptr,slots,tiles.ptr,perm.ptr,ordinal.ptr,nullptr));
  const auto grouped=tiles.Get();
  const auto order=perm.Get(), routed=ids.Get();
  if (unsigned(grouped.back().count)!=0xa5a5a5a5u || unsigned(order.back())!=0xa5a5a5a5u)
    throw std::runtime_error("attention queue overrun");
  std::vector<int> seen(slots);
  for (int j=0;j<slots;++j) {
    const auto tile=grouped[j];
    if (!tile.count) continue;
    if (tile.first<0 || tile.count<0 || tile.first>slots-tile.count || tile.span!=tile.count)
      throw std::runtime_error("invalid attention route descriptor");
    for (int i=0;i<tile.count;++i) {
      const int id=order[tile.first+i];
      if (unsigned(id)>=unsigned(slots) || seen[id]++ || routed[id]!=tile.expert)
        throw std::runtime_error("incorrect attention route permutation");
    }
  }
  if (std::count(seen.begin(),seen.end(),1)!=slots) throw std::runtime_error("missing attention route");
}

void CheckIndexedBatch(bool single=false,int m=3,int pos=16383,TreeFork fork={}) {
  // Force a new page in the middle of a pair, and exercise a single
  // query on the tail. Compare the fused grid to three separate launches.
  std::vector<float> x(m*4096);
  for (int i=0;i<m*4096;++i) x[i]=(i%127+1)*0.01953f;
  fixture::Buffer<float> in(x),down(x),ref_down(x),ref(m*4096),out(m*4096);
  fixture::Buffer<float> bias(std::vector<float>(kExperts,0.f));
  fixture::Buffer<int> ids(m*kTop),ref_ids(m*kTop);
  fixture::Buffer<float> weights(m*kTop),ref_weights(m*kTop);
  fixture::Buffer<gpu::AttentionScratch> scratch(1);
  std::vector<uint8_t> image;
  for (bool combined : {false,true}) {
    OwnedCache cache;
    cache.Allocate(pos+m,false);
    check(hipMemset(cache.rows_buf_->ptr,0,cache.rows_buf_->n));
    check(hipMemset(cache.pages_buf_->ptr,0,cache.pages_buf_->n*sizeof(kernels::DsaIndexPage)));
    gpu::AttentionMap map{};
    for (int r=0;r<m;++r) map.Add(cache,pos+r);
    auto* a=scratch.ptr;
    check(hipMemset(a->queries,0,m*sizeof(kernels::DsaIndexQuery)));
    if (!combined) {
      gpu::RouteAndPrepare(ref_ids.ptr,ref_weights.ptr,in.ptr,bias.ptr,ref_down.ptr,m);
      if (single) cache.Attend(a,in.ptr,in.ptr,in.ptr,in.ptr,in.ptr,in.ptr,ref.ptr,pos,m,false,false,false,nullptr,fork);
      else gpu::AttendBatch(map,a,in.ptr,in.ptr,in.ptr,in.ptr,in.ptr,in.ptr,ref.ptr,false);
      check(kernels::PrepareInput(ref.ptr,ref.ptr,m*4096,true,nullptr));
    } else {
      if (!single) Buffer::Upload(a->batch,map.rows,m*sizeof(gpu::CacheRow));
      gpu::Routing route{{ids.ptr,weights.ptr,in.ptr,bias.ptr},down.ptr};
      const gpu::CacheRows source{cache.Row(pos),single ? nullptr : a->batch};
      gpu::PackIndexedRoute<gpu::Routing><<<2*m,kExperts>>>(source,in.ptr,in.ptr,in.ptr,
                                                          in.ptr,in.ptr,a->queries,m,route);
      check(hipGetLastError());
      const int slots=m*kTop;
      fixture::Buffer<kernels::Tile> tiles(slots+1);
      fixture::Buffer<int> perm(slots+1),ordinal(slots);
      check(hipMemset(tiles.ptr,0xa5,tiles.n*sizeof(kernels::Tile)));
      check(hipMemset(perm.ptr,0xa5,perm.n*sizeof(int)));
      const gpu::AttentionQueue queue{ids.ptr,tiles.ptr,perm.ptr,ordinal.ptr,slots};
      if (single) gpu::AttendIndexed(a,source.first,in.ptr,out.ptr,m,fork,queue);
      else gpu::AttendBatch<gpu::PrepareMx>(map,a,in.ptr,in.ptr,in.ptr,in.ptr,in.ptr,in.ptr,out.ptr,false,a->batch,queue);
      CheckQueue(tiles,perm,ids,ordinal,slots);
    }
    auto bytes=cache.rows_buf_->Get();
    const auto offset=bytes.size(),pages=cache.pages_buf_->n*sizeof(kernels::DsaIndexPage);
    bytes.resize(offset+pages+m*sizeof(kernels::DsaIndexQuery));
    Buffer::Fetch(bytes.data()+offset,cache.pages_buf_->ptr,pages);
    Buffer::Fetch(bytes.data()+offset+pages,a->queries,m*sizeof(kernels::DsaIndexQuery));
    const auto at=bytes.size(),ids_bytes=size_t(m)*kernels::kDsaTopK*sizeof(int);
    bytes.resize(at+ids_bytes);
    Buffer::Fetch(bytes.data()+at,a->ids,ids_bytes);
    if (!combined) image=std::move(bytes);
    else if (bytes!=image) throw std::runtime_error("fused index cache or query differs");
  }
  auto same=[](const auto& a,const auto& b) {
    return a.size()==b.size() && !std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0]));
  };
  if (!same(ref.Get(),out.Get()) || !same(ref_down.Get(),down.Get()) ||
      !same(ref_weights.Get(),weights.Get()) || ref_ids.Get()!=ids.Get())
    throw std::runtime_error("fused indexed attention or routing differs");
  std::printf("fused route, index pack, selected IDs and prepared MQA merge bit-identical, C1=%d pos=%d rows=%d tree=%d\n",
              int(single),pos,m,int(fork.Branched()));
}

void CheckShortAttention() {
  constexpr int m=4, n=m*4096;
  std::vector<float> x(n);
  for (int i=0;i<n;++i) x[i]=(i%131-65)*0.01371f;
  fixture::Buffer<float> in(x),ik(m*128),ref(n),out(n);
  fixture::Buffer<uint16_t> gain(std::vector<uint16_t>(128,0x3f90)),bias(std::vector<uint16_t>(128,0x3d80));
  fixture::Buffer<gpu::AttentionScratch> scratch(1);
  GpuOps::Norm(ik.ptr,in.ptr,gain.ptr,bias.ptr,m,128,false);
  for (bool draft:{false,true}) {
    OwnedCache a,b;
    a.Allocate(m,draft);
    b.Allocate(m,draft);
    a.Attend(scratch.ptr,in.ptr,in.ptr,in.ptr,nullptr,ik.ptr,nullptr,ref.ptr,0,m,draft,false,false,nullptr);
    check(kernels::PrepareInput(ref.ptr,ref.ptr,n,true,nullptr));
    auto launch=[&]<bool Draft>() {
      gpu::DecodeAttention<Draft>(scratch.ptr,{b.Row(0),nullptr},in.ptr,in.ptr,in.ptr,
          {nullptr,in.ptr,gain.ptr,bias.ptr,128,false},out.ptr,m,m,{});
    };
    if (draft) launch.template operator()<true>();
    else launch.template operator()<false>();
    auto cache=[&](gpu::Cache& slot) {
      std::vector<uint8_t> bytes;
      slot.Transfer(m,draft,[&](void* data,size_t size) {
        const size_t offset=bytes.size();
        bytes.resize(offset+size);
        Buffer::Fetch(bytes.data()+offset,data,size);
      });
      return bytes;
    };
    if (cache(a)!=cache(b) || ref.Get()!=out.Get()) throw std::runtime_error("decode attention or index differs");
    if (draft) continue;
    // A one-split C1 pass has no merge kernel. Its MQA grid must
    // still publish every route, even with no device-side row table.
    constexpr int slots=m*kTop;
    std::vector<int> routes(slots);
    for (int j=0;j<slots;++j) routes[j]=j%7;
    fixture::Buffer<int> ids(routes),perm(slots+1),ordinal(slots);
    fixture::Buffer<kernels::Tile> tiles(slots+1);
    check(hipMemset(tiles.ptr,0xa5,tiles.n*sizeof(kernels::Tile)));
    check(hipMemset(perm.ptr,0xa5,perm.n*sizeof(int)));
    gpu::DecodeAttention<false>(scratch.ptr,{b.Row(0),nullptr},in.ptr,in.ptr,in.ptr,
        {nullptr,in.ptr,gain.ptr,bias.ptr,128,false},out.ptr,m,m,{},{},
        {ids.ptr,tiles.ptr,perm.ptr,ordinal.ptr,slots});
    CheckQueue(tiles,perm,ids,ordinal,slots);
    if (cache(a)!=cache(b) || ref.Get()!=out.Get()) throw std::runtime_error("short route queue changed attention");
    for (auto fork:{TreeFork::Legacy(0,3),TreeFork::Legacy(1,3),TreeFork::Siblings()}) {
      a.Attend(scratch.ptr,in.ptr,in.ptr,in.ptr,nullptr,ik.ptr,nullptr,ref.ptr,0,m,false,false,false,nullptr,fork);
      check(kernels::PrepareInput(ref.ptr,ref.ptr,n,true,nullptr));
      // Poison the earlier ID list. The fused pack must supply the branch mask itself.
      check(hipMemset(scratch.ptr->ids,0xff,m*m*sizeof(int)));
      gpu::DecodeAttention<false>(scratch.ptr,{b.Row(0),nullptr},in.ptr,in.ptr,in.ptr,
          {nullptr,in.ptr,gain.ptr,bias.ptr,128,false},out.ptr,m,m,{},fork);
      if (ref.Get()!=out.Get()) throw std::runtime_error("fused attention included a sibling");
    }
  }
}

void CheckDraftCache() {
  // Zero queries make the output the causal mean. Values below the E4M3
  // rounding interval distinguish draft BF16 from target storage.
  constexpr int rows = 4;
  fixture::Buffer<gpu::AttentionScratch> a(1);
  fixture::Buffer<float> zero(std::vector<float>(rows*4096,0.f)), out(rows*4096);
  std::vector<float> v(rows*256);
  for (int r=0;r<rows;++r) std::fill_n(v.data()+r*256,256,1.f+r/128.f);
  fixture::Buffer<float> value(v);
  OwnedCache cache;
  cache.Allocate(rows+1,true);
  cache.StoreDraft(zero.ptr,value.ptr,zero.ptr,0,1);
  cache.Attend(a.ptr,zero.ptr,zero.ptr,value.ptr,zero.ptr,zero.ptr,zero.ptr,out.ptr,1,rows,true,false,false,nullptr);
  auto y = out.Get();
  for (int r=0;r<rows;++r) {
    const float expected = 1.f + r*(r+1)/(256.f*(r+2));
    for (int j=0;j<4096;++j)
      if (std::abs(y[r*4096+j]-expected)>1e-6f) throw std::runtime_error("draft KV causal mean");
  }
}
}  // namespace

int main() {
  CheckRouteWidths();
  CheckFusedMixture();
  CheckWideDecode();
  CheckDecodeGrids();
  CheckOutputWide();
  CheckDenseFinish();
  CheckDenseAndEmbed();
  CheckDraftNorm();
  CheckWinners();
  CheckDraftCache();
  CheckRaggedAttention();
  CheckShortAttention();
  CheckIndexRuns();
  CheckIndexedBatch();
  CheckIndexedBatch(false,4,65534);
  CheckIndexedBatch(true,1,2048);
  CheckIndexedBatch(true,3,16383,TreeFork::Legacy(0,2));
  CheckIndexedBatch(true,8,99995,TreeFork::Legacy(0,6,1));
  Vectors expected{}, result{}, *gpu = nullptr;
  for (int i=0;i<kWidth;++i) {
    expected.streams[i] = i%2 ? 107.f/512 : 2.f;
    expected.gain[i] = 0x3f80;
    expected.delta[i] = i%3 ? 1.1484375f : -.25f;
  }
  for (int i=0;i<kExperts;++i) {
    for (int r=0; r<4; ++r) expected.router[r*kExperts+i] = ((i+r*9)%43-20)*.125f;
    expected.bias[i] = (i%7-3)*.0625f;
  }
  for (int i=0;i<4*kTop*kLatent;++i) expected.experts[i] = (i%127-64)*.015625f;
  check(hipMalloc(&gpu,sizeof(Vectors)));
  check(hipMemcpy(gpu,&expected,sizeof(Vectors),hipMemcpyHostToDevice));
  run<CpuOps>(&expected);
  run<GpuOps>(gpu);
  check(hipGetLastError());
  check(hipMemcpy(&result,gpu,sizeof(Vectors),hipMemcpyDeviceToHost));
  check(hipFree(gpu));
  if (!std::equal(expected.selected,expected.selected+4*kTop,result.selected)) return 1;
  compare(expected.out,result.out,"wide RMS");
  compare(expected.streams,result.streams,"retention");
  compare(expected.delta,result.delta,"activation");
  compare(expected.weights,result.weights,"routing");
  compare(expected.x,result.x,"latent RMS");
}
