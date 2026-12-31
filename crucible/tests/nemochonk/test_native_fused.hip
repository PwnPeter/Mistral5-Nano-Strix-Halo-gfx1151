// SPDX-License-Identifier: Apache-2.0
// The decode grids that pair the routed experts with a native projection, and the residual reader that packs native
// inputs. The expert and reader outputs must keep the bits of the grids they replace.
#include "huffman_fixture.h"
#include "kernel_fixture.h"
#include "w2_fixture.h"
#include "../../engine/model/nemochonk/forward.h"

#include <bit>
#include <cstring>
#include <random>

namespace {
namespace nn = crucible::nemochonk;
namespace k = nn::kernels;
namespace nd = k::native_decode;
namespace gpu = nn::gpu;
using fixture::Buffer;

constexpr int kIn = 4096, kOut = 768, kTop = nn::kTop, kRows = 16;
std::mt19937 rng(0x95);

[[noreturn]] void Fail(const char* what, int rows, size_t i) {
  std::fprintf(stderr, "FAIL %s rows=%d element=%zu\n", what, rows, i);
  std::exit(1);
}
template <class T>
void Same(const char* what, int rows, const std::vector<T>& a, const std::vector<T>& b, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (std::memcmp(&a[i], &b[i], sizeof(T))) Fail(what, rows, i);
}
size_t PackedAt(size_t i) { return i / 512 * 512 + i % 16 / 8 * 256 + i % 512 / 16 * 8 + i % 8; }

std::vector<float> Bf16Rows(size_t count, bool sparse = false) {
  std::normal_distribution<float> normal;
  std::vector<float> x(count);
  for (auto& v : x) v = sparse && rng() % 6 ? 0.f : k::format::Expand(k::format::Bfloat(normal(rng)));
  return x;
}
std::vector<uint16_t> Packed(const std::vector<float>& x) {
  std::vector<uint16_t> y((x.size() + 511) / 512 * 512);
  for (size_t i = 0; i < x.size(); ++i) y[PackedAt(i)] = k::format::Bfloat(x[i]);
  return y;
}

// Every expert has the same random weights. The kernels only see addresses.
struct Experts {
  std::vector<uint8_t> up_scales = Scales(), down_scales = Scales();
  Buffer<uint8_t> up{Codes()}, down{Codes()};
  Buffer<uint32_t> up_words{k::expert_scales::Pack<false>(up_scales)},
      down_words{k::expert_scales::Pack<true>(k::w2::OrderScales(down_scales))};
  Buffer<const uint8_t*> table{Table()};

  static std::vector<uint8_t> Codes() {
    std::vector<uint8_t> v(size_t(kIn) * kOut / 2);
    for (auto& b : v) b = uint8_t(rng());
    return v;
  }
  static std::vector<uint8_t> Scales() {
    std::vector<uint8_t> v(k::w2::kScaleCodes);
    for (auto& e : v) e = uint8_t(rng() % 997 ? 119 + rng() % 4 : 100 + rng() % 26);
    return v;
  }
  std::vector<const uint8_t*> Table() const {
    std::vector<const uint8_t*> t(4 * nn::kExperts);
    for (int i = 0; i < nn::kExperts; ++i) {
      t[i] = up.ptr;
      t[nn::kExperts + i] = reinterpret_cast<const uint8_t*>(up_words.ptr);
      t[2 * nn::kExperts + i] = down.ptr;
      t[3 * nn::kExperts + i] = reinterpret_cast<const uint8_t*>(down_words.ptr);
    }
    return t;
  }
};

std::unique_ptr<nn::StrandMatrix> Scaled(int n, int width) {
  std::vector<uint16_t> values(size_t(n) * width);
  for (auto& v : values) v = k::format::Bfloat((int(rng() % 257) - 128) * 0x1p-12f);
  k::strand::RoundMx8(values, std::vector<float>(values.size() / 32, 0x1p-9f));
  auto m = std::make_unique<nn::StrandMatrix>();
  m->Load(k::strand::Pack(values, width, true));
  return m;
}

// Check the scatter without assuming atomic arrival order. Reuse dirty
// descriptors across shrinking passes, padding and both ends of the queue.
void RouteQueues() {
  constexpr int limit=320, empty=-17;
  static_assert(k::TileBound(limit)==limit);
  Buffer<int> perm(limit), ordinal(std::vector<int>(limit,empty));
  Buffer<k::Tile> tasks(std::vector<k::Tile>(limit,{empty,empty,empty,empty}));
  for (int n : {320,100,80,10,1,79,320}) {
    std::vector<int> ids(n);
    for (int i=0;i<n;++i) ids[i]=i%11==0 ? -1 : i%7==0 ? nn::kExperts+5 : i%3==0 ? 511 : i;
    Buffer<int> route(ids);
    NK_CHECK(k::GroupRoutes<true>(route.ptr,n,tasks.ptr,perm.ptr,ordinal.ptr,nullptr));
    const auto tiles=tasks.Get();
    const auto order=perm.Get();
    std::vector<int> seen(n), groups(nn::kExperts+1);
    int total=0;
    for (int j=0;j<n;++j) {
      const auto [id,start,count,span]=tiles[j];
      if (!count && !span && !id && !start) continue;
      if (unsigned(id)>nn::kExperts || groups[id]++ || count<1 || count!=span ||
          start<0 || start>n-count || (count>4 && j<n-n/5)) Fail("route descriptor",n,j);
      for (int p=start;p<start+count;++p) {
        const int i=order[p];
        if (unsigned(i)>=unsigned(n) || seen[i]++ ||
            (unsigned(ids[i])<nn::kExperts ? ids[i] : nn::kExperts)!=id) Fail("route scatter",n,p);
        ++total;
      }
    }
    if (total!=n) Fail("missing routes",n,total);
    if (nn::wave10::routes)
      for (int value : ordinal.Get()) if (value!=empty) Fail("decode ordinal store",n,0);
  }
  std::puts("PASS shrinking decode queues, padding and scatter permutation");
}

// The experts share a grid with a projection: the experts must not notice, and the projection must cover all rows.
void ExpertGrids() {
  const Experts experts;
  nn::StrandMatrix gdp;
  gdp.Load(k::strand::Pack(huffman_fixture::Weights(160, 1536, true), 1536, false));
  const auto dsa = Scaled(192, 4096), shared = Scaled(256, 3072);
  auto scratch = std::make_unique<Buffer<gpu::Scratch>>(1);
  constexpr int kSlots = kRows * kTop;
  std::vector<int> ids(kSlots);
  for (int i = 0; i < kSlots; ++i) ids[i] = i % 10 == 0 ? 3 : 10 * (i % 10) + i / 10 % (i % 10 + 1);
  Buffer<int> route(ids);
  // One route layout per row for W1, one activated input per route for W2.
  Buffer<float> latent(Bf16Rows(size_t(kRows) * kOut)), mid(Bf16Rows(size_t(kSlots) * kIn, true));
  NK_CHECK(k::PrepareInput(latent.ptr, latent.ptr, latent.n, true, nullptr));
  NK_CHECK(k::PrepareInput(mid.ptr, mid.ptr, mid.n, true, nullptr));
  Buffer<float> heads(Bf16Rows(size_t(kRows) * 4096));
  const auto wide = Bf16Rows(size_t(kRows) * 3072);
  Buffer<uint16_t> packed(Packed(wide));
  const nn::kernels::g64::Matrix none{};
  for (int rows : {1, 3, 5, 6, 7, 8, 9, 10, 11, kRows}) {
    const size_t up_count = size_t(rows) * kTop * kIn, down_count = size_t(rows) * kTop * kOut;
    Buffer<float> want(up_count), got(up_count + 8), y(size_t(rows) * 3072), z(y.n);
    const auto clear = [&](Buffer<float>& b) { NK_CHECK(hipMemset(b.ptr, 0x7f, b.n * sizeof(float))); };
    gpu::ProjectExperts<6, false>({experts.table.ptr, route.ptr, latent.ptr, want.ptr, scratch->ptr}, {none, nullptr},
                                  nullptr, rows);
    const auto reference = want.Get();
    clear(got);
    gpu::ProjectNativeW1({experts.table.ptr, route.ptr, latent.ptr, got.ptr, scratch->ptr}, rows, nullptr);
    Same("queued W1", rows, got.Get(), reference, up_count);
    const nd::Strands h{gdp.view, heads.ptr, y.ptr, 170, true}, a{dsa->view, heads.ptr, y.ptr, 200, true};
    for (bool attention : {false, true}) {
      clear(got);
      clear(y);
      clear(z);
      const gpu::ExpertGrid grid{experts.table.ptr, route.ptr, latent.ptr, got.ptr, scratch->ptr};
      if (attention) gpu::ProjectNativeUpdate<4096>(&grid, a, rows);
      else gpu::ProjectNativeUpdate<1536>(&grid, h, rows);
      Same(attention ? "W1 beside DSA" : "W1 beside GDP", rows, got.Get(), reference, up_count);
      auto alone = y.Get();
      // Without experts, the same call launches only the projection.
      auto ha = h;
      auto aa = a;
      ha.y = aa.y = z.ptr;
      if (attention) gpu::ProjectNativeUpdate<4096>(nullptr, aa, rows);
      else gpu::ProjectNativeUpdate<1536>(nullptr, ha, rows);
      Same("update projection", rows, alone, z.Get(), alone.size());
      const int stride = attention ? 200 : 170, n = attention ? 192 : 160;
      for (int r = 0; r < rows; ++r)
        for (int i = 0; i < stride; ++i)
          if ((std::bit_cast<uint32_t>(alone[size_t(r) * stride + i]) == 0x7f7f7f7fu) != (i >= n)) Fail("update rows", rows, i);
    }
    Buffer<float> down_want(down_count), down_got(down_count + 8);
    gpu::ProjectExperts<5, true>({experts.table.ptr, route.ptr, mid.ptr, down_want.ptr, scratch->ptr}, {none, nullptr},
                                 nullptr, rows);
    clear(down_got);
    clear(y);
    clear(z);
    gpu::ProjectNativeShared({experts.table.ptr, route.ptr, mid.ptr, down_got.ptr, scratch->ptr},
                             {shared->view, packed.ptr, y.ptr, 256, true}, rows);
    Same("W2 beside shared W1", rows, down_got.Get(), down_want.Get(), down_count);
    NK_CHECK(nd::ProjectInputs(std::vector<nd::Strands>{{shared->view, packed.ptr, z.ptr, 256, true}}, rows));
    Same("shared W1", rows, y.Get(), z.Get(), size_t(rows) * 256);
    std::printf("PASS experts beside native projections, rows=%d\n", rows);
  }
}

// The reader stores the inputs of the next grids as packed BF16 rows. Compare with the FP32 rows of the stock reader.
void Readers() {
  constexpr int rows = 3, width = 3072;
  const auto streams = Bf16Rows(size_t(rows) * 3 * width), update = Bf16Rows(size_t(rows) * width),
             extra = Bf16Rows(size_t(rows) * width), gain = Bf16Rows(width);
  std::vector<uint16_t> norm(width);
  for (int i = 0; i < width; ++i) norm[i] = k::format::Bfloat(1.f + 0.1f * gain[i]);
  const auto mid = Bf16Rows(size_t(rows) * kTop * kIn);
  Buffer<uint16_t> dn(norm);
  Buffer<float> du(update), de(extra);
  const k::WideFactors factors{{{0.5f, 0.25f, 0.75f}, {0.3f, 0.6f, 0.1f}, {1.1f, 0.9f, 1.f}, {0.95f, 0.97f, 0.99f}}};
  for (bool two : {false, true}) for (bool add : {false, true}) {
    Buffer<float> s0(streams), s1(streams), x0(size_t(rows) * width), x1(x0.n), b0(x0.n), b1(x0.n), mx0(x0.n), m0(mid), m1(mid);
    Buffer<uint16_t> mx1(x0.n), raw1(x0.n);
    const k::WideWrite write{du.ptr, add ? de.ptr : nullptr, nullptr, nullptr, {}};
    const auto second = [&](Buffer<float>& b) { return two ? k::WideRead{nullptr, dn.ptr, b.ptr} : k::WideRead{}; };
    gpu::WideDecode(s0.ptr, {nullptr, dn.ptr, x0.ptr}, second(b0), write, factors, mx0.ptr, m0.ptr, rows);
    gpu::NativeWideDecode(s1.ptr, {nullptr, dn.ptr, x1.ptr}, second(b1), write, factors, mx1.ptr, raw1.ptr, m1.ptr, rows);
    Same("streams", rows, s1.Get(), s0.Get(), s0.n);
    Same("reader rows", rows, x1.Get(), x0.Get(), x0.n);
    Same("routed input", rows, m1.Get(), m0.Get(), m0.n);
    Same("MX input", rows, mx1.Get(), Packed(mx0.Get()), mx1.n);
    Same("raw input", rows, raw1.Get(), Packed(x0.Get()), raw1.n);
    const auto shortcut = b1.Get();
    std::vector<uint16_t> bits(shortcut.size());
    std::memcpy(bits.data(), shortcut.data(), bits.size() * 2);
    if (two) Same("shortcut", rows, bits, Packed(b0.Get()), bits.size());
    // Without the raw copy, only the MX input is written: an MoE or dense layer.
    Buffer<float> s2(streams), x2(x0.n);
    NK_CHECK(hipMemset(x2.ptr, 0x7f, x2.n * 4));
    gpu::NativeWideDecode(s2.ptr, {nullptr, dn.ptr, x2.ptr}, {}, write, factors, reinterpret_cast<uint16_t*>(x2.ptr), nullptr,
                          nullptr, rows);
    const auto in_place = x2.Get();
    std::memcpy(bits.data(), in_place.data(), bits.size() * 2);
    Same("MX input in place", rows, bits, Packed(mx0.Get()), bits.size());
    if (std::bit_cast<uint32_t>(in_place.back()) != 0x7f7f7f7fu) Fail("reader wrote FP32 rows", rows, 0);

    // The GDP reader that ends an MoE or dense layer.
    Buffer<float> s3(streams), x3(x0.n), b3(x0.n);
    Buffer<uint16_t> packed3(x0.n);
    gpu::WideFinish finish{s3.ptr, {nullptr, dn.ptr, x3.ptr}, second(b3), factors, nullptr, packed3.ptr};
    finish.pack_second = true;
    if (add) gpu::FinishWide<true>(du.ptr, de.ptr, rows, finish);
    else gpu::FinishWide<false>(du.ptr, nullptr, rows, finish);
    NK_CHECK(hipGetLastError());
    Same("GDP input", rows, packed3.Get(), Packed(x0.Get()), packed3.n);
    const auto shortcut3 = b3.Get();
    std::memcpy(bits.data(), shortcut3.data(), bits.size() * 2);
    if (two) Same("GDP shortcut", rows, bits, Packed(b0.Get()), bits.size());
  }
  std::printf("PASS packed residual readers\n");
}
void Proposals() {
  std::vector<nn::Packet> p(2);
  Buffer<gpu::DraftChain> chain(1);
  for (int n : {0, 1, 5, 37, nn::Packet::capacity, nn::Packet::capacity+1}) {
    for (int row=0;row<2;++row) {
      p[row].count=n;
      for (int i=0;i<std::min(n,nn::Packet::capacity);++i) p[row].items[i]={n-i+row, float((i+row)%9)/2};
    }
    Buffer<nn::Packet> packets(p);
    for (const auto race : {nn::Race{},nn::Race{.7,-3,777}}) {
      for (int step=0;step<nn::kTreeDepth;++step) {
        const int rows=step==1 ? 2 : 1;
        gpu::RankProposal<<<rows,32>>>(packets.ptr,chain.ptr,race,99123+step,step);
        NK_CHECK(hipGetLastError());
      }
      const auto got=chain.Get().front();
      for (int i=0;i<=nn::kTreeDepth;++i) {
        const bool sibling=i==nn::kTreeDepth;
        const int step=sibling ? 1 : i;
        const auto expected=nn::RankDraft(p[sibling],race,99123+step,step);
        const auto choice=got.choices[i];
        if (choice.first!=expected.first || choice.second!=expected.second ||
            !(std::abs(choice.primary-expected.primary)<1e-6f && std::abs(choice.alternate-expected.alternate)<1e-6f))
          Fail("device proposal",n,i);
      }
      const auto last=got.choices[nn::kTreeDepth-1];
      if (got.next[0]!=std::max(last.first,0) || got.next[1]!=std::max(last.second,0))
        Fail("proposal feedback",n,0);
    }
  }
  std::vector<gpu::Pass> host(1);
  host[0].attention[nn::kDsa].context=102;
  std::vector<float> maxima(4*gpu::kCandidates);
  std::vector<int> ids(maxima.size());
  Buffer<float> feedback(4*nn::kWidth);
  for (int i=0;i<4;++i) {
    host[0].Append(99,100+i,{});
    host[0].attention[nn::kDsa].rows[i].pos=98+i;
    auto* a=maxima.data()+i*gpu::kCandidates;
    auto* b=ids.data()+i*gpu::kCandidates;
    a[253-i]=12; a[31]=12-i; a[7]=NAN;
    b[253-i]=5+i; b[31]=111;
  }
  Buffer<gpu::Pass> pass(host);
  Buffer<float> scores(maxima);
  Buffer<int> winners(ids);
  Buffer<gpu::DraftStep> steps(9);
  // A ragged pass with four, three and two proposals. No intermediate host reads.
  for (int j=0,offset=0;j<3;offset+=4-j,++j)
    gpu::AdvanceProposal<<<4-j,32>>>(pass.ptr,scores.ptr,winners.ptr,steps.ptr+offset,feedback.ptr);
  NK_CHECK(hipGetLastError());
  const auto next=pass.Get().front();
  const auto got=steps.Get();
  for (int i=0;i<4;++i) {
    const int depth=std::min(3,4-i);
    for (int j=0,at=i;j<depth;at+=4-j,++j)
      if (got[at].token!=5+i || got[at].lead!=i) Fail("batch token or lead",4,i);
    if (next.tokens[i]!=5+i || next.positions[i]!=100+i+depth || next.source[i]!=feedback.ptr+i*nn::kWidth ||
        next.attention[nn::kDsa].rows[i].pos!=98+i+depth || next.attention[nn::kDsa].context!=105)
      Fail("batch proposal",4,i);
  }
  std::puts("PASS MTP spine, sibling and four-stream feedback");
}

// A page boundary inside a window changes position, never the segment
// table. Check consumed fields individually (pointer padding is unspecified).
void Metadata() {
  using namespace nn;
  gpu::Pass p{};
  fixture::Buffer<gpu::Pass> dst(1);
  fixture::Buffer<float> table(1024);
  for (int i=0;i<4;++i) {
    auto& w=p.gdp[p.sequences++];
    w={table.ptr+i,table.ptr+16+i,p.count,4-i,{}};
    w.map.Commit(i+1);
    for (int j=0;j<w.count;++j) {
      const int r=p.count, pos=63+64*(3-i)+j;
      for (int l=0;l<=kDsa;++l) {
        auto* base=table.ptr+32*i+l;
        p.attention[l].rows[r]={base,reinterpret_cast<k::DsaIndexPage*>(base+128),
            reinterpret_cast<void* const*>(base+256),reinterpret_cast<k::DsaIndexPage* const*>(base+384),
            reinterpret_cast<const int32_t*>(base+512),pos-int(l==kDsa)};
      }
      p.source[r]=table.ptr+2*r;
      p.prior[r]=table.ptr+2*r+1;
      p.Append(17*r+2,pos,{0.25*i,-2.,uint64_t(87+i),i%2==0});
    }
  }
  gpu::StageC4Target(dst.ptr,p);
  auto target=dst.Get();
  gpu::StageC4Draft(dst.ptr,p);
  auto draft=dst.Get();
  for (int i=0;i<4;++i)
    if (std::memcmp(&target[0].gdp[i],&p.gdp[i],sizeof(p.gdp[i]))) Fail("GDP window",p.count,i);
  for (int r=0;r<p.count;++r) {
    for (const auto* copy:{&target[0],&draft[0]}) {
      const auto a=p.races[r], b=copy->races[r];
      if (copy->tokens[r]!=p.tokens[r] || copy->positions[r]!=p.positions[r] || a.temperature!=b.temperature ||
          a.seed!=b.seed || a.margin!=b.margin || a.screen!=b.screen) Fail("race",p.count,r);
    }
    if (draft[0].source[r]!=p.source[r] || draft[0].prior[r]!=p.prior[r]) Fail("draft sources",p.count,r);
    for (int l=0;l<=kDsa;++l) {
      const auto a=p.attention[l].rows[r], b=(l==kDsa ? draft : target)[0].attention[l].rows[r];
      if (a.kv!=b.kv || a.pages!=b.pages || a.kv_segs!=b.kv_segs || a.idx_segs!=b.idx_segs ||
          a.page_ids!=b.page_ids || a.pos!=b.pos) Fail("staged cache",p.count,r);
    }
  }
  std::printf("PASS C4 staging, %zu B draft and %zu B target vs %zu B pass\n",
              sizeof(gpu::DraftMetadata),sizeof(gpu::TargetMetadata),sizeof(gpu::Pass));
}

void Publication() {
  constexpr int n=4, vocab=nn::kVocab, width=nn::kWidth;
  const int last[n]={1,6,9,12}, slot[n]={2,0,3,1};
  std::vector<float> logits(16*vocab), hidden(16*width);
  for (size_t i=0;i<logits.size();++i) logits[i]=float(i);
  for (size_t i=0;i<hidden.size();++i) hidden[i]=-float(i);
  Buffer<float> scores(logits), rows(hidden), anchors(n*width+1), priors(n*vocab+1);
  NK_CHECK(hipMemset(anchors.ptr,0,anchors.n*sizeof(float)));
  NK_CHECK(hipMemset(priors.ptr,0,priors.n*sizeof(float)));
  gpu::AcceptedRows plan{};
  for (int i=0;i<n;++i) plan.slot[i]={anchors.ptr+slot[i]*width,priors.ptr+slot[i]*vocab,last[i]};
  gpu::Publish(plan,rows.ptr,scores.ptr,n);
  const auto a=anchors.Get(), p=priors.Get();
  for (int i=0;i<n;++i) {
    if (std::memcmp(&a[slot[i]*width],&hidden[last[i]*width],width*sizeof(float)) ||
        std::memcmp(&p[slot[i]*vocab],&logits[last[i]*vocab],vocab*sizeof(float)))
      Fail("accepted row publication",n,i);
  }
  if (a.back()!=0 || p.back()!=0) Fail("publication past end",n,n);
  std::puts("PASS mixed acceptance and reordered slot anchors and priors");
}

void ExactPublication() {
  constexpr size_t words=nn::kGdp*k::kGdpLiveFloats;
  Buffer<float> saved(gpu::kSnapshots/sizeof(float)), actual(2*words), expected(2*words);
  std::vector<float> layer(gpu::kSnapshotFloats);
  for (int l=0;l<nn::kGdp;++l) {
    for (size_t i=0;i<layer.size();++i) layer[i]=float(i+17*l);
    nn::Buffer::Upload(saved.ptr+l*layer.size(),layer.data(),layer.size()*sizeof(float));
  }
  Buffer<float> hidden(Bf16Rows(13*nn::kWidth)), anchors(3*nn::kWidth);
  gpu::AcceptedBatch plan{};
  const int widths[]={4,1,8}, kept[]={1,1,8};
  int first=0;
  for (int i=0;i<3;++i) {
    gpu::Window w{{},first,widths[i],kept[i]};
    const int slot=2-i;
    auto* snapshots=reinterpret_cast<uint8_t*>(saved.ptr);
    plan.Append(w,anchors.ptr+slot*nn::kWidth,nullptr,reinterpret_cast<uint8_t*>(actual.ptr+slot/2*words),snapshots);
    if (w.count>1) gpu::Accept(reinterpret_cast<uint8_t*>(expected.ptr+slot/2*words),snapshots,w.kept);
    first+=w.count;
  }
  gpu::PublishExact(plan,hidden.ptr);
  Same("batched GDP history",3,actual.Get(),expected.Get(),actual.n);
  const auto a=anchors.Get(), h=hidden.Get();
  for (int i=0;i<3;++i)
    if (std::memcmp(&a[(2-i)*nn::kWidth],&h[plan.rows.slot[i].last*nn::kWidth],nn::kWidth*sizeof(float)))
      Fail("exact anchor",3,i);
  std::puts("PASS exact batch publication, first and last GDP snapshots");
}

void IndexNorm() {
  constexpr int rows=8, width=nn::kWidth;
  auto source=Bf16Rows(rows*128);
  Buffer<float> x(Bf16Rows(rows*width)), temp(x.n), key(rows*128), original(source);
  auto bf=Bf16Rows(width);
  std::vector<uint16_t> norm(width);
  for (int i=0;i<width;++i) norm[i]=k::format::Bfloat(bf[i]);
  Buffer<uint16_t> weights(norm), packed(x.n), expected(x.n);
  for (bool bias : {false,true}) {
    const auto* add=bias ? weights.ptr : nullptr;
    Buffer<float> fused_key(source);
    nn::GpuOps::Norm(key.ptr,original.ptr,weights.ptr,add,rows,128,!bias);
    nn::GpuOps::Norm(temp.ptr,x.ptr,weights.ptr,add,rows,width,!bias);
    k::g64::PackPrepared<false><<<x.n/256,256>>>(temp.ptr,expected.ptr);
    const nn::vector_ops::Normalize a{fused_key.ptr,fused_key.ptr,weights.ptr,add,128,!bias};
    const nn::vector_ops::Normalize b{nullptr,x.ptr,weights.ptr,add,width,!bias};
    gpu::IndexNormPack<<<2*rows,nn::vector_ops::kNormThreads>>>(a,b,packed.ptr,rows);
    NK_CHECK(hipGetLastError());
    Same("index key norm",rows,key.Get(),fused_key.Get(),key.n);
    Same("packed query norm",rows,expected.Get(),packed.Get(),x.n);
  }
  std::puts("PASS fused DSA key and packed query normalization, with and without bias");
}

void PacketBounds() {
  constexpr int n=3;
  std::vector<float> scores(n*nn::kVocab,-40.f);
  scores[17]=11.f;
  scores[4099]=scores[nn::kVocab-1]=5.f;
  scores[31415]=std::nextafter(5.f,0.f);
  scores[nn::kVocab+33]=scores[nn::kVocab+34]=21.f;
  scores[2*nn::kVocab+51]=NAN;
  Buffer<float> logits(scores);
  Buffer<gpu::Scratch> scratch(1);
  auto* a=scratch.ptr;
  gpu::TargetWinners(a,logits.ptr,n);
  gpu::Gather<><<<dim3(gpu::kCandidates,n),256>>>(logits.ptr,a->result.ids,a->packets,-6.,nullptr,a->result.maxima);
  NK_CHECK(hipGetLastError());
  std::array<nn::Packet,n> got;
  NK_CHECK(hipMemcpy(got.data(),a->packets,sizeof(got),hipMemcpyDeviceToHost));
  const std::vector<int> expected[n]={{17,4099,nn::kVocab-1},{33,34},{}};
  for (int r=0;r<n;++r) {
    if (got[r].count!=int(expected[r].size())) Fail("packet size",n,r);
    std::vector<int> ids;
    for (int j=0;j<got[r].count;++j) ids.push_back(got[r].items[j].id);
    std::sort(ids.begin(),ids.end());
    if (ids!=expected[r]) Fail("packet block bound",n,r);
  }
  std::puts("PASS packet blocks, inclusive margin, ties and nonfinite fallback");
}
}  // namespace

int main() {
  RouteQueues();
  Metadata();
  Publication();
  ExactPublication();
  PacketBounds();
  IndexNorm();
  Proposals();
  Readers();
  ExpertGrids();
}
