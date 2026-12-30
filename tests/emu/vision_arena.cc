// SPDX-License-Identifier: Apache-2.0
// Check the production 16K layout in the CPU HIP emulator. No checkpoint or tensor data needed.
#include "engine/model/nemochonk/forward.h"
#include <cstdio>
#include <memory>

using namespace crucible::nemochonk;

// Exercise actual descriptor reads, including the concurrent matrix path, with
// separate norm/attention/feed-forward sentinels. Both regions wrap twice.
void CheckPipeline() {
  std::unique_ptr<FILE,decltype(&fclose)> tmp(std::tmpfile(),fclose);
  Require(bool(tmp),"cannot create synthetic vision shard");
  constexpr int extent = 1 << 19;
  std::vector<uint16_t> bytes(extent);
  for (int i=0;i<45;++i) {
    std::fill(bytes.begin(),bytes.end(),uint16_t(0x7000+i));
    Require(std::fwrite(bytes.data(),2,extent,tmp.get())==extent,"synthetic vision write");
  }
  std::fflush(tmp.get());
  auto file = std::make_shared<File>("/proc/self/fd/"+std::to_string(fileno(tmp.get())));
  VisionStream source;
  int i=0;
  for (int l=0;l<5;++l) VisionLayer(l,[&](const std::string& key) -> const uint16_t* {
    Tensor t{"BF16",{i%9 < 2 ? 1u : unsigned(extent)}};
    source.Bind(key,t,file,size_t(i++)*extent*2);
    return nullptr;
  });
  // Alternate a failing helper with a failing caller. A new generation
  // must never inherit an error, a write or a completion from the old one.
  {
    VisionIoPool pool;
    std::array<uint16_t,4> data{};
    VisionIoPool::Read jobs[4];
    for (int j=0;j<4;++j) jobs[j]={file.get(),size_t(j)*extent*2,reinterpret_cast<uint8_t*>(&data[j]),2};
    for (int failing:{3,0,1,2}) {
      const auto offset=jobs[failing].offset;
      jobs[failing].offset=file->size;
      bool caught=false;
      try { pool.Run(jobs); } catch (const std::runtime_error&) { caught=true; }
      Require(caught,"vision read error swallowed");
      jobs[failing].offset=offset;
      data.fill(0);
      pool.Run({jobs,1});
      pool.Run({jobs,3});
      pool.Run(jobs);
      for (int j=0;j<4;++j) Require(data[j]==0x7000+j,"stale vision worker");
    }
    if constexpr (wave16::fast_vision_pool) {
      // Exercise 6-way concurrent pool dispatch (matching 3x 24 MiB FFN striped reads).
      std::array<uint16_t,6> six{};
      VisionIoPool::Read jobs6[6];
      for (int j=0;j<6;++j) jobs6[j]={file.get(),size_t(j)*extent*2,reinterpret_cast<uint8_t*>(&six[j]),2};
      pool.Run(jobs6);
      for (int j=0;j<6;++j) Require(six[j]==0x7000+j,"6-way vision pool mismatch");
    }
    std::puts("PASS vision helper and caller failure, drain and pool reuse");
  }
  tmp.reset();
  file.reset();
  auto ahead=source.ReadAhead(0,5);
  Require(ahead.valid()==wave13::vision_ahead && !source.ReadAhead(2,2).valid(),"vision advice dispatch");
  gpu::vision_detail::LayerPipeline pipeline;
  Require(pipeline.Init(),"coherent mapping unavailable in emulation");
  Require((pipeline.Pool() != nullptr) == wave16::fast_vision_pool,"persistent vision IO pool mismatch");
  auto warm = pipeline.Prime(source,0);
  constexpr bool alternate = wave9::vision_pipeline;
  const int count = pipeline.WarmSlots();
  Require(count==(alternate ? (wave11::prime_both ? 2 : 1) : 0),"incorrect cold prime count");
  std::future<gpu::vision_detail::LayerPipeline::Pair> second;
  if (count==2) second=pipeline.Prime(source,1);
  const auto ready = warm.get();
  if (ahead.valid()) {
    // The two tiny norms per layer leave holes in the synthetic file.
    // Count only declared slices, even when the path no longer exists.
    Require(ahead.get()==5ULL*(7*extent+2)*2,"unexpected vision read-ahead range");
    std::puts("PASS descriptor-only read-ahead for 45 vision slices with holes");
  }
  const auto other = second.valid() ? second.get() : gpu::vision_detail::LayerPipeline::Pair{};
  if (count==2) {
    Require(*other[0].wq==0x700b && *other[1].w3==0x7011 &&
            *ready[0].wq==0x7002 && *ready[1].w3==0x7008,"concurrent primes aliased");
    Require(reinterpret_cast<uintptr_t>(other[0].wq)-reinterpret_cast<uintptr_t>(ready[0].wq)
            ==VisionStream::kLayerBytes,"unexpected mapped stride");
  }
  const uint16_t *last = nullptr, *previous = nullptr;
  for (int l=0;l<5;++l) {
    const auto a = !l ? ready[0] : l==1 && count==2 ? other[0] : pipeline.Read(source,l,false);
    const int base=0x7000+9*l;
    Require(!a.ffn_norm && !a.w1 && *a.attention_norm==base && *a.wq==base+2 &&
            *a.wk==base+3 && *a.wv==base+4 && a.wo[extent-1]==base+5,"attention phase order");
    Require(!last || *last==base-1,"attention overwrote previous MLP");
    if (previous) Require((a.wq!=previous)==alternate,"incorrect phase slot alternation");
    previous=a.wq;
    pipeline.Retire(l,false);
    const auto b = !l ? ready[1] : l==1 && count==2 ? other[1] : pipeline.Read(source,l,true);
    Require(!b.attention_norm && !b.wo && *b.ffn_norm==base+1 && *b.w1==base+6 &&
            *b.w2==base+7 && b.w3[extent-1]==base+8 && *a.wq==base+2,"MLP phase order");
    if (alternate && last) Require(*last==base-1,"MLP clobbered the preceding slot");
    last=b.w3;
    pipeline.Retire(l,true);
  }
  bool busy = false;
  try { pipeline.Prime(source,0).get(); }
  catch (const std::runtime_error&) { busy = true; }
  Require(busy,"reader accepted a live slot");
  HIP_OK(hipStreamSynchronize(nullptr));
  pipeline.Fetched();
  Require(pipeline.Init(),"cannot reuse mapping");
  const auto next = pipeline.Prime(source,0).get();
  Require(next[0].wq==ready[0].wq && *next[0].wq==0x7002 &&
          next[1].w3==ready[1].w3 && *next[1].w3==0x7008,"vision mapping changed across images");
  if (count==2) {
    const auto again=pipeline.Prime(source,1).get();
    Require(again[0].wq==other[0].wq && again[1].w3==other[1].w3 &&
            *again[1].w3==0x7011 && *next[1].w3==0x7008,"second lease lost a slot");
  }
  if (wave14::fast_vision_pool && count==2) {
    // The extra advice excludes the two initial slots. Run the entire
    // ring twice and cancel both a cold and a partially consumed request.
    auto tail=source.ReadAhead(2,5);
    for (int n:{0,1,5,5}) {
      pipeline.Fetched();
      gpu::vision_detail::VisionPrefetcher reader(pipeline,source,0,5);
      bool rejected=false;
      try { reader.Take(0,true); } catch (const std::runtime_error&) { rejected=true; }
      Require(rejected,"out-of-order reader accepted");
      for (int l=0;l<n;++l) {
        const auto a=reader.Take(l,false);
        const int base=0x7000+9*l;
        Require(a.wq==(l%2 ? other : ready)[0].wq && *a.attention_norm==base &&
                *a.wq==base+2 && a.wo[extent-1]==base+5,"pooled attention mismatch");
        reader.Retire(l,false);
        const auto f=reader.Take(l,true);
        Require(f.w3==(l%2 ? other : ready)[1].w3 && *f.ffn_norm==base+1 &&
                *f.w1==base+6 && f.w3[extent-1]==base+8,"pooled FFN mismatch");
        reader.Retire(l,true);
      }
    }
    if (tail.valid()) Require(tail.get()==3ULL*(7*extent+2)*2,"unexpected pooled advice range");
    // A missing phase must propagate its exception and join a blocked producer.
    bool failed=false;
    try {
      pipeline.Fetched();
      gpu::vision_detail::VisionPrefetcher reader(pipeline,source,4,6);
      for (int l=4;l<6;++l) for (bool ffn:{false,true}) {
        reader.Take(l,ffn);
        reader.Retire(l,ffn);
      }
    } catch (const std::out_of_range&) { failed=true; }
    Require(failed,"missing pooled phase accepted");
    std::puts("PASS pooled Pixtral ring, wrap, cancellation, repeat and producer failure");
  }
  // Force the actual HIP error path, independently of compile-time masks.
  // A single mapped layer must never prime two readers into the same bytes.
  hipemu::host_allocation_limit=VisionStream::kLayerBytes;
  {
    gpu::vision_detail::LayerPipeline one;
    Require(one.Init() && one.WarmSlots()==int(alternate),"single-slot mapping fallback");
    const auto a=one.Prime(source,0).get();
    one.Retire(0,false);
    one.Retire(0,true);
    const auto b=one.Read(source,1,false);
    Require(a[0].wq==b.wq && *b.wq==0x700b && *a[1].w3==0x7008,"single-slot region ownership");
    const auto f=one.Read(source,1,true);
    Require(a[1].w3==f.w3 && *f.w3==0x7011,"single-slot feed-forward region");
  }
  hipemu::host_allocation_limit=0;
  {
    gpu::vision_detail::LayerPipeline none;
    Require(!none.Init() && !none.WarmSlots(),"failed mapping still reported readers");
    std::vector<uint8_t> layer(9*extent*2),staging;
    const auto copy=source.Load(2,layer,staging);
    Require(*copy.attention_norm==0x7012 && *copy.wq==0x7014 &&
            copy.w3[extent-1]==0x701a,"blocking fallback lost vision data");
  }
  hipemu::host_allocation_limit=size_t(-1);
  std::puts("PASS forced one-slot and blocking vision fallbacks");
  std::printf("PASS mapped cold primes %d, layer bytes %zu\n",count,VisionStream::kLayerBytes);
  std::puts("PASS overlapped vision layer regions, live-slot guard and second image");
}

int main() {
  CheckPipeline();
  int resident=0,streamed=0;
  for (int l=0;l<kVisionLayers;++l) VisionLayer(l,[&](const std::string& key) -> const uint16_t* {
    const bool remote=VisionStream::Streamed(key);
    Require(remote==(l>=VisionStream::kPrefix),"incorrect resident / streamed layer boundary");
    ++(remote ? streamed : resident);
    return nullptr;
  });
  Require(resident==9*VisionStream::kPrefix && streamed==9*(kVisionLayers-VisionStream::kPrefix) &&
          !VisionStream::Streamed("vision_encoder.patch_conv.weight"),"incorrect vision inventory");
  std::printf("PASS vision BF16 slices, %d resident and %d streamed\n",resident,streamed);
  static_assert(kChunk == 16384);
  static_assert(kTileWords*2 == (kPrefetchGdp ? 180u : 152u)*1024*1024);
  static_assert(kFfnWords*2 == 72u*1024*1024);
  constexpr size_t main_bytes = sizeof(gpu::Scratch::expert_out);
  constexpr size_t phase_bytes = sizeof(Workspace::packed_streams);
  constexpr size_t layer_bytes = sizeof(Workspace::x);
  static_assert(layer_bytes >= VisionStream::kLayerBytes);
  static_assert(!gpu::kCompactWork || sizeof(Workspace) <= 2440290944ULL);
  static_assert(!gpu::kCompactWork || (main_bytes == (240u<<20) &&
                sizeof(Workspace::expert_mid) == (768u<<20) &&
                offsetof(Workspace,iq) == offsetof(Workspace,mixture)));
  static_assert(!gpu::kCompactWork || gpu::kExpertPanelRows * 2 == kChunk);
  // Reserve address space without touching the pages.
  auto scratch = std::make_unique_for_overwrite<uint8_t[]>(main_bytes + phase_bytes);
  std::span<uint8_t> main(scratch.get(), main_bytes), phase(scratch.get() + main_bytes, phase_bytes);
  gpu::VisionGpuWorkspace ws;
  ws.Init(main, phase);
  Require(!ws.arena.Data() && reinterpret_cast<uint8_t*>(ws.x) == main.data(), "unexpected vision allocation");
  Require(reinterpret_cast<uint8_t*>(ws.q) == phase.data() && ws.mlp_gate == ws.q && ws.unfold == ws.q,
          "vision phases do not share storage");
  auto fits = [](auto* p, size_t count, std::span<uint8_t> block) {
    auto* first = reinterpret_cast<uint8_t*>(p);
    return first >= block.data() && first + count * sizeof(*p) <= block.data() + block.size();
  };
  Require(fits(ws.override_rows, kChunk, main) && fits(ws.out, size_t(kChunk)*kWidth, main),
          "embedding override outside main scratch");
  Require(fits(ws.v, size_t(kVisionMaxPatches)*kVisionHidden, phase) &&
          fits(ws.mlp_up, size_t(ws.kMlpTile)*kVisionInner, phase) &&
          fits(ws.adapter_mid, size_t(kVisionMaxMergedTokens)*kWidth, phase), "phase outside scratch");
  // The text scatter follows the adapter fetch. Exercise the exact shift
  // used by teacher forcing and both ends of a three-stream destination.
  constexpr size_t pixels=size_t(kVisionMaxImageSize)*kVisionMaxImageSize*3;
  Require((ws.out==ws.x)==gpu::kCompactWork &&
          reinterpret_cast<uint8_t*>(ws.out+size_t(kChunk)*kWidth)<=ws.rgb_u8 &&
          reinterpret_cast<uint8_t*>(ws.buf_h+size_t(kVisionMaxPatches)*kVisionHidden)<=ws.rgb_u8 &&
          ws.rgb_u8+pixels<=reinterpret_cast<uint8_t*>(ws.override_rows),"overlapping live vision rows");
  ws.rgb_u8[0]=0x4c;
  ws.rgb_u8[pixels-1]=0x7d;
  ws.unfold[0]=22;
  const std::array<int,4> rows{0,1,3,4};
  std::vector<float> overrides(rows.size()*kWidth);
  for (size_t i=0;i<overrides.size();++i) overrides[i]=float(1+i/kWidth);
  std::vector<float> dst(5*3*kWidth,-1);
  gpu::ScatterEmbedOverrides(dst.data()+3*kWidth,ws,rows,overrides,3,1,3);
  HIP_OK(hipStreamSynchronize(nullptr));
  for (size_t i=0;i<dst.size();++i) {
    const auto row=i/(3*kWidth);
    Require(dst[i]==(row==1 ? 2 : row==3 ? 3 : -1),"shifted override or canary changed");
  }
  Require(ws.rgb_u8[0]==0x4c && ws.rgb_u8[pixels-1]==0x7d && ws.unfold[0]==22,
          "text override clobbered the RGB or phase region");
  std::puts("PASS shifted embedding overrides, guard rows and phase boundaries");
  auto rejects = [](std::span<uint8_t> a, std::span<uint8_t> b) {
    gpu::VisionGpuWorkspace short_ws;
    try { short_ws.Init(a, b); }
    catch (const std::runtime_error&) { return true; }
    return false;
  };
  Require(rejects(main.first(256), phase) && rejects(main, phase.first(256)), "short arena accepted");
  std::printf("16K workspace %zu, shared vision arenas %zu + %zu, layer %zu of %zu bytes\n",
              sizeof(Workspace), main_bytes, phase_bytes, VisionStream::kLayerBytes, layer_bytes);
}
