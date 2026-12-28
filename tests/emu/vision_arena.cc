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
  tmp.reset();
  file.reset();
  gpu::vision_detail::LayerPipeline pipeline;
  Require(pipeline.Init(),"coherent mapping unavailable in emulation");
  auto warm = pipeline.Prime(source,0);
  const auto ready = warm.get();
  constexpr bool alternate = wave9::vision_pipeline && !wave10::reuse_vision;
  const uint16_t *last = nullptr, *previous = nullptr;
  for (int l=0;l<5;++l) {
    const auto a = !l ? ready[0] : pipeline.Read(source,l,false);
    const int base=0x7000+9*l;
    Require(!a.ffn_norm && !a.w1 && *a.attention_norm==base && *a.wq==base+2 &&
            *a.wk==base+3 && *a.wv==base+4 && a.wo[extent-1]==base+5,"attention phase order");
    Require(!last || *last==base-1,"attention overwrote previous MLP");
    if (previous) Require((a.wq!=previous)==alternate,"incorrect phase slot alternation");
    previous=a.wq;
    pipeline.Retire(l,false);
    const auto b = !l ? ready[1] : pipeline.Read(source,l,true);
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
