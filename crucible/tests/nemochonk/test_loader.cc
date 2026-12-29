#include "../../engine/model/nemochonk/weights.h"
#include "../../engine/model/nemochonk/kernels/expert_scales.h"
#include "../../engine/model/nemochonk/kernels/huffman.h"
#include <cassert>
#include <functional>
#include <iostream>
#include <limits>
#include <filesystem>
#include <fstream>
#include <map>

using namespace crucible::nemochonk;

template<class F> void rejects(F f) {
  try { f(); } catch (const std::runtime_error&) { return; }
  assert(false && "accepted invalid checkpoint");
}

void ReadyEncodingFixture() {
  std::promise<int> slow,fast,bad;
  std::deque<std::pair<int,std::future<int>>> jobs;
  jobs.emplace_back(0,slow.get_future());
  jobs.emplace_back(1,fast.get_future());
  jobs.emplace_back(2,bad.get_future());
  fast.set_value(71);
  auto pick=NextEncoding(jobs);
  assert(pick->first==1 && pick->second.get()==71);
  jobs.erase(pick);
  bad.set_exception(std::make_exception_ptr(std::runtime_error("read failed")));
  pick=NextEncoding(jobs);
  assert(pick->first==2);
  rejects([&] { (void)pick->second.get(); });
  jobs.erase(pick);
  slow.set_value(13);
  assert(NextEncoding(jobs)->second.get()==13);
}

void VisionStreamFixture() {
  // A miniature layer uses the production name resolver, pread offsets and upload path.
  namespace fs = std::filesystem;
  char pattern[] = "nemo-images-XXXXXX";
  assert(mkdtemp(pattern));
  const std::string path = std::string(pattern)+"/image";
  std::array<uint16_t,10> bits{0xaaaa,0,0x8000,7,0x3f80,0xff80,0x7f81,0x0001,0x4050,0x7fff};
  std::ofstream(path,std::ios::binary).write(reinterpret_cast<const char*>(bits.data()),sizeof(bits));
  VisionStream stream;
  {
    auto file = std::make_shared<File>(path);
    std::array<uint8_t,sizeof(bits)> stripes{};
    stripes.fill(0x5a);
    ReadStripes(*file,1,stripes.data()+1,stripes.size()-3);
    assert(!std::memcmp(stripes.data()+1,reinterpret_cast<uint8_t*>(bits.data())+1,stripes.size()-3));
    assert(stripes.front()==0x5a && stripes[stripes.size()-2]==0x5a && stripes.back()==0x5a);
    rejects([&] { ReadStripes(*file,2,stripes.data(),sizeof(bits)); });
    size_t i = 1;
    VisionLayer(29,[&](const std::string& key) -> const uint16_t* {
      Tensor t{"BF16",{1}};
      stream.Bind(key,t,file,2*i++);
      assert(!t.resident);
      return nullptr;
    });
    Tensor text{"BF16",{1}};
    stream.Bind("layers.5.gate.weight",text,file,0);
    assert(text.resident && i==10);
    rejects([&] { stream.Bind("vision_encoder.transformer.layers.0.ffn_norm.weight",text,file,sizeof(bits)); });
  }
  fs::remove_all(pattern);  // Retained descriptor, no pathname re-open.
  std::array<uint16_t,11> dst{};
  dst.front()=dst.back()=0xface;
  std::vector<uint8_t> scratch;
  std::span<uint8_t> arena(reinterpret_cast<uint8_t*>(&dst[1]),18);
  rejects([&] { stream.Load(29,arena.first(17),scratch); });
  const auto layer = stream.Load(29,arena,scratch);
  assert(layer.attention_norm==&dst[1] && layer.wq==&dst[3] && layer.w3==&dst[9]);
  assert(std::equal(bits.begin()+1,bits.end(),dst.begin()+1));
  assert(dst.front()==0xface && dst.back()==0xface && scratch.size()==2);
  auto attn = arena.first(10), ffn = arena.last(8);
  rejects([&] { stream.ReadPhase(29,false,attn.first(9),attn.data()); });
  rejects([&] { stream.ReadPhase(29,true,ffn.first(7),ffn.data()); });
  auto a = stream.ReadPhase(29,false,attn,attn.data());
  auto b = stream.ReadPhase(29,true,ffn,ffn.data());
  assert(*a.attention_norm==bits[1] && *a.wq==bits[3] && *a.wo==bits[6] && !a.ffn_norm && !a.w3);
  assert(*b.ffn_norm==bits[2] && *b.w1==bits[7] && *b.w3==bits[9] && !b.attention_norm && !b.wk);
  assert(dst.front()==0xface && dst.back()==0xface);
  Layout layout;
  schema::Vision(layout,true);
  size_t bytes = 0;
  for (const auto& [key,t] : layout)
    if (key.starts_with("vision_encoder.transformer.layers.")) bytes+=t.Bytes();
  assert(bytes==kVisionLayers*VisionStream::kLayerBytes);
}

void StreamFixture() {
  namespace fs = std::filesystem;
  char pattern[] = "nemo-shards-XXXXXX";
  assert(mkdtemp(pattern));
  const std::string root = pattern;
  Layout schema;
  Index index;
  for (int i=0;i<4;++i) {
    std::string name = "x" + std::to_string(i);
    auto header = "{\"" + name + R"(":{"shape":[17],"dtype":"U8","data_offsets":[0,17]}})";
    uint64_t length = header.size();
    std::ofstream out(root+"/"+Shard(i),std::ios::binary);
    out.write(reinterpret_cast<const char*>(&length),sizeof(length));
    out << header << std::string(17,char('a'+i));
    assert(out.good());
    schema.emplace(name, Tensor{"U8",{17},i!=2});
    index.emplace(name,i);
  }
  for (size_t block : {1,4,7,16,17,32}) {
    std::array<size_t,4> ends{};
    Stream(root,schema,index,[&](const std::string& name, size_t offset, const uint8_t* src, size_t n) {
      int i = index.at(name), open = 0;
      for (const auto& fd : fs::directory_iterator("/proc/self/fd")) {
        std::error_code ec;
        if (fs::read_symlink(fd,ec).parent_path() == fs::absolute(root)) ++open;
      }
      assert(open == 1 && n && n <= block && offset == ends[i]);
      for (size_t j=0;j<n;++j) assert(src[j] == 'a'+i);
      ends[i] += n;
    },block);
    assert((ends == std::array<size_t,4>{17,17,0,17}));
  }
  auto sink = [](const auto&...) { assert(false); };
  rejects([&] { Stream(root,schema,index,sink,kStage+1); });
  index.at("x0") = 1;
  rejects([&] { Stream(root,schema,index,sink,32); });
  for (int i=0;i<4;++i) fs::remove(root+"/"+Shard(i));
  fs::remove(root);
}

// One read holds several tensors. The calls stay those of one read for each tensor: whole tensors up to one block, in file
// order, on aligned addresses. A tensor that is not resident leaves a gap.
void StreamReads() {
  namespace fs = std::filesystem;
  char pattern[] = "nemo-reads-XXXXXX";
  assert(mkdtemp(pattern));
  const std::string root = pattern;
  const std::vector<int> sizes{16,32,5,3,48,16,1,64,7,16,16,200};
  Layout schema;
  Index index;
  struct Call { std::string name; size_t offset, bytes; bool operator==(const Call&) const = default; };
  std::vector<std::pair<std::string,int>> tensors;
  const auto value = [](int shard, size_t at) { return uint8_t(31*shard+7*at); };
  std::map<std::string,size_t> starts;
  for (int i=0;i<4;++i) {
    std::string header = "{";
    size_t end = 0;
    for (size_t t=0;t<sizes.size();++t) {
      const auto name = "x" + std::to_string(i) + "_" + std::to_string(t);
      header += (t ? ",\"" : "\"") + name + R"(":{"shape":[)" + std::to_string(sizes[t]) + R"(],"dtype":"U8","data_offsets":[)" +
                std::to_string(end) + "," + std::to_string(end+sizes[t]) + "]}";
      schema.emplace(name,Tensor{"U8",{sizes[t]},t!=5});
      index.emplace(name,i);
      starts[name] = end;
      end += sizes[t];
      if (t!=5) tensors.emplace_back(name,sizes[t]);
    }
    header += "}";
    const uint64_t length = header.size();
    std::string data(end,0);
    for (size_t j=0;j<end;++j) data[j] = char(value(i,j));
    std::ofstream out(root+"/"+Shard(i),std::ios::binary);
    out.write(reinterpret_cast<const char*>(&length),sizeof(length));
    out << header << data;
    assert(out.good());
  }
  for (size_t block : {1,3,16,20,64,100,4096}) {
    std::vector<Call> want, got;
    for (const auto& [name,size] : tensors)
      for (size_t at=0;at<size_t(size);at+=block) want.push_back({name,at,std::min(block,size-at)});
    Stream(root,schema,index,[&](const std::string& name, size_t offset, const uint8_t* src, size_t n) {
      assert(reinterpret_cast<uintptr_t>(src)%16==0);
      for (size_t j=0;j<n;++j) assert(src[j]==value(index.at(name),starts.at(name)+offset+j));
      got.push_back({name,offset,n});
    },block);
    assert(got==want);
    got.clear();
    // Each reader owns only its slice. A short prepared payload can
    // share a chunk with raw tensors and survive recycling all four slots.
    Stream(root,schema,index,[&](const std::string& name,size_t offset,const uint8_t* src,size_t n,size_t ready) {
      assert(ready==(offset==0 ? 1u : 0u));
      for (size_t j=0;j<n;++j)
        assert(src[j]==(value(index.at(name),starts.at(name)+offset+j) ^ (j<ready ? 0x55 : 0)));
      got.push_back({name,offset,n});
    },block,[](const auto&,size_t offset,uint8_t* src,size_t) {
      if (offset) return 0;
      *src^=0x55;
      return 1;
    });
    assert(got==want);
  }
  rejects([&] { Stream(root,schema,index,[](const auto&...) {},16,
                         [](const auto&,size_t,uint8_t*,size_t n) { return n+1; }); });
  // An error in a copy ends the reads that run ahead, and reaches the caller.
  rejects([&] { Stream(root,schema,index,[](const auto&...) { throw std::runtime_error("copy"); },16); });
  fs::remove_all(root);
}

namespace scales = crucible::nemochonk::kernels::expert_scales;

template<bool Down>
static void ScalePacking() {
  constexpr unsigned count=kInner*kLatent/32, width=Down ? 16 : 12;
  std::vector<uint8_t> raw(count);
  auto round_trip=[&]() {
    const auto packed=scales::Pack<Down>(raw);
    const auto ordered=Down ? scales::Pack<true>(kernels::w2::OrderScales(raw)) : packed;
    auto staged=raw;
    const size_t bytes=scales::StageMatrix(Down,staged);
    if (ordered.size()*4>raw.size()) assert(!bytes && staged==raw);
    else assert(bytes==ordered.size()*4 && !std::memcmp(staged.data(),ordered.data(),bytes));
    for (unsigned i=0;i<count;++i) {
      assert(scales::Read<Down>(packed.data(),i)==raw[i]);
      const auto word=scales::UnpackScaleQuad<Down>(packed.data(),i/4);
      assert(uint8_t(word>>(8*(i%4)))==raw[i]);
    }
    return packed.size();
  };
  // Cover every byte of four packed codes and all W1 bases for a full
  // four-value palette, including subnormal scales. W2 uses 119..122.
  for (unsigned i=0;i<count;++i) {
    int base=Down ? 119 : (i/width)%252;
    raw[i]=base+(((i/4)>>(2*(i%4)))&3);
  }
  assert(round_trip()==count/width);
  // The all-ones W2 code collides with the escape tag. Preserve it even
  // when all four codes are valid. Put escapes at both ends of the matrix.
  std::fill(raw.begin(),raw.begin()+width,Down ? 122 : 0);
  if constexpr (!Down) raw[width-1]=254;
  raw.back()=0;
  raw[count-2]=254;
  assert(round_trip()==count/width+2*(width/4));
  // The final escape offset must still fit if every block needs fallback.
  for (unsigned i=0;i<count;++i) raw[i]=i%255;
  assert(round_trip()==count/width+count/4);
  raw.back()=255;
  try { scales::Pack<Down>(raw); assert(false); } catch (const std::invalid_argument&) {}
  raw.pop_back();
  try { scales::Pack<Down>(raw); assert(false); } catch (const std::invalid_argument&) {}
}

void DraftOverlayFixture(const Layout& schema) {
  namespace fs = std::filesystem;
  const std::vector<std::string> bf16_names = {
      "mtp_linear.weight",
      "mtp_norm.weight",
      "mtp_norm_e.weight",
      "mtp_norm_h.weight",
      "mtp_layers.0.attention.wq.weight",
      "mtp_layers.0.attention.wk.weight",
      "mtp_layers.0.attention.wv.weight",
      "mtp_layers.0.attention.wo.weight",
      "mtp_layers.0.attention_norm.weight",
      "mtp_layers.0.ffn_norm.weight",
      "mtp_layers.0.gate.weight",
      "mtp_layers.0.routed_expert_down_proj.weight",
      "mtp_layers.0.routed_expert_norm.weight",
      "mtp_layers.0.routed_expert_up_proj.weight",
      "mtp_layers.0.shared_experts.w1.weight",
      "mtp_layers.0.shared_experts.w2.weight",
      "mtp_layers.0.shortcut_moe_pre_norm.weight",
  };
  constexpr const char* kBiasName = "mtp_layers.0.router_biases";

  char pattern[] = "nemo-draft-XXXXXX";
  assert(mkdtemp(pattern));
  const fs::path root = pattern;
  struct Cleanup {
    fs::path dir;
    ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{root};

  auto build = [&](const std::string& filename, const std::vector<std::string>& names,
                   const std::function<void(const std::string&, std::vector<uint8_t>&)>& mutate = {}) {
    std::string header = "{";
    size_t offset = 0;
    for (size_t i = 0; i < names.size(); ++i) {
      if (i) header += ",";
      const auto& name = names[i];
      const auto it = schema.find(name);
      const std::string dtype = it != schema.end() ? it->second.dtype : "BF16";
      const auto shape = it != schema.end() ? it->second.shape : std::vector<int64_t>{2};
      const size_t bytes = it != schema.end() ? it->second.Bytes() : 4;
      header += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
      for (size_t s = 0; s < shape.size(); ++s) {
        if (s) header += ",";
        header += std::to_string(shape[s]);
      }
      header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
      offset += bytes;
    }
    header += "}";
    std::vector<uint8_t> payload(offset, 0);
    if (mutate) {
      size_t cur = 0;
      for (const auto& name : names) {
        const size_t bytes = schema.contains(name) ? schema.at(name).Bytes() : 4;
        std::vector<uint8_t> slice(bytes, 0);
        mutate(name, slice);
        std::memcpy(payload.data() + cur, slice.data(), bytes);
        cur += bytes;
      }
    }
    const uint64_t hlen = header.size();
    const fs::path p = root / filename;
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    assert(out.good());
    crucible::Sha256 d;
    d.Update(reinterpret_cast<const uint8_t*>(&hlen), sizeof(hlen));
    d.Update(reinterpret_cast<const uint8_t*>(header.data()), header.size());
    d.Update(payload.data(), payload.size());
    return std::pair{p.string(), d.HexDigest()};
  };

  // Empty-string option handling.
  {
    DraftOverlay empty(false, schema, "", "");
    assert(!empty.Loaded());
    assert(empty.Sha256Hex().empty());
    empty.Finish();
  }
  rejects([&] { DraftOverlay(false, schema, "", std::string(64, 'a')); });

  // Valid 17-tensor overlay + empty SHA-256 accepted + exact refusal + SHA mismatch.
  auto [p17, sha17] = build("ov17.safetensors", bf16_names);
  {
    DraftOverlay ok(false, schema, p17, sha17);
    assert(ok.Loaded());
    assert(ok.Sha256Hex() == sha17);
    // Non-sequential / out-of-order read rejected.
    rejects([&] { ok.Find("mtp_norm.weight", 2, 2); });
    // Slice overrun rejected.
    rejects([&] { ok.Find("mtp_norm.weight", schema.at("mtp_norm.weight").Bytes(), 2); });
    for (const auto& name : bf16_names) {
      const size_t bytes = schema.at(name).Bytes();
      assert(ok.Find(name, 0, bytes) != nullptr);
    }
    // Repeated read rejected.
    rejects([&] { ok.Find("mtp_norm.weight", 0, 2); });
    ok.Finish();
  }
  {
    DraftOverlay ok_nosha(false, schema, p17, "");
    assert(ok_nosha.Loaded() && ok_nosha.Sha256Hex() == sha17);
    // Missing one tensor read fails Finish().
    for (size_t i = 0; i + 1 < bf16_names.size(); ++i) {
      assert(ok_nosha.Find(bf16_names[i], 0, schema.at(bf16_names[i]).Bytes()) != nullptr);
    }
    rejects([&] { ok_nosha.Finish(); });
  }
  rejects([&] { DraftOverlay(true, schema, p17, sha17); });
  rejects([&] { DraftOverlay(false, schema, p17, std::string(64, '0')); });
  rejects([&] { DraftOverlay(false, schema, p17, "not-hex"); });

  // Valid 18-tensor overlay with FP32 router_biases.
  auto names18 = bf16_names;
  names18.push_back(kBiasName);
  auto [p18, sha18] = build("ov18.safetensors", names18);
  {
    DraftOverlay ok18(false, schema, p18, sha18);
    assert(ok18.Loaded() && ok18.Sha256Hex() == sha18);
    for (const auto& name : names18) {
      assert(ok18.Find(name, 0, schema.at(name).Bytes()) != nullptr);
    }
    ok18.Finish();
  }

  // Wrong tensor count: 16 and 19.
  auto names16 = bf16_names;
  names16.pop_back();
  auto [p16, sha16] = build("ov16.safetensors", names16);
  rejects([&] { DraftOverlay(false, schema, p16, sha16); });

  auto names19 = names18;
  names19.push_back("mtp_layers.0.attention.indexer.wq_b.weight");
  auto [p19, sha19] = build("ov19.safetensors", names19);
  rejects([&] { DraftOverlay(false, schema, p19, sha19); });

  // Unexpected tensor name (17 tensors, last replaced with non-allowed tensor).
  auto names_bad = bf16_names;
  names_bad.back() = "mtp_layers.0.attention.indexer.wq_b.weight";
  auto [pbad, shabad] = build("ov_badname.safetensors", names_bad);
  rejects([&] { DraftOverlay(false, schema, pbad, shabad); });

  // Non-finite BF16 weight (Inf 0x7f80 and NaN 0x7fc0).
  for (uint16_t bad_bf16 : {uint16_t{0x7f80}, uint16_t{0x7fc0}}) {
    auto [pnf, shanf] = build("ov_nf_bf16.safetensors", bf16_names, [&](const std::string& name, std::vector<uint8_t>& slice) {
      if (name == "mtp_norm.weight") std::memcpy(slice.data(), &bad_bf16, 2);
    });
    rejects([&] { DraftOverlay(false, schema, pnf, shanf); });
  }

  // Non-finite FP32 router bias (Inf and NaN).
  for (float bad_f32 : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    auto [pnfb, shanfb] = build("ov_nf_bias.safetensors", names18, [&](const std::string& name, std::vector<uint8_t>& slice) {
      if (name == kBiasName) std::memcpy(slice.data(), &bad_f32, 4);
    });
    rejects([&] { DraftOverlay(false, schema, pnfb, shanfb); });
  }
}

// Charge every Huffman group as native, including the read pad, row
// headers and table. MXFP8 savings must cover even this worst case.
static void ExactPlan(const Layout& schema) {
  namespace h = crucible::nemochonk::kernels::huffman;
  uint64_t resident = kResident + kGdp*(3072+9216+4608)*4*sizeof(uint16_t);  // stacked filters
  uint64_t target = 0, draft = 0;
  int matrices = 0;
  for (const auto& [name,t] : schema) {
    if (!t.resident) continue;
    if (t.dtype!="BF16" || t.shape.size()!=2 || !name.ends_with(".weight")) continue;
    const auto key = name.substr(0,name.size()-7);
    const auto scale = schema.find(key+".qscale_weight");
    if (scale!=schema.end()) {
      resident -= Aligned(t.Bytes()) + Aligned(scale->second.Bytes());
      resident += Aligned(t.Bytes()/2*33/32);
      continue;
    }
    const bool project = LosslessProjection(key,t.shape[1]);
    assert(project == (key!="tok_embeddings" && !key.ends_with("_conv1d")));
    if (!project) continue;
    const auto groups = t.Bytes()/(2*h::kCols);
    assert(groups && groups<=h::kMaxRows && groups*2*h::kCols==t.Bytes());
    assert(key=="output" || groups<=9216);
    resident += Aligned(t.Bytes()+16)-Aligned(t.Bytes()) + Aligned(groups*sizeof(h::Row)) + sizeof(h::Packed::table);
    ++matrices;
    if (key.starts_with("mtp_layers.")) draft += t.Bytes();
    if (key.starts_with("layers.") && (t.shape[1]!=kWidth || t.shape[0]<1536)) target += t.Bytes();
  }
  assert(matrices==330 && target==679673856 && draft==13393920);
  assert(resident<=kResident);
}

int main(int argc, char** argv) {
  StreamFixture();
  ReadyEncodingFixture();
  VisionStreamFixture();
  StreamReads();
  ScalePacking<false>();
  ScalePacking<true>();
  // The plans of a build with 4,096 prompt rows. A wider pass needs larger text and vision buffers.
  constexpr uint64_t wide = kPromptRows-4096, text = wide*256*1024, images = text+wide*(kWidth+1)*4;
  assert(Reservation(1048576, true, false) == 68040439040ULL+text);
  assert(Reservation(1048576, false, false) == 60808622784ULL+text);
  assert(Reservation(1048576, true, true) == 71933318400ULL+images);
  assert(Reservation(1048576, false, true) == 64701502144ULL+images);
  constexpr uint64_t mib = 1ULL << 20;
  constexpr uint64_t saved=32ULL*(8*24*64*128 + 10*16896)*sizeof(float);
  constexpr uint64_t packed=32ULL*262144*sizeof(float);
  assert(Reservation(1)>=kResident+kTables+saved+31653888);
  assert(AdditionalReservation(1048576,1,true,2048)==(2048+64+65)*mib);
  for (int n=2; n<=kMaxSlots; ++n) {
    const int ctx=1048576;
    const uint64_t extra=uint64_t(n-1)*(272*mib)+64*mib+uint64_t(n)*(64ULL*ctx+mib);
    const uint64_t peer=saved+31653888+mib+3072*sizeof(float);
    assert(AdditionalReservation(ctx,n,false,0)>=uint64_t(n-1)*peer+packed);
    assert(AdditionalReservation(ctx,n,false,0)==extra);
    assert(AdditionalReservation(ctx,n,true,2048)==extra+(2048+32*n)*mib);
  }
  rejects([] { AdditionalReservation(0,2,false,0); });
  rejects([] { AdditionalReservation(4096,0,false,0); });
  rejects([] { AdditionalReservation(4096,kMaxSlots+1,false,0); });
  rejects([] { AdditionalReservation(4096,8,true,-1); });
  rejects([] { Reservation(0); });
  rejects([] { Reservation(1048577); });
  uint8_t scale = 255;
  rejects([&] { CheckScales("w1.weight_scale", &scale, 1); });
  float invalid = .7f;
  rejects([&] { CheckScales("wk.qscale_weight", reinterpret_cast<uint8_t*>(&invalid), 4); });
  const auto schema = Schema();
  ExactPlan(schema);
  assert(schema.size() == 60861);
  // BF16 ignores the trunk scale payload, not the MXFP4 expert scales or header checks.
  const auto raw = Schema(false, true);
  assert(raw.size() == schema.size());
  for (const auto& [key, t] : schema) {
    assert(raw.at(key).resident == (t.resident && !key.ends_with(".qscale_weight")));
    assert(raw.at(key).Bytes() == t.Bytes());
  }
  assert(schema.contains("layers.5.experts.511.w1.weight_scale"));
  assert(!schema.contains("layers.6.gate.weight"));
  assert(schema.at("layers.71.ffn.ffn.w1.weight").shape[0] == 12288);
  assert(schema.at("mtp_layers.0.attention.indexer.wq_b.qscale_weight").dtype == "F32");
  assert(schema.at("layers.0.attention.wk.weight").shape[0] == 9216);
  uint64_t total = 0, resident = 0, raw_resident = 0;
  for (const auto& [key, t] : schema) {
    total += t.Bytes();
    if (t.resident) resident += Aligned(t.Bytes());
    if (raw.at(key).resident) raw_resident += Aligned(t.Bytes());
  }
  assert(total == 63283851710ULL && resident == 59944695040ULL);
  assert(raw_resident < kResident && Reservation(1, true, false) >= raw_resident + kTables);
  DraftOverlayFixture(schema);
  const std::string good = R"({"x":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]}})";
  const Layout small{{"x", {"BF16", {2}}}};
  assert(ParseNemoHeader(good, small, 4).size() == 1);
  for (auto [before, after] : {std::pair{"[2]", "[3]"}, {"BF16", "F32"}, {"[0,4]", "[1,5]"},
                               {"[2]", "[18446744073709551615]"}, {"[2]", "[2],\"shape\":[2]"}, {"[0,4]", "[0,3]"}}) {
    auto bad = good;
    bad.replace(bad.find(before), std::strlen(before), after);
    rejects([&] { ParseNemoHeader(bad, small, 4); });
  }
  rejects([&] { ParseNemoHeader(good, small, 5); });
  rejects([&] { ParseNemoHeader(good.substr(0, good.size()-1) + "," + good.substr(1), small, 4); });
  rejects([&] { ParseIndex(R"({"weight_map":{"x":"../x"}})", small); });
  rejects([&] { ValidateParams(R"({"dim":3072,"dim":4})"); });
  if (argc == 2) {
    const std::string root = argv[1];
    auto params = ReadText(root + "/params.json");
    ValidateParams(params);
    params.replace(params.find("megatron"),8,"eagle");
    rejects([&] { ValidateParams(params); });
    const auto index = ParseIndex(ReadText(root + "/consolidated.safetensors.index.json"), schema);
    const uint64_t sizes[] = {19996504714ULL,19976059410ULL,19996831516ULL,3314456070ULL};
    size_t count = 0;
    for (int i = 0; i < 4; ++i) {
      File f(root + "/shard" + std::to_string(i+1) + ".head");
      auto entries = ParseNemoHeader(f.Header(), schema, sizes[i]);
      for (const auto& e : entries) assert(index.at(e.name) == i);
      count += entries.size();
    }
    assert(count == schema.size());
    std::cout << count << " pinned tensors verified\n";
  }
}
