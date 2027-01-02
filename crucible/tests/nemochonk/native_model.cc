// SPDX-License-Identifier: Apache-2.0
// The whole network in its native mode against the scalar CPU reference, with the short pattern of short_model.py.
//   native_model reference DIR   Host build: write a synthetic checkpoint and the logits of the reference.
//   native_model check DIR       HIP build: read the same checkpoint and compare each logit row.
#include "../../engine/model/nemochonk/forward.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <random>

namespace {
using namespace crucible::nemochonk;

constexpr int kTokens=4096, kPrompt=20, kSteps=10, kDrafts=6, kLongPrompt=2100, kLongSteps=5, kSlots=4, kDraftKeys=256;

// The token at each position. All sequences share it, so each row at a position must give the same logits.
int Token(int pos) { return int((uint32_t(pos)*2654435761u+12345u)>>7)%kTokens; }
std::vector<int> Tokens(int pos,int count) {
  std::vector<int> ids(count);
  for (int i=0;i<count;++i) ids[i]=Token(pos+i);
  return ids;
}

// The state after a long prompt. Attention selects 2,048 keys there. A random state replaces the prompt pass.
std::vector<uint8_t> LongState(const Network& net) {
  std::vector<uint8_t> state(net.SnapshotBytes(kLongPrompt,false));
  std::mt19937 rng(11);
  std::normal_distribution<float> normal;
  auto* gdp=reinterpret_cast<float*>(state.data());
  const size_t head=kBank+kWidth*sizeof(float);
  for (size_t i=0;i<head/sizeof(float);++i) gdp[i]=RoundBf(.1f*normal(rng));
  const size_t row=dsa_row_bytes(false);
  for (size_t r=0;head+r*row<state.size();++r) {
    // K and V in BF16 or MXFP8 codes, and the index key: all bytes below 0x7f give finite values.
    for (size_t i=0;i<row;++i) state[head+r*row+i]=uint8_t(rng()&0x3f);
  }
  return state;
}

struct Name { std::string sequence; int pos; auto operator<=>(const Name&) const=default; };
constexpr MoeRoute kWideRoute{12,true,false};

#ifndef __HIPCC__
// Weights with the format rules and about the scale of a trained checkpoint.
class Checkpoint {
 public:
  explicit Checkpoint(const std::string& root) : root_(root) {
    std::normal_distribution<float> normal;
    for (auto& v:normal_) v=normal(rng_);
    const auto schema=Schema();
    std::vector<std::string> names;
    for (const auto& [name,t]:schema) names.push_back(name);
    std::sort(names.begin(),names.end());
    std::array<std::string,4> headers;
    std::array<uint64_t,4> size{};
    std::map<std::string,std::pair<int,uint64_t>> place;
    std::string index;
    for (size_t i=0;i<names.size();++i) {
      const int shard=i%4;
      const auto& t=schema.at(names[i]);
      std::string shape;
      for (auto d:t.shape) shape+=(shape.empty() ? "" : ",")+std::to_string(d);
      headers[shard]+=(headers[shard].empty() ? "{\"" : ",\"")+names[i]+"\":{\"dtype\":\""+t.dtype+"\",\"shape\":["+shape+
          "],\"data_offsets\":["+std::to_string(size[shard])+","+std::to_string(size[shard]+t.Bytes())+"]}";
      index+=(index.empty() ? "\"" : ",\"")+names[i]+"\":\""+Shard(shard)+"\"";
      place[names[i]]={shard,size[shard]};
      size[shard]+=t.Bytes();
    }
    Text("params.json","{}");
    Text("consolidated.safetensors.index.json","{\"metadata\":{},\"weight_map\":{"+index+"}}");
    for (int i=0;i<4;++i) {
      headers[i]+="}";
      const uint64_t length=headers[i].size();
      fd_[i]=open((root_+"/"+Shard(i)).c_str(),O_CREAT|O_TRUNC|O_RDWR,0600);
      base_[i]=8+length;
      Require(fd_[i]>=0 && !ftruncate(fd_[i],off_t(base_[i]+size[i])),"cannot create the checkpoint");
      Put(i,&length,8,0);
      Put(i,headers[i].data(),length,8);
    }
    for (const auto& name:names) Fill(name,schema,place);
    for (int fd:fd_) close(fd);
  }
 private:
  void Text(const std::string& name,const std::string& text) {
    auto* f=std::fopen((root_+"/"+name).c_str(),"w");
    Require(f && std::fwrite(text.data(),1,text.size(),f)==text.size() && !std::fclose(f),"cannot write the checkpoint");
  }
  void Put(int shard,const void* data,size_t bytes,uint64_t at) {
    Require(pwrite(fd_[shard],data,bytes,off_t(at))==ssize_t(bytes),"cannot write the checkpoint");
  }
  static uint16_t Bits(float v) { return uint16_t(std::bit_cast<uint32_t>(RoundBf(v))>>16); }
  void Fill(const std::string& name,const Layout& schema,const std::map<std::string,std::pair<int,uint64_t>>& place) {
    const auto& t=schema.at(name);
    if (schema::IsVisionTensor(name) || name.ends_with(".qscale_weight")) return;
    auto put=[&](const std::string& key,const void* data,size_t bytes) {
      const auto [shard,offset]=place.at(key);
      Put(shard,data,bytes,base_[shard]+offset);
    };
    if (t.dtype=="U8") {
      std::vector<uint8_t> data(t.Bytes());
      const bool w1=name.find(".w1.")!=std::string::npos;
      for (auto& v:data) v=name.ends_with("_scale") ? uint8_t((w1 ? 121 : 120)+rng_()%3-1) : uint8_t(rng_());
      return put(name,data.data(),data.size());
    }
    if (t.dtype=="F32") {
      std::vector<float> bias(kExperts);
      for (auto& v:bias) v=.05f*normal_[rng_()%normal_.size()];
      return put(name,bias.data(),bias.size()*sizeof(float));
    }
    if (t.shape.size()==1 || t.shape[1]==4) {
      std::vector<uint16_t> data(t.Bytes()/2);
      for (auto& w:data) {
        const float z=normal_[rng_()%normal_.size()];
        w=Bits(name.ends_with("_logit") ? z : name.ends_with(".A_log") ? -4+z : name.ends_with(".dt_bias") ? -1+z :
               name.ends_with(".bias") ? .05f*z : t.shape.size()==2 ? .5f*z :
               // The large scale makes the draft sure of its tokens, so it proposes long windows.
               name=="mtp_norm.weight" ? 30+3*z : 1+.1f*z);
      }
      return put(name,data.data(),data.size()*2);
    }
    const bool table=name=="tok_embeddings.weight";
    const size_t n=table ? kTokens : t.shape[0], k=t.shape[1];
    // Small updates of the residual keep the network well conditioned, like a trained one. With large updates, a value on
    // the other side of a rounding step grows from layer to layer and hides real errors.
    const bool update=name.ends_with(".wo.weight") || name.ends_with(".w2.weight") || name.ends_with("_up_proj.weight");
    const float gain=(table ? 1.f : name=="output.weight" ? 3.f : update ? .125f : 1.f)/(table ? 1.f : std::sqrt(float(k)));
    std::vector<uint16_t> data(n*k);
    std::vector<float> scales;
    const auto scale=name.substr(0,name.size()-6)+"qscale_weight";
    if (schema.contains(scale)) scales.resize(n*k/32);
    for (size_t r=0;r<n;++r) {
      const size_t start=rng_(), step=rng_()|1;
      for (size_t i=0;i<k;++i) data[r*k+i]=Bits(gain*normal_[(start+i*step)%normal_.size()]);
      if (scales.empty()) continue;
      for (size_t i=0;i<k;i+=32) {
        float peak=0;
        for (size_t j=0;j<32;++j) peak=std::max(peak,std::abs(UnpackBf(data[r*k+i+j])));
        const float s=scales[(r*k+i)/32]=std::exp2(std::ceil(std::log2(peak/448)));
        for (size_t j=0;j<32;++j) {
          auto& w=data[r*k+i+j];
          w=Bits(linear_detail::as_mxfp8(UnpackBf(w),s));
        }
      }
    }
    put(name,data.data(),data.size()*2);
    if (!scales.empty()) put(scale,scales.data(),scales.size()*sizeof(float));
  }
  std::string root_;
  std::mt19937_64 rng_{5};
  std::vector<float> normal_=std::vector<float>(1<<20);
  std::array<int,4> fd_{};
  std::array<uint64_t,4> base_{};
};

// A small DFlash2 drafter with random weights. It reads the network after each block: a recurrent layer after a dense and
// after an expert layer, attention after a recurrent layer, and the final row.
void Drafter(const std::string& root) {
  std::filesystem::create_directories(root);
  constexpr int kQuery=512, kKeys=256, kDepth=512, kRank=32, kConv=2*4*kWidth/16;
  std::vector<std::pair<std::string,std::vector<int>>> tensors{
      {"candidate_selector.hidden_projection.weight",{kRank,kWidth}}, {"candidate_selector.predecessor_codebook",{kVocab,kRank}},
      {"candidate_selector.successor_codebook",{kVocab,kRank}}, {"hidden_norm.weight",{kWidth}}, {"norm.weight",{kWidth}},
      {"fc.weight",{kWidth,kNemoBlocks*kWidth}}};
  const std::string l="layers.0.";
  for (const char* side:{"attention_conv","mlp_conv"}) {
    tensors.push_back({l+side+".base_kernel",{2,4,kWidth}});
    tensors.push_back({l+side+".kernel_projection.weight",{kConv,kWidth}});
  }
  for (const char* norm:{"input_layernorm","post_attention_layernorm"}) tensors.push_back({l+norm+".weight",{kWidth}});
  for (const char* norm:{"q_norm","k_norm"}) tensors.push_back({l+"self_attn."+norm+".weight",{128}});
  tensors.push_back({l+"self_attn.q_proj.weight",{kQuery,kWidth}});
  for (const char* p:{"k_proj","v_proj"}) tensors.push_back({l+"self_attn."+p+".weight",{kKeys,kWidth}});
  tensors.push_back({l+"self_attn.o_proj.weight",{kWidth,kQuery}});
  for (const char* p:{"gate_proj","up_proj"}) tensors.push_back({l+"mlp."+p+".weight",{kDepth,kWidth}});
  tensors.push_back({l+"mlp.down_proj.weight",{kWidth,kDepth}});
  std::string header, blocks;
  std::vector<uint16_t> data;
  std::mt19937 rng(9);
  std::normal_distribution<float> normal;
  for (const auto& [name,shape]:tensors) {
    std::string dims;
    size_t count=1;
    for (int d:shape) dims+=(dims.empty() ? "" : ",")+std::to_string(d), count*=size_t(d);
    const size_t begin=data.size()*2;
    const bool norm=shape.size()==1;
    const float gain=shape.size()==3 ? .25f : 1/std::sqrt(float(shape.back()));
    for (size_t i=0;i<count;++i) data.push_back(uint16_t(std::bit_cast<uint32_t>(RoundBf(norm ? 1+.1f*normal(rng) : gain*normal(rng)))>>16));
    header+=(header.empty() ? "{\"" : ",\"")+name+"\":{\"dtype\":\"BF16\",\"shape\":["+dims+"],\"data_offsets\":["+std::to_string(begin)+","+
        std::to_string(data.size()*2)+"]}";
  }
  header+="}";
  for (int i=0;i<kNemoBlocks;++i) blocks+=(i ? "," : "")+std::to_string(i);
  auto write=[&](const std::string& name,std::initializer_list<std::span<const char>> parts) {
    auto* f=std::fopen((root+"/"+name).c_str(),"wb");
    Require(f,"cannot write the drafter");
    for (auto part:parts) Require(std::fwrite(part.data(),1,part.size(),f)==part.size(),"cannot write the drafter");
    Require(!std::fclose(f),"cannot write the drafter");
  };
  const uint64_t length=header.size();
  write("model.safetensors",{{reinterpret_cast<const char*>(&length),8},header,{reinterpret_cast<const char*>(data.data()),data.size()*2}});
  // The multiplier makes the drafter sure enough of its tokens for deep trees.
  const std::string config=R"({"architectures":["DFlash2DraftModel"],"hidden_size":3072,"intermediate_size":512,"num_hidden_layers":1,
"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"hidden_act":"silu","rms_norm_eps":1e-06,
"rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},"max_position_embeddings":1048576,"attention_bias":false,
"tie_word_embeddings":false,"sliding_window":64,"layer_types":["sliding_attention"],"num_target_layers":)"+std::to_string(kNemoBlocks)+
      R"(,"vocab_size":)"+std::to_string(kVocab)+R"(,"dflash_config":{"block_size":16,"conv_group_size":16,"conv_kernel_size":4,
"is_causal":false,"mask_token_id":999,"output_multiplier":3,"selector_rank":32,"selector_top_k":32,"tap_mode":"block_readout",
"target_layer_ids":[)"+blocks+"]}}";
  write("config.json",{config});
}

void Reference(const std::string& root) {
  std::filesystem::create_directories(root);
  Checkpoint{root};
  Drafter(root+"/dflash");
  Network net(root,kLongPrompt+64);
  net.Configure(1,false);
  net.LoadDFlash(root+"/dflash",true);
  auto* out=std::fopen((root+"/reference.bin").c_str(),"wb");
  Require(out,"cannot write the reference");
  auto row=[&](const char* sequence,int pos) {
    const auto logits=net.Logits(0);
    Require(std::fwrite(logits.data(),sizeof(float),kVocab,out)==size_t(kVocab),"cannot write the reference");
    std::printf("reference %s %d\n",sequence,pos);
  };
  auto step=[&](const char* sequence,int pos) {
    const int id=Token(pos);
    net.Target({&id,1},pos,1);
    row(sequence,pos);
    net.Commit({&id,1},pos,false);
  };
  net.Reset();
  const auto ids=Tokens(0,kPrompt);
  net.Prefill(ids,0,1,false);
  row("prompt",kPrompt-1);
  for (int i=0;i<kSteps;++i) step("text",kPrompt+i);
  DFlashKvSnapshot drafter;
  Require(net.SaveDFlash(0,drafter) && drafter.end==kPrompt+kSteps && drafter.kv_dim==kDraftKeys,"no drafter state");
  net.WithRoutes({&kWideRoute,1},[&] { step("route",kPrompt+kSteps); });
  auto state=LongState(net);
  net.Transfer(kLongPrompt,state.data(),true,false);
  for (int i=0;i<kLongSteps;++i) step("long",kLongPrompt+i);
  // The first draft token at each position. The draft layer has its own history.
  net.Reset();
  net.Prefill(ids,0,1,true);
  for (int i=0;i<kDrafts;++i) {
    const int pos=kPrompt+i, id=Token(pos), draft=net.Propose(id,pos,1)[0];
    Require(std::fwrite(&draft,sizeof draft,1,out)==1,"cannot write the reference");
    std::printf("reference draft %d: token %d\n",pos,draft);
    net.Target({&id,1},pos,1);
    net.Commit({&id,1},pos,true);
  }
  for (const auto& rows:{drafter.k,drafter.v})
    Require(std::fwrite(rows.data(),sizeof(uint16_t),rows.size(),out)==rows.size(),"cannot write the reference");
  Require(!std::fclose(out),"cannot write the reference");
}
#else
struct Check {
  // A BF16 value on the other side of a rounding step changes all later roundings, and another order of FP32 additions is
  // enough for that. Two correct builds of this network differ by a median KL of 0.0008. One lost expert in one layer, the
  // smallest wiring fault that was tried, gives 0.011. A near tie between two experts can raise a single row.
  static constexpr double kMedianLimit=3e-3, kRowLimit=5e-2;
  std::map<Name,std::vector<float>> reference, first;
  std::array<int,kDrafts> drafts;
  std::vector<uint16_t> drafter;  // The keys of the drafter for all rows, and then the values.
  std::vector<double> levels[2];  // The KL of each position: short and long context.
  int rows=0;
  bool ok=true;

  explicit Check(const std::string& root) {
    auto* in=std::fopen((root+"/reference.bin").c_str(),"rb");
    Require(in,"run the reference first");
    auto read=[&](const char* sequence,int pos) {
      auto& row=reference[{sequence,pos}];
      row.resize(kVocab);
      Require(std::fread(row.data(),sizeof(float),kVocab,in)==size_t(kVocab),"short reference");
    };
    read("prompt",kPrompt-1);
    for (int i=0;i<kSteps;++i) read("text",kPrompt+i);
    read("route",kPrompt+kSteps);
    for (int i=0;i<kLongSteps;++i) read("long",kLongPrompt+i);
    Require(std::fread(drafts.data(),sizeof drafts,1,in)==1,"short reference");
    drafter.resize(2*(kPrompt+kSteps)*kDraftKeys);
    Require(std::fread(drafter.data(),sizeof(uint16_t),drafter.size(),in)==drafter.size(),"short reference");
    std::fclose(in);
  }
  void Fail(const char* pass,const Name& name,const char* what,double value) {
    ok=false;
    std::printf("FAIL %s, %s %d: %s %g\n",pass,name.sequence.c_str(),name.pos,what,value);
  }
  // KL from the reference in nats. The rows of one position must also be equal to the bit in each kind of pass.
  void Row(const char* pass,const Name& name,std::span<const float> got,int greedy) {
    const auto& want=reference.at(name);
    double sp=0, sq=0, diff=0;
    const int best=int(std::max_element(got.begin(),got.end())-got.begin());
    for (int i=0;i<kVocab;++i) {
      const double x=double(want[i])-want[best], y=double(got[i])-got[best], w=std::exp(x);
      sp+=w, sq+=std::exp(y), diff+=w*(x-y);
    }
    const double kl=diff/sp+std::log(sq/sp);
    ++rows;
    if (!(kl<=kRowLimit)) Fail(pass,name,"KL from the reference",kl);
    if (greedy>=0 && greedy!=best) Fail(pass,name,"the screened winner is not the best logit",greedy);
    auto [it,added]=first.try_emplace(name,got.begin(),got.end());
    if (added) levels[name.sequence=="long"].push_back(kl);
    if (!added && std::memcmp(it->second.data(),got.data(),got.size_bytes()))
      Fail(pass,name,"other bits than the first pass, KL",kl);
    std::printf("%s, %s %d: KL %.3g\n",pass,name.sequence.c_str(),name.pos,kl);
  }
  // The keys and values that the drafter made from its five taps, as the cosine to the reference. The drafter has 4-bit
  // weights here and BF16 in the reference: that gives 0.985. One tap of five from the layer before gives 0.72.
  void Drafter(const DFlashKvSnapshot& got) {
    double worst=1;
    for (int part:{0,1}) for (int pos=0;pos<got.end;++pos) {
      const auto *x=(part ? got.v : got.k).data()+pos*kDraftKeys, *y=drafter.data()+(part*(kPrompt+kSteps)+pos)*kDraftKeys;
      double xx=0, xy=0, yy=0;
      for (int i=0;i<kDraftKeys;++i) {
        const double a=UnpackBf(x[i]), b=UnpackBf(y[i]);
        xx+=a*a, xy+=a*b, yy+=b*b;
      }
      worst=std::min(worst,xy/std::sqrt(xx*yy));
    }
    std::printf("drafter state, %d rows: smallest cosine to the reference %.4f\n",got.end,worst);
    if (!(worst>.97)) Fail("drafter",{"text",got.end},"cosine",worst);
  }
  int Finish() {
    for (auto& kl:levels) {
      std::sort(kl.begin(),kl.end());
      const double median=kl[kl.size()/2];
      ok&=median<=kMedianLimit;
      std::printf("%s context: median KL %.3g, largest %.3g nats at %zu positions (median limit %g)\n",
                  &kl==levels ? "short" : "long",median,kl.back(),kl.size(),kMedianLimit);
    }
    std::printf("%s native network: %d rows\n",ok ? "PASS" : "FAIL",rows);
    return !ok;
  }
};

// Windows and draft trees of the DFlash2 path over the native weights. Two slots with the same text must stay equal to the
// bit: the logits, the state of the network and the state of the drafter, whatever the shape of their passes.
void CheckDFlash(Network& net,Check& check,const std::string& root,std::span<uint8_t> state) {
  setenv("CRUCIBLE_DRAFT_CHAIN","adaptive=0,ragged=0",1);  // Always the largest tree and uniform 8-row two-slot batch.
  net.LoadDFlash(root+"/dflash",true);
  net.Select(0);
  net.SetRace({0,0,0,true});
  net.Reset();
  net.Prefill(Tokens(0,kPrompt),0,1,false);
  std::vector<uint8_t> rebuilt(state.size());
  net.Transfer(kPrompt,rebuilt.data(),false,false);
  Require(std::equal(rebuilt.begin(),rebuilt.end(),state.begin()),"DFlash changed the target prompt snapshot");
  check.Row("dflash prompt",{"prompt",kPrompt-1},net.Logits(0),-1);
  net.Select(1);
  net.SetRace({0,0,0,true});
  net.Transfer(kPrompt,state.data(),true,false);
  Require(net.CopyDFlash(1,0),"cannot copy the drafter state");
  int pos=kPrompt;
  auto equal=[&](const char* pass) {
    DFlashKvSnapshot a, b;
    Require(net.SaveDFlash(0,a) && net.SaveDFlash(1,b),"no drafter state");
    if (a.end!=pos || b.end!=pos || a.k!=b.k || a.v!=b.v) check.Fail(pass,{"text",pos},"the drafter states differ, rows",a.end);
    return a;
  };
  for (int slot:{0,1}) {
    auto ids=Tokens(pos,6);
    for (int i=0;i<(slot ? 3 : 10);++i) ids.push_back(i);
    const DecodeRow row{slot,ids[0],pos,0,false,std::span<const int>(ids).subspan(1)};
    net.DecodeBatchWide({&row,1},[&](int,int,std::span<const int> input,DFlashTreeFork) {
      Require(input.size()==ids.size(),"the window lost rows");
      const std::vector<int> greedy(net.Greedy().begin(),net.Greedy().end());
      for (int i=0;i<6;++i) check.Row(slot ? "dflash, 9 rows" : "dflash, 16 rows",{"text",pos+i},net.Logits(i),greedy.at(i));
      return 6;
    });
  }
  pos+=6;
  check.Drafter(equal("dflash windows"));
  auto same=[&](const char* pass,std::span<const float> a,const std::vector<float>& b) {
    ++check.rows;
    if (!std::equal(a.begin(),a.end(),b.begin(),b.end())) check.Fail(pass,{"text",pos},"other bits in row",0);
  };
  // The tree ends on its deepest side branch. The same tokens in a plain window of the other slot are the reference.
  for (int nodes:{15,7}) {
    const char* pass=nodes>7 ? "dflash tree, 16 rows" : "dflash tree, 8 rows";
    std::vector<int> path;
    std::vector<std::vector<float>> logits;
    const DecodeRow drafted{0,Token(pos),pos,nodes};
    net.DecodeBatchWide({&drafted,1},[&](int,int,std::span<const int> input,DFlashTreeFork fork) {
      int leaf=0, deepest=0;
      int8_t rows[kDFlashMaxBlock];
      for (int r=1;r<int(input.size());++r) if (fork.Lateral(r) && fork.Path(r,rows)>deepest) deepest=fork.Path(leaf=r,rows);
      std::printf("%s: %zu rows, side branch of depth %d\n",pass,input.size(),deepest);
      if (int(input.size())!=nodes+1 || deepest<2) check.Fail(pass,{"text",pos},"depth of the side branch",deepest);
      fork.Path(leaf,rows);
      for (int d=0;d<=deepest;++d) {
        path.push_back(input[rows[d]]);
        const auto row=net.Logits(rows[d]);
        logits.emplace_back(row.begin(),row.end());
      }
      return leaf+1;
    });
    const DecodeRow plain{1,path[0],pos,0,false,std::span<const int>(path).subspan(1)};
    net.DecodeBatchWide({&plain,1},[&](int,int,std::span<const int>,DFlashTreeFork) {
      for (size_t i=0;i<path.size();++i) same(pass,net.Logits(int(i)),logits[i]);
      return int(path.size());
    });
    pos+=int(path.size());
    equal(pass);
  }
  // One draft pass and one target pass for both slots.
  const DecodeRow both[]={{0,Token(pos),pos,7},{1,Token(pos),pos,7}};
  std::vector<int> tokens;
  std::vector<std::vector<float>> logits;
  net.DecodeBatchWide(both,[&](int index,int offset,std::span<const int> input,DFlashTreeFork) {
    if (!index) tokens.assign(input.begin(),input.end());
    if (input.size()!=8 || !std::equal(input.begin(),input.end(),tokens.begin(),tokens.end()))
      check.Fail("dflash, two slots",{"text",pos},"other drafts, rows",double(input.size()));
    for (size_t i=0;i<input.size();++i) {
      const auto row=net.Logits(offset+int(i));
      if (!index) logits.emplace_back(row.begin(),row.end());
      else same("dflash, two slots",row,logits.at(i));
    }
    return int(input.size());
  });
  pos+=int(tokens.size());
  equal("dflash, two slots");
}

struct Window { int slot, right, wrong; };  // Rows with the text, and then rejected rows.

// Exercise the direct caller, including publishing a fresh prior after a
// snapshot restore. Check a cold start, a pair of donors, then a different donor on replay.
void CheckC4(Network& net,Check& check) {
  if (!BudgetC4(kSlots,net.DecodeRows(),TuneNemoRows())) return;
  net.Select(0);
  net.Reset();
  net.Prefill(Tokens(0,kPrompt),0,1,true);
  std::vector<uint8_t> state(net.SnapshotBytes(kPrompt,true));
  net.Transfer(kPrompt,state.data(),false,true);
  for (int slot=0;slot<kSlots;++slot) {
    net.Select(slot);
    net.SetRace({0,0,0,true});
    net.Transfer(kPrompt,state.data(),true,true);
  }
  C4Budget budget;
  for (int step=0;step<5;++step) {
    const int pos=kPrompt+step;
    std::array<DecodeRow,kSlots> rows{};
    const int lookup[]={Token(pos+1),Token(pos+2)};
    for (int i=0;i<kSlots;++i) {
      const int slot=(i+step)%kSlots;
      rows[i]={slot,Token(pos),pos,step ? 3 : 0,true};
      if (step==2 || step==3) {
        rows[i].budgeted=true;
        rows[i].c4_rate=(slot+step)%2 ? 20 : 90;
        if (step==3 && slot==1) {
          rows[i].depth=0;
          rows[i].lookup=lookup;
        }
      }
    }
    int total=0;
    net.DecodeBatch(rows,[&](int i,int offset,std::span<const int> input,TreeFork) {
      const int slot=rows[i].slot;
      int expected=step ? 2 : 1;
      if (wave8::redistribute && step==2) expected=slot%2 ? 1 : 3;
      if (wave8::redistribute && step==3) expected=slot==3 ? 3 : slot==2 ? 1 : 2;
      if constexpr (wave9::lead) {
        const auto& r=rows[i];
        const bool cold=r.budgeted && r.c4_rate<35;
        const int cap=!r.lookup.empty() ? 2 : cold ? 1 : r.depth+1;
        Require(offset==total && !input.empty() && int(input.size())<=cap && input.front()==r.token,
                "wrong packed C4 prefix");
        if (!r.lookup.empty()) Require(input.size()==2 && input[1]==lookup[0],"C4 lookup lost");
      } else Require(offset==total && int(input.size())==expected,"wrong C4 draft budget");
      total+=int(input.size());
      const auto greedy=net.Greedy();
      const int best=greedy.empty() ? -1 : greedy[offset];
      check.Row(step ? "C4 MTP" : "C4 prior",{"text",pos},net.Logits(offset),best);
      return 1;  // Reject the draft, then replay the correct next root.
    });
    if constexpr (wave9::lead) budget.Commit(total);
    else Require(total==(step ? 8 : 4),"incomplete C4 pass");
  }
}

int Compare(const std::string& root) {
  Check check(root);
  Network net(root,kLongPrompt+64);
  net.Configure(kSlots,false);
  CheckC4(net,check);
  std::array<int,kSlots> at{};
  auto restore=[&](int slot,int pos,std::span<uint8_t> state) {
    net.Select(slot);
    net.SetRace({0,0,0,true});
    net.Transfer(pos,state.data(),true,false);
    at[slot]=pos;
  };
  net.Select(0);
  net.Reset();
  net.Prefill(Tokens(0,kPrompt),0,1,false);
  check.Row("prompt",{"prompt",kPrompt-1},net.Logits(0),-1);
  std::vector<uint8_t> state(net.SnapshotBytes(kPrompt,false));
  net.Transfer(kPrompt,state.data(),false,false);
  for (int slot=0;slot<kSlots;++slot) restore(slot,kPrompt,state);
  auto decode=[&](const char* pass,const char* sequence,std::vector<Window> windows,MoeRoute route={}) {
    std::vector<std::vector<int>> input;
    std::vector<DecodeRow> rows;
    for (const auto& w:windows) {
      auto ids=Tokens(at[w.slot],w.right);
      for (int i=0;i<w.wrong;++i) ids.push_back((Token(at[w.slot]+w.right+i)+1)%kTokens);
      input.push_back(std::move(ids));
    }
    for (size_t i=0;i<windows.size();++i)
      rows.push_back({windows[i].slot,input[i][0],at[windows[i].slot],0,false,std::span<const int>(input[i]).subspan(1),route});
    net.DecodeBatch(rows,[&](int index,int offset,std::span<const int>,TreeFork) {
      const auto& w=windows[index];
      const std::vector<int> greedy(net.Greedy().begin(),net.Greedy().end());
      for (int i=0;i<w.right;++i)
        check.Row(pass,{sequence,at[w.slot]+i},net.Logits(offset+i),greedy.empty() ? -1 : greedy[offset+i]);
      return w.right;
    });
    for (const auto& w:windows) at[w.slot]+=w.right;
  };
  decode("C4, eight rows","text",{{3,1,1},{0,2,0},{2,2,0},{1,1,1}});
  for (int slot=0;slot<kSlots;++slot) restore(slot,kPrompt,state);
  for (int i=0;i<2;++i) decode("one row","text",{{0,1,0}});
  decode("window 4","text",{{1,2,2}});
  decode("window 8","text",{{1,5,3}});
  decode("two slots, 7 rows","text",{{2,3,0},{3,2,2}});
  decode("three slots, 16 rows","text",{{1,3,3},{2,2,2},{3,6,0}});
  decode("one row after batches","text",{{2,1,0}});
  // A draft tree with the text on a side branch: the commit must follow rows 0, 4 and 5, not the spine.
  TreeWindow tree;
  const auto text=Tokens(at[0],3);
  tree.tokens[0]=text[0];
  for (int i=1;i<4;++i) tree.Append((text[0]+i)%kTokens);
  tree.Add(0,text[1]);
  tree.Add(4,text[2]);
  net.Select(0);
  net.VerifyTree(at[0],tree,{},[&](int,int,std::span<const int>,TreeFork) {
    const std::vector<int> greedy(net.Greedy().begin(),net.Greedy().end());
    for (int i=0;i<3;++i) {
      const int row=i ? 3+i : 0;
      check.Row("tree, 6 rows",{"text",at[0]+i},net.Logits(row),greedy[row]);
    }
    return 6;
  });
  at[0]+=3;
  decode("one row after the tree","text",{{0,1,0}});
  decode("route","route",{{1,1,0}},kWideRoute);
  // The draft layer proposes the window. Its head has 4 bits, so some of its tokens differ from the reference. A fault in
  // its layer would change almost all of them.
  net.Select(0);
  net.Reset();
  net.Prefill(Tokens(0,kPrompt),0,1,true);
  int same=0;
  size_t widest=0;
  for (int i=0;i<kDrafts;++i) {
    const int pos=kPrompt+i;
    const DecodeRow drafted{0,Token(pos),pos,kTreeDepth,true};
    net.DecodeBatch({&drafted,1},[&](int,int,std::span<const int> input,TreeFork) {
      std::printf("draft %d: %zu rows, token %d, reference %d\n",pos,input.size(),input.size()>1 ? input[1] : -1,check.drafts[i]);
      widest=std::max(widest,input.size());
      same+=input.size()>1 && input[1]==check.drafts[i];
      check.Row("drafted window",{"text",pos},net.Logits(0),net.Greedy()[0]);
      return 1;
    });
  }
  if (2*same<kDrafts) check.Fail("draft layer",{"text",kPrompt},"tokens like the reference:",same);
  if (widest<4) check.Fail("draft layer",{"text",kPrompt},"rows of the widest window:",double(widest));
  CheckDFlash(net,check,root,state);
  state=LongState(net);
  for (int slot:{0,1}) restore(slot,kLongPrompt,state);
  decode("one row, long","long",{{0,1,0}});
  decode("window 4, long","long",{{1,3,1}});
  decode("two slots, long","long",{{0,3,1},{1,2,1}});
  net.Synchronize();
  return check.Finish();
}
#endif
}  // namespace

int main(int argc,char** argv) {
  try {
    const std::string mode=argc==3 ? argv[1] : "";
#ifdef __HIPCC__
    if (mode=="check") return Compare(argv[2]);
#else
    if (mode=="reference") return Reference(argv[2]), 0;
#endif
    std::fprintf(stderr,"usage: native_model reference|check DIRECTORY\n");
  } catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
  }
  return 1;
}
