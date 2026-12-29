// SPDX-License-Identifier: Apache-2.0
// Offline loader comparison. Generated scales only, with no HIP calls or uploads.
#include "engine/model/nemochonk/loader.h"
#include "engine/model/nemochonk/kernels/expert_scales.h"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>

using namespace crucible::nemochonk;
namespace es = kernels::expert_scales;
namespace {
constexpr int matrices = 3072, patterns = 32;
constexpr size_t bytes = es::kScalesPerMatrix;
struct Scratch {
  char name[32] = "scales.XXXXXXXX";
  Scratch() { Require(mkdtemp(name), "create private scale fixture"); }
  ~Scratch() { std::error_code ec; std::filesystem::remove_all(name,ec); }
};
}  // namespace

int main() try {
  Scratch dir;
  std::mt19937 gen(879);
  std::array<std::vector<uint8_t>,patterns> raw;
  std::array<std::vector<uint32_t>,patterns> expected;
  for (int p=0;p<patterns;++p) {
    auto& x=raw[p];
    x.resize(bytes);
    // Both palettes, occasional escapes and two matrices too large to stage.
    for (auto& v:x) v=p>=patterns-2 ? gen()%255 : gen()%149 ? 119+gen()%4 : 97;
    expected[p]=p%2 ? es::Pack<true>(kernels::w2::OrderScales(x)) : es::Pack<false>(x);
  }
  Layout schema;
  Index index;
  for (int shard=0;shard<4;++shard) {
    std::string header="{";
    for (int i=0;i<matrices;++i) {
      auto name=std::to_string(shard*matrices+i)+(i%2 ? ".w2.weight_scale" : ".w1.weight_scale");
      if (i) header+=',';
      header+='"'+name+R"(":{"dtype":"U8","shape":[)"+std::to_string(bytes)+
              R"(],"data_offsets":[)"+std::to_string(i*bytes)+','+std::to_string((i+1)*bytes)+"]}";
      schema.emplace(name,Tensor{"U8",{bytes},true});
      index.emplace(name,shard);
    }
    header+='}';
    const uint64_t size=header.size();
    std::ofstream out(std::string(dir.name)+"/"+Shard(shard),std::ios::binary);
    out.write(reinterpret_cast<const char*>(&size),sizeof(size));
    out.write(header.data(),header.size());
    for (int i=0;i<matrices;++i)
      out.write(reinterpret_cast<const char*>(raw[i%patterns].data()),bytes);
    out.close();
    Require(out.good(),"write generated scale shard");
  }
  ShardFiles files;
  for (int shard=0;shard<4;++shard)
    files[shard]=std::make_shared<File>(std::string(dir.name)+"/"+Shard(shard));
  // Preserve all four serial/reader passes. Then require successful
  // replay on the same descriptors after all fixture names disappear.
  for (int pass=0;pass<5;++pass) {
    const bool reuse=pass==4;
    const bool readers=pass==1 || pass==2 || reuse;
    if (reuse) for (int i=0;i<4;++i)
      Require(std::filesystem::remove(std::string(dir.name)+"/"+Shard(i)),"unlink generated shard");
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    size_t count=0,staged=0;
    Stream(dir.name,schema,index,[&](const std::string& name,size_t offset,const uint8_t* src,size_t n,size_t ready) {
      const auto& want=expected[count%patterns];
      Require(std::stoul(name)==count && offset==0 && n==bytes,"scale order or length");
      const bool fits=want.size()*4<=n;
      Require(ready==(readers && fits ? want.size()*4 : 0),"unexpected fallback");
      if (ready) {
        Require(!std::memcmp(src,want.data(),ready),"staged words differ");
        ++staged;
      } else {
        Require(!std::memcmp(src,raw[count%patterns].data(),n),"raw fallback modified");
        Require(es::PackMatrix(count%2,{src,n})==want,"serial words differ");
      }
      ++count;
    },kStage,[readers](const std::string& key,size_t offset,uint8_t* src,size_t n) -> size_t {
      Require(!offset && n==bytes,"split scale matrix");
      return readers ? es::StageMatrix(key.ends_with(".w2.weight_scale"),{src,n}) : 0;
    },reuse ? &files : nullptr);
    Require(count==4*matrices,"missing scale matrix");
    const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
    std::printf("PASS synthetic scales, %s, %zu matrices, %zu prepared, %.3f s\n",
                reuse ? "open descriptors" : readers ? "readers" : "serial",count,staged,seconds);
  }
} catch (const std::exception& e) {
  std::fprintf(stderr,"FAIL synthetic scales, %s\n",e.what());
  return 1;
}
