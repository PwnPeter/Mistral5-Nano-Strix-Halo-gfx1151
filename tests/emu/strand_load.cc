// SPDX-License-Identifier: Apache-2.0
// Isolate CPU encoding from disk, HIP upload and model startup. Alternate
// the two encoders over identical synthetic GDP K and shared W1 tensors.
#include "engine/model/nemochonk/kernels/strand.h"
#include <chrono>
#include <cstdio>
#include <random>

namespace s=crucible::nemochonk::kernels::strand;
namespace f=crucible::nemochonk::kernels::format;

static void Compare(bool mx,unsigned rows) {
  constexpr unsigned k=3072;
  std::mt19937 rng(7929);
  std::normal_distribution<float> normal(0,.01f);
  std::vector<uint16_t> input(size_t(rows)*k);
  for (auto& v:input) v=f::Bfloat(normal(rng));
  const std::vector<float> scales(input.size()/32,0x1p-13f);
  std::vector<double> times[2];
  for (int i=0;i<6;++i) {
    auto measure=[&]<bool Fast>() {
      auto src=input;
      const auto begin=std::chrono::steady_clock::now();
      if (mx) s::RoundMx8<Fast>(src,scales);
      auto encoded=s::Pack<Fast>(src,k,mx);
      times[Fast].push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());
      return encoded;
    };
    const auto first=i%2 ? measure.template operator()<true>() : measure.template operator()<false>();
    const auto last=i%2 ? measure.template operator()<false>() : measure.template operator()<true>();
    if (first!=last) throw std::runtime_error("strand bytes differ");
  }
  for (auto& t:times) std::sort(t.begin(),t.end());
  std::printf("PASS synthetic %s %ux%u, equal bytes, single-thread median of 6 in ms: control %.2f grouped %.2f\n",
              mx ? "MXFP8" : "BF16",rows,k,(times[0][2]+times[0][3])/2,(times[1][2]+times[1][3])/2);
}
static void CheckFused() {
  std::mt19937 rng(9246);
  constexpr float grid[]={0x1p-120f,0x1p-13f,0x1p-7f,0.5f,1.f,0x1p110f};
  for (unsigned k:{768u,1536u,3072u,4096u,12288u}) {
    std::vector<uint16_t> input(17*k);
    std::vector<float> scales(input.size()/32);
    for (size_t t=0;t<scales.size();++t) {
      scales[t]=grid[t%std::size(grid)];
      for (int j=0;j<32;++j)
        input[32*t+j]=f::Bfloat(scales[t]*std::ldexp(float(int(rng()%2049)-1024),-(j%18)));
      input[32*t]=0x8000;
      input[32*t+1]=1;
      input[32*t+2]=0x807f;
    }
    const auto saved=input;
    auto values=input;
    s::RoundMx8<false>(values,scales);
    const auto ref=s::Pack<false>(values,k,true);
    for (unsigned jobs:{1u,2u,4u}) {
      auto fused=s::PackMx8(input,scales,k,jobs);
      if (fused!=ref || s::PackMx8<true,false>(input,scales,k,jobs)!=ref ||
          s::PackMx8<true,true>(input,scales,k,jobs)!=ref || s::Unpack(fused)!=values || input!=saved)
        throw std::runtime_error("MXFP8 fused bytes, round trip or original upload changed");
    }
    bool rejected=false;
    try { s::PackMx8(input,std::span<const float>(scales).subspan(1),k,4); }
    catch (const std::invalid_argument&) { rejected=true; }
    if (!rejected) throw std::runtime_error("truncated scale array accepted");
  }
  std::puts("PASS PackMx8 five widths, tail rows, mixed scales, signed zero and subnormals, 1/2/4 workers");
}

static void CompareFused(unsigned jobs, bool bounded_control=false) {
  constexpr unsigned k=3072, rows=4096;
  std::mt19937 rng(7929);
  std::normal_distribution<float> normal(0,.01f);
  std::vector<uint16_t> input(size_t(rows)*k);
  for (auto& v:input) v=f::Bfloat(normal(rng));
  const std::vector<float> scales(input.size()/32,0x1p-13f);
  const auto saved=input;
  std::vector<double> times[2];
  auto measure=[&](bool fused) {
    const auto begin=std::chrono::steady_clock::now();
    auto result=[&] {
      if (bounded_control) return fused ? s::PackMx8<true,true>(input,scales,k,jobs)
                                        : s::PackMx8<true,false>(input,scales,k,jobs);
      if (fused) return s::PackMx8(input,scales,k,jobs);
      auto values=input;
      s::RoundMx8(values,scales);
      return s::Pack(values,k,true,jobs);
    }();
    times[fused].push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());
    return result;
  };
  for (int i=0;i<6;++i) {
    const auto a=measure(i%2);
    const auto b=measure(!(i%2));
    if (a!=b || input!=saved) throw std::runtime_error("fused encoder changed bytes");
  }
  for (auto& t:times) std::sort(t.begin(),t.end());
  std::printf("PASS synthetic MXFP8 %ux%u, equal bytes, %u workers, median of 6 in ms: %s %.2f %s %.2f\n",
              rows,k,jobs,bounded_control ? "bounded" : "split",(times[0][2]+times[0][3])/2,
              bounded_control ? "fixed" : "fused",(times[1][2]+times[1][3])/2);
}

int main() {
  CheckFused();
  Compare(false,9216);
  Compare(true,4096);
  CompareFused(1);
  CompareFused(4);
  CompareFused(1,true);
  CompareFused(4,true);
}
