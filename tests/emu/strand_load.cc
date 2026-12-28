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
int main() { Compare(false,9216); Compare(true,4096); }
