// SPDX-License-Identifier: Apache-2.0
// Isolate the BF16 head encoder on generated inputs. Both implementations
// must emit identical bytes, including raw rows, gaps and the B128 guard.
#include "engine/model/nemochonk/kernels/huffman.h"
#include <chrono>
#include <cstdio>
#include <random>

namespace h=crucible::nemochonk::kernels::huffman;

int main() {
  constexpr unsigned rows=8192;
  std::mt19937 rng(1151);
  std::normal_distribution<float> normal(0,.01f);
  std::vector<uint16_t> w(rows*h::kCols);
  for (auto& v:w) v=uint16_t(std::bit_cast<uint32_t>(normal(rng))>>16);
  for (unsigned r=0;r<rows;r+=257)
    for (unsigned i=0;i<h::kCols;++i) w[r*h::kCols+i]=uint16_t(rng());
  std::vector<double> times[2];
  for (int i=0;i<6;++i) {
    auto measure=[&]<bool Window>() {
      const auto begin=std::chrono::steady_clock::now();
      auto packed=h::Pack<Window>(w);
      times[Window].push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());
      return packed;
    };
    const auto a=i%2 ? measure.template operator()<true>() : measure.template operator()<false>();
    const auto b=i%2 ? measure.template operator()<false>() : measure.template operator()<true>();
    if (a.rows!=b.rows || a.words!=b.words || a.table!=b.table || a.escape_bits!=b.escape_bits ||
        !a.RawRows() || a.RawRows()==rows) throw std::runtime_error("head encoding mismatch or incomplete coverage");
  }
  for (auto& t:times) std::sort(t.begin(),t.end());
  std::printf("PASS synthetic BF16 head %ux%u equal bytes, single-thread median of 6 in ms: scalar %.2f window %.2f\n",
              rows,h::kCols,(times[0][2]+times[0][3])/2,(times[1][2]+times[1][3])/2);
}
