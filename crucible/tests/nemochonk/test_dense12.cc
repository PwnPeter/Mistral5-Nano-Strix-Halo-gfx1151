// SPDX-License-Identifier: Apache-2.0
#include "../../engine/model/nemochonk/kernels/dense12.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdio>
#include <random>

namespace {
using namespace crucible::nemochonk::kernels::dense12;
using crucible::nemochonk::kernels::format::Expand;

int Pack(const uint16_t* raw, int count, Row& row) {
  row.top = 0;
  for (int j = 0; j < count; ++j) row.top = std::max(row.top, Exponent(raw[j]));
  unsigned taken = 0;
  int misses = 0;
  for (int j = 0; j < count; ++j) {
    if (!(j % 8)) row.data[j / 8] = {};
    misses += !PackDense12(row.data[j / 8], j % 8, raw[j], row.top, row.far, taken);
  }
  return misses;
}

void Patterns() {
  Row row;
  for (int base = 0; base < 65536; base += 8) {
    uint16_t raw[8];
    for (int i = 0; i < 8; ++i) raw[i] = base + i;
    const int misses = Pack(raw, 8, row);
    if ((base & 0x7f80) == 0x7f80) {
      assert(misses > 0);
      continue;
    }
    assert(!misses);
    for (int i = 0; i < 8; ++i)
      assert(UnpackDense12(row.data[0], i, row.top, row.far) == raw[i]);
  }
  uint16_t raw[kWidth];
  std::fill_n(raw, kWidth, 0x7f7f);
  for (int i = 0; i < kDense12Far; ++i) raw[i] = i | ((i & 1) << 15);
  raw[1] = 0x8000;
  raw[127] = 239 << 7;
  raw[128] = 240 << 7;
  assert(Pack(raw, kWidth, row) == 0);
  for (int i = 0; i < kWidth; ++i)
    assert(UnpackDense12(row.data[i / 8], i % 8, row.top, row.far) == raw[i]);
  raw[128] = 239 << 7;
  assert(Pack(raw, kWidth, row) == 1);
  raw[128] = 0x7f80;
  assert(Pack(raw, kWidth, row) > 0);
}

void Gemv(int n) {
  std::mt19937 rng(n);
  float x[kWidth];
  for (float& v : x) v = std::uniform_real_distribution<float>(-1, 1)(rng);
  for (int r = 0; r < n; ++r) {
    uint16_t raw[kWidth];
    for (auto& b : raw) b = (rng() & 0x807f) | ((114 + rng() % 15) << 7);
    for (int i = 0; i < 64; ++i) raw[rng() % kWidth] = rng() & 0x87ff;
    Row row;
    assert(Pack(raw, kWidth, row) == 0);
    float ref = 0, packed = 0;
    for (int j = 0; j < kWidth; ++j) ref = std::fma(Expand(raw[j]), x[j], ref);
    for (int j = 0; j < kWidth; j += 8)
      packed = Dense12Gemv(packed, row.data[j / 8], row, x + j);
    assert(std::bit_cast<unsigned>(ref) == std::bit_cast<unsigned>(packed));

    // Check each live NativeRow chain before the unchanged Huffman reduction.
    for (int lane = 0; lane < 32; ++lane)
      for (int g = 0; g < 4; ++g) {
        float a = 0, b = 0;
        for (int t = 0; t < 3; ++t) {
          const int j = ((g * 3 + t) * 32 + lane) * 8;
          for (int i = 0; i < 8; ++i) a = std::fma(Expand(raw[j + i]), x[j + i], a);
          b = Dense12Gemv(b, row.data[j / 8], row, x + j);
        }
        assert(std::bit_cast<unsigned>(a) == std::bit_cast<unsigned>(b));
      }
  }
}
}  // namespace

int main() {
  Patterns();
  Gemv(512);
  Gemv(1536);
  std::puts("Dense12: 65536 patterns, escape overflow, 512x3072 and 1536x3072 GEMV passed");
}
