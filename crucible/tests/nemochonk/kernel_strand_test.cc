// SPDX-License-Identifier: Apache-2.0
// The strand format gives back each bit of the target weights, for each shape and any number of encoder threads.
// clang++ -std=c++20 -O2 -I. tests/nemochonk/kernel_strand_test.cc -o test-strand
#include "../../engine/model/nemochonk/kernels/strand.h"

#include "huffman_fixture.h"
#include <cstdio>

namespace s = crucible::nemochonk::kernels::strand;
namespace f = crucible::nemochonk::kernels::format;

namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

s::Packed RoundTrip(const std::vector<uint16_t>& w, unsigned k, bool mx) {
  const auto packed = s::Pack(w, k, mx);
  Check(s::Unpack(packed) == w, "round trip");
  Check(s::Pack<!crucible::nemochonk::wave10::encode>(w,k,mx)==packed,"grouping changes encoded bytes");
  for (unsigned jobs : {2u, 5u, 64u}) Check(s::Pack(w, k, mx, jobs) == packed, "the threads change the output");
  // A wave starts at a cache line and stops at the next strand.
  Check(packed.words.size() == size_t(packed.starts.back()) * s::kLine, "strand ends");
  Check(std::is_sorted(packed.starts.begin(), packed.starts.end()), "strand order");
  return packed;
}

void TestRounding() {
  std::vector<uint16_t> reference(65536),fast;
  for (unsigned e=1;e<=254;++e) {
    std::iota(reference.begin(),reference.end(),0);
    fast=reference;
    std::vector<float> scales(reference.size()/32,f::Scale(uint8_t(e)));
    s::RoundMx8<false>(reference,scales);
    s::RoundMx8<true>(fast,scales);
    Check(fast==reference,"direct MXFP8 conversion differs");
  }
  std::puts("PASS 65536 BF16 patterns x 254 normal power-of-two scales");
}

void TestShapes() {
  std::mt19937 rng(0x57a);
  for (unsigned k : {768u, 1536u, 3072u, 4096u, 12288u})
    for (unsigned n : {1u, 15u, 16u, 17u, 72u}) {
      std::vector<uint16_t> w(size_t(n) * k);
      for (auto& v : w) v = uint16_t(rng());  // All bit patterns: nearly every pair is a literal.
      RoundTrip(w, k, false);
      RoundTrip(w, k, true);
      for (auto& v : w) v = uint16_t(rng() % 50 ? 0x3c00 | (rng() & 0x81f0) : rng() & 0xfff0);  // Some literals.
      RoundTrip(w, k, false);
      RoundTrip(w, k, true);
      std::fill(w.begin(), w.end(), uint16_t(0x8000));  // One symbol, so a lane can hold 63 bits.
      RoundTrip(w, k, true);
      std::fill(w.begin(), w.end(), uint16_t(0x0001));  // A subnormal value needs a literal in an MXFP8 matrix.
      RoundTrip(w, k, true);
    }
  std::puts("PASS strand round trips: all BF16 bit patterns, literals and partial sets of rows");
}

void TestSize() {
  // Gaussian weights have an exponent entropy near 2.6 bits. The checkpoint has about the same.
  std::mt19937 rng(0x57b);
  std::normal_distribution<float> normal(0, 0.01f);
  std::vector<uint16_t> w(size_t(256) * 3072);
  for (auto& v : w) v = f::Bfloat(normal(rng));
  const auto bf = RoundTrip(w, 3072, false);
  std::vector<float> scales(w.size() / 32, 0x1p-9f);
  const auto source = w;
  s::RoundMx8(w, scales);
  for (size_t i = 0; i < w.size(); ++i) Check(w[i] == f::Prepare(source[i], scales[i / 32]), "MXFP8 value");
  const auto mx = RoundTrip(w, 3072, true);
  for (unsigned jobs : {1u, 2u, 4u}) {
    Check(s::PackMx8<true,true>(source, scales, 3072, jobs)==mx,"fixed MXFP8 strand bytes");
    Check(s::PackMx8<true,false>(source, scales, 3072, jobs)==mx,"bounded MXFP8 strand bytes");
  }
  for (size_t size : {scales.size()-1, scales.size()+1}) {
    bool thrown=false;
    try { s::PackMx8(source, std::vector<float>(size,1.f), 3072, 4); }
    catch (const std::invalid_argument&) { thrown=true; }
    Check(thrown,"invalid MXFP8 scale length accepted");
  }
  const double a = bf.Bytes() * 8. / w.size(), b = mx.Bytes() * 8. / w.size();
  std::printf("PASS strand size: BF16 in %.3f bits, MXFP8 in %.3f bits\n", a, b);
  Check(a < 10.9 && b < 7, "strand size");
}

void TestErrors() {
  const std::vector<uint16_t> w(2 * 3072, 0x3c01);
  for (auto [size, k] : {std::pair(size_t(0), 3072u), {size_t(3071), 3072u}, {w.size(), 1000u}, {w.size(), 0u}}) {
    bool thrown = false;
    try {
      s::Pack(std::span(w).first(size), k, false);
    } catch (const std::invalid_argument&) {
      thrown = true;
    }
    Check(thrown, "invalid matrix accepted");
  }
}
}  // namespace

int main() try {
  TestRounding();
  TestShapes();
  TestSize();
  TestErrors();
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
