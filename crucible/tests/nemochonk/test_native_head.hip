// SPDX-License-Identifier: Apache-2.0
// The output head over the checkpoint weights. The Q4 screen may only choose which rows to score: each score that it
// returns has the bits of the full readout, and no row that can win is missing.
#define NEMOCHONK_SCREEN_VOCAB 8192  // A short vocabulary keeps the test fast. The kernels do not depend on its size.
#include "kernel_fixture.h"
#include "../../engine/model/nemochonk/weights.h"
#include "../../engine/model/nemochonk/kernels/head_screen.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>

namespace {
namespace nn = crucible::nemochonk;
namespace format = nn::kernels::format;
namespace screen = nn::kernels::screen;
using fixture::Buffer;

constexpr int kVocab = screen::vocab, kWidth = screen::kScreenWidth, kRows = screen::max_rows;
static_assert(kRows == 16);  // Four slots with three proposals each.
// Rows with a special content.
constexpr int kZero = 7, kTiny = 40, kHuge = 2049, kRaw = 4096, kTieA = 100, kTieB = kVocab - 1, kNearA = 3000, kNearB = 5001;
std::mt19937 rng(0x4ead);
std::normal_distribution<float> normal;

void Fail(const char* what, int rows, int r, int i, double got, double want) {
  std::fprintf(stderr, "FAIL %s rows=%d row=%d id=%d got=%.9g want=%.9g\n", what, rows, r, i, got, want);
  std::exit(1);
}

std::vector<uint16_t> Weights() {
  std::vector<uint16_t> w(size_t(kVocab) * kWidth);
  for (int i = 0; i < kVocab; ++i) {
    const float size = 0.01f * std::exp(0.3f * normal(rng));
    for (int c = 0; c < kWidth; ++c) w[size_t(i) * kWidth + c] = format::Bfloat(size * normal(rng));
  }
  const auto row = [&](int i) { return w.begin() + size_t(i) * kWidth; };
  std::fill_n(row(kZero), kWidth, 0);
  for (int c = 0; c < kWidth; ++c) row(kTiny)[c] = format::Bfloat(std::ldexp(normal(rng), -int(rng() % 87) - 33));
  row(kHuge)[5] = format::Bfloat(0x1p31f);
  // So many different high bytes do not fit the code windows. The encoder keeps this row in BF16.
  for (int c = 0; c < kWidth; ++c) row(kRaw)[c] = format::Bfloat(std::ldexp(normal(rng), -int(rng() % 36) - 4));
  std::copy_n(row(kTieA), kWidth, row(kTieB));
  return w;
}

// Final hidden rows: BF16 values in FP32. Most of them point to one or two tokens, as those of the model do.
std::vector<float> Hidden(const std::vector<uint16_t>& w, const screen::Table& table) {
  std::vector<float> h(size_t(kRows) * kWidth);
  const auto add = [&](int r, int id, float part) {
    double size = 0;
    for (int c = 0; c < kWidth; ++c) size += std::pow(double(format::Expand(w[size_t(id) * kWidth + c])), 2);
    const float scale = part * std::sqrt(kWidth) / std::sqrt(size);
    for (int c = 0; c < kWidth; ++c) h[size_t(r) * kWidth + c] += scale * format::Expand(w[size_t(id) * kWidth + c]);
  };
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kWidth; ++c) h[size_t(r) * kWidth + c] = normal(rng);
    if (r > 6) add(r, int(rng() % kVocab), 0.8f);
  }
  add(0, kTieA, 1.f);
  add(1, kNearA, 0.8f);
  add(1, kNearB, 0.8f);
  add(2, kRaw, 1.f);
  // Row 3 is the quantization error of a token. That is the worst case of the bound for this token.
  for (int c = 0; c < kWidth; ++c) {
    const size_t at = size_t(kNearA) * kWidth + c;
    const int code = int(table.codes[at / 2] >> (c % 2 * 4) & 15);
    h[3 * kWidth + c] = format::Expand(w[at]) - (code > 7 ? code - 16 : code) * format::Expand(table.scales[at / 64]);
  }
  std::fill_n(h.begin() + 4 * kWidth, kWidth, 0.f);
  h[5 * kWidth + 9] = 0x1p31f;  // Outside the range of the proof: score each token.
  add(6, kTiny, 1.f);
  add(6, kNearB, 1.f);
  // The large weight takes part in one race only.
  for (int r = 0; r < kRows; ++r) h[size_t(r) * kWidth + 5] = r == 8 ? 1.f : 0.f;
  for (float& v : h) v = format::Expand(format::Bfloat(v));
  return h;
}
}  // namespace

int main() {
  const auto w = Weights();
  nn::LosslessMatrix head;
  head.Load(w);
  Buffer<screen::Table> table(1);
  Buffer<uint16_t> scratch(size_t(1000) * kWidth);  // The build takes the head in parts.
  NK_CHECK(screen::Build(head.view, table.ptr, scratch.ptr, scratch.n));
  auto bounds = std::make_unique<screen::Table>();
  NK_CHECK(hipMemcpy(bounds.get(), table.ptr, sizeof(screen::Table), hipMemcpyDeviceToHost));
  const auto h = Hidden(w, *bounds);
  Buffer<float> x(h);

  Buffer<float> full(size_t(kRows) * kVocab), sparse(full.n), rough(full.n);
  Buffer<uint32_t> work(size_t(kRows) * kWidth / 2);
  NK_CHECK(screen::Readout(head.view, x.ptr, full.ptr, kRows, work.ptr));
  const auto want = full.Get();

  // The full readout is the exact product, to the accuracy of FP32.
  std::vector<double> top(kRows, -INFINITY), size(kRows);
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kWidth; ++c) size[r] += std::pow(double(h[size_t(r) * kWidth + c]), 2);
    for (int i = 0; i < kVocab; ++i) {
      top[r] = std::max(top[r], double(want[size_t(r) * kVocab + i]));
      if (i % 61 && i != kZero && i != kTiny && i != kHuge && i != kRaw && i != kTieA && i != kTieB) continue;
      double sum = 0, bound = 0;
      for (int c = 0; c < kWidth; ++c) {
        const double p = double(format::Expand(w[size_t(i) * kWidth + c])) * h[size_t(r) * kWidth + c];
        sum += p;
        bound += std::abs(p);
      }
      const double got = want[size_t(r) * kVocab + i];
      if (!(std::abs(got - sum) <= bound * (kWidth / 32 + 5) * 0x1p-24 + 1e-34)) Fail("full readout", kRows, r, i, got, sum);
    }
  }
  if (want[kTieA] != top[0] || want[kTieB] != top[0]) Fail("tied winners", kRows, 0, kTieB, want[kTieB], top[0]);

  for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 16}) {
    NK_CHECK(hipMemset(full.ptr, 0x7f, full.n * sizeof(float)));
    NK_CHECK(screen::Readout(head.view, x.ptr, full.ptr, rows, work.ptr));
    if (const auto got = full.Get(); std::memcmp(got.data(), want.data(), size_t(rows) * kVocab * sizeof(float)) ||
                                     (rows < kRows && std::bit_cast<uint32_t>(got[size_t(rows) * kVocab]) != 0x7f7f7f7fu))
      Fail("full readout at another width", rows, 0, 0, 0, 0);
    for (double margin : {0., -5.}) {
      NK_CHECK(screen::Project(head.view, table.ptr, x.ptr, rough.ptr, sparse.ptr, rows, margin));
      const auto got = sparse.Get(), coarse = rough.Get();
      NK_CHECK(hipMemcpy(bounds.get(), table.ptr, sizeof(screen::Table), hipMemcpyDeviceToHost));
      if (std::memcmp(bounds->hidden, h.data(), size_t(rows) * kWidth * sizeof(float))) Fail("saved input", rows, 0, 0, 0, 0);
      for (int r = 0; r < rows; ++r) {
        // The race starts from the exact score of one token in each shard. Any other number could exclude the winner.
        constexpr int shard = kVocab / screen::seeds;
        for (int s = 0; s < screen::seeds; ++s) {
          const auto first = want.begin() + size_t(r) * kVocab + s * shard;
          if (std::find(first, first + shard, bounds->peaks[r][s]) == first + shard) Fail("seed", rows, r, s, bounds->peaks[r][s], *first);
        }
        int scored = 0;
        for (int i = 0; i < kVocab; ++i) {
          const size_t at = size_t(r) * kVocab + i;
          if (got[at] == -INFINITY) {
            if (!(want[at] - top[r] < margin)) Fail("missing candidate", rows, r, i, want[at], top[r]);
          } else {
            ++scored;
            if (std::memcmp(&got[at], &want[at], sizeof(float))) Fail("rescored row", rows, r, i, got[at], want[at]);
          }
          // The certificate of each excluded row, also where the race above cannot test it. An infinite radius has none.
          const double limit = 1.0005 * std::sqrt(size[r]) * bounds->radius[i];
          if (std::abs(double(coarse[at]) - want[at]) > limit) Fail("error bound", rows, r, i, coarse[at], want[at]);
          if (r == 3 && i == kNearA && std::abs(double(coarse[at]) - want[at]) < 0.99 * limit)
            Fail("worst case of the bound", rows, r, i, coarse[at], want[at]);
        }
        const bool open = r == 4 || r == 5;
        if (open ? scored != kVocab : r != 3 && scored > kVocab / 8) Fail("scored rows", rows, r, -1, scored, kVocab);
      }
    }
  }
  std::printf("PASS native head: screened scores equal the full readout at 1..16 rows\n");
}
