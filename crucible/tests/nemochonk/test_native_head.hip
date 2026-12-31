// SPDX-License-Identifier: Apache-2.0
// The output head over the checkpoint weights. The Q4 and the RaBitQ screen may only choose which rows to score: each score
// that they return has the bits of the full readout, and no row that can win is missing.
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

// Project, the default screen, against the full readout.
static void TestRabitq(const std::vector<uint16_t>& w, const nn::LosslessMatrix& head, screen::Table* table,
                       const std::vector<float>& h, const std::vector<float>& readout) {
  const int limit = kVocab / 20;
  Buffer<float> sparse(size_t(kRows) * kVocab), prior(sparse.n), full(sparse.n);
  Buffer<uint32_t> work(size_t(kRows) * kWidth / 2);
  const auto check = [&](const std::vector<float>& input, int rows, double margin, const std::vector<float>& want, bool open) {
    Buffer<float> x(input);
    NK_CHECK(hipMemset(table->hidden, 0x7f, sizeof(table->hidden)));
    NK_CHECK(hipMemset(sparse.ptr, 0x7f, sparse.n * sizeof(float)));
    NK_CHECK(hipMemset(prior.ptr, 0x7f, prior.n * sizeof(float)));
    NK_CHECK(screen::Project(head.view, table, x.ptr, prior.ptr, sparse.ptr, rows, margin));
    const auto got = sparse.Get(), rough = prior.Get();
    std::vector<float> hidden(size_t(rows) * kWidth);
    NK_CHECK(hipMemcpy(hidden.data(), table->hidden, hidden.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (std::memcmp(hidden.data(), input.data(), hidden.size() * sizeof(float))) Fail("RaBitQ saved input", rows, 0, 0, 0, 0);
    for (size_t i = size_t(rows) * kVocab; i < got.size(); ++i)
      if (std::bit_cast<uint32_t>(got[i]) != 0x7f7f7f7fu || std::bit_cast<uint32_t>(rough[i]) != 0x7f7f7f7fu)
        Fail("RaBitQ row outside the pass", rows, int(i / kVocab), int(i % kVocab), got[i], 0);
    for (int r = 0; r < rows; ++r) {
      const auto *exact = &want[size_t(r) * kVocab], *score = &got[size_t(r) * kVocab], *coarse = &rough[size_t(r) * kVocab];
      float top = -INFINITY, best = -INFINITY;
      for (int i = 0; i < kVocab; ++i) top = std::fmax(top, exact[i]);
      int scored = 0;
      for (int i = 0; i < kVocab; ++i) {
        if (!std::isfinite(coarse[i])) Fail("RaBitQ prior", rows, r, i, coarse[i], exact[i]);
        best = std::max(best, coarse[i]);
        if (!std::memcmp(&score[i], &exact[i], sizeof(float))) ++scored;
        else if (score[i] != -INFINITY) Fail("RaBitQ rescored row", rows, r, i, score[i], exact[i]);
        else if (!(double(exact[i]) - top < margin)) Fail("RaBitQ missing candidate", rows, r, i, exact[i], top);
      }
      if (std::isfinite(top) && best != top) Fail("RaBitQ prior winner", rows, r, -1, best, top);
      // Rows 3 to 5 have no clear winner: an error of quantization, zeros and a single large value. The estimate of the row
      // with the huge weight is all noise. A winner in its shard can lose the race for the threshold, which only costs time.
      constexpr int shard = screen::rabitq::kShardBlocks * screen::rabitq::kRabitqThreads;
      const int winner = int(std::find(exact, exact + kVocab, top) - exact);
      const bool masked = winner != kHuge && winner / shard == kHuge / shard;
      if (open || r == 4 ? scored != kVocab : r != 3 && r != 5 && !masked && scored > limit) Fail("RaBitQ scored rows", rows, r, -1, scored, limit);
    }
  };
  for (int rows = 1; rows <= kRows; ++rows) for (double margin : {0., -6.}) check(h, rows, margin, readout, false);
  // Without a finite norm there is no bound: each row gets the score of the full readout.
  for (float bad : {NAN, INFINITY, 0x1p100f}) {
    std::vector<float> input(h.begin(), h.begin() + 2 * kWidth);
    input[9] = input[kWidth + 3000] = bad;
    Buffer<float> x(input);
    NK_CHECK(screen::Readout(head.view, x.ptr, full.ptr, 2, work.ptr));
    check(input, 2, 0, full.Get(), true);
  }
  for (int rows : {0, kRows + 1})
    if (screen::Project(head.view, table, full.ptr, prior.ptr, sparse.ptr, rows, 0) != hipErrorInvalidValue) Fail("RaBitQ shape", rows, 0, 0, 0, 0);

  // The kernels write the codes of the scalar reference, up to values that round differently.
  auto device = std::make_unique<screen::Table>();
  NK_CHECK(hipMemcpy(device.get(), table, sizeof(screen::Table), hipMemcpyDeviceToHost));
  namespace rq = screen::rabitq;
  const auto host = rq::host::BuildHost(w.data(), kVocab);
  size_t differ = 0;
  for (int i = 0; i < kVocab; ++i) {
    const float f = device->rabitq.prefix_scales[i], g = host.scales[i].f[0];
    if (!(std::isnan(f) && std::isnan(g)) && !(std::abs(f - g) <= 1e-4f * g)) Fail("RaBitQ scale", 0, 0, i, f, g);
    for (int j = 0; j < rq::kPrefixWords; ++j) {
      const size_t line = size_t(i / rq::kRabitqThreads * rq::kPrefixSteps + j / 4) * rq::kRabitqThreads + i % rq::kRabitqThreads;
      differ += std::popcount(device->rabitq.prefix[line * 4 + j % 4] ^ host.prefix[size_t(i) * rq::kPrefixWords + j]);
    }
    for (int j = 0; j < rq::kRestWords; ++j)
      differ += std::popcount(device->rabitq.rest[size_t(i) * rq::kRestWords + j] ^ host.rest[size_t(i) * rq::kRestWords + j]);
  }
  if (differ > size_t(kVocab) * kWidth / 5000) Fail("RaBitQ codes", 0, 0, -1, differ, 0);
  std::printf("PASS RaBitQ head: 0 ULP to the full readout at 1..16 rows, %zu code bits of %zu differ from the host\n", differ,
              size_t(kVocab) * kWidth * 2);
}

// ProjectBounded, the screen of the top-k and top-p races, against the full readout.
static void TestBounded(const nn::LosslessMatrix& head, screen::Table* table, const std::vector<float>& h, const std::vector<float>& readout) {
  constexpr int kStride = 3;
  const screen::rabitq::BoundRule kinds[] = {{-15, 1.f}, {-11.5, 0}, {-16, .5f}, {0, 0}, {-2.5, 6.f}};
  Buffer<float> sparse(size_t(kRows) * kVocab), prior(sparse.n);
  Buffer<unsigned long long> tail(size_t(kRows) * kStride);
  Buffer<uint32_t> work(size_t(kRows) * kWidth / 2);
  const auto check = [&](const std::vector<float>& input, int rows, const std::vector<float>& want, bool open) {
    Buffer<float> x(input);
    std::vector<screen::rabitq::BoundRule> rules(rows);
    for (int r = 0; r < rows; ++r) rules[r] = kinds[(r + rows) % std::size(kinds)];
    NK_CHECK(hipMemset(sparse.ptr, 0x7f, sparse.n * sizeof(float)));
    NK_CHECK(hipMemset(prior.ptr, 0x7f, prior.n * sizeof(float)));
    NK_CHECK(hipMemset(tail.ptr, 0, tail.n * sizeof(unsigned long long)));
    NK_CHECK(screen::ProjectBounded(head.view, table, x.ptr, prior.ptr, sparse.ptr, rows, rules.data(), tail.ptr, kStride));
    const auto got = sparse.Get(), rough = prior.Get();
    const auto mass = tail.Get();
    for (size_t i = size_t(rows) * kVocab; i < got.size(); ++i)
      if (std::bit_cast<uint32_t>(got[i]) != 0x7f7f7f7fu || std::bit_cast<uint32_t>(rough[i]) != 0x7f7f7f7fu)
        Fail("bounded row outside the pass", rows, int(i / kVocab), int(i % kVocab), got[i], 0);
    for (size_t i = 0; i < mass.size(); ++i)
      if ((mass[i] != 0) != (i % kStride == 0 && int(i / kStride) < rows && rules[i / kStride].rate > 0))
        Fail("tail of a row", rows, int(i / kStride), int(i % kStride), double(mass[i]), 0);
    for (int r = 0; r < rows; ++r) {
      const auto *exact = &want[size_t(r) * kVocab], *score = &got[size_t(r) * kVocab], *coarse = &rough[size_t(r) * kVocab];
      float top = -INFINITY, best = -INFINITY;
      for (int i = 0; i < kVocab; ++i) top = std::fmax(top, exact[i]);
      int scored = 0;
      double omitted = 0;
      for (int i = 0; i < kVocab; ++i) {
        if (!std::isfinite(coarse[i])) Fail("bounded prior", rows, r, i, coarse[i], exact[i]);
        best = std::max(best, coarse[i]);
        const double delta = double(exact[i]) - top;
        if (delta < rules[r].margin) omitted += std::exp(delta * rules[r].rate);
        if (!std::memcmp(&score[i], &exact[i], sizeof(float))) ++scored;
        else if (score[i] != -INFINITY) Fail("bounded score", rows, r, i, score[i], exact[i]);
        else if (!(delta < rules[r].margin)) Fail("bounded pass misses a candidate", rows, r, i, exact[i], top);
      }
      if (std::isfinite(top) && best != top) Fail("bounded prior winner", rows, r, -1, best, top);
      if (std::isfinite(top) && rules[r].rate > 0 && !(omitted <= double(mass[size_t(r) * kStride]) * 0x1p-32))
        Fail("tail below the omitted mass", rows, r, -1, double(mass[size_t(r) * kStride]) * 0x1p-32, omitted);
      if (open && scored != kVocab) Fail("bounded pass without a bound", rows, r, -1, scored, kVocab);
      // As above: a winner next to the huge weight can lose the race for the threshold.
      constexpr int shard = screen::rabitq::kShardBlocks * screen::rabitq::kRabitqThreads;
      const bool masked = int(std::find(exact, exact + kVocab, top) - exact) / shard == kHuge / shard;
      if (!open && r > 8 && !masked && rules[r].margin == 0 && scored > kVocab / 20) Fail("bounded pass scored rows", rows, r, -1, scored, kVocab / 20);
    }
  };
  for (int rows = 1; rows <= kRows; ++rows) check(h, rows, readout, false);
  for (float bad : {NAN, INFINITY, 0x1p100f}) {
    std::vector<float> input(h.begin(), h.begin() + 2 * kWidth);
    input[9] = input[kWidth + 3000] = bad;
    Buffer<float> x(input), full(sparse.n);
    NK_CHECK(screen::Readout(head.view, x.ptr, full.ptr, 2, work.ptr));
    check(input, 2, full.Get(), true);
  }
  const screen::rabitq::BoundRule wrong[] = {{1, 0}, {NAN, 0}, {-1, -1.f}, {-1, NAN}};
  for (const auto& rule : wrong)
    if (screen::ProjectBounded(head.view, table, sparse.ptr, prior.ptr, sparse.ptr, 1, &rule, tail.ptr, kStride) != hipErrorInvalidValue)
      Fail("bounded rule", 1, 0, 0, rule.margin, rule.rate);
  std::printf("PASS bounded head: 0 ULP to the full readout at 1..16 rows, each tail covers the omitted mass\n");
}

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
      // The Q4 screen of the wave masks without RaBitQ.
      NK_CHECK(screen::ProjectHead(screen::NativeHead{head.view}, table.ptr, x.ptr, rough.ptr, sparse.ptr, rows, margin));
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
  TestRabitq(w, head, table.ptr, h, want);
  TestBounded(head, table.ptr, h, want);
  std::printf("PASS native head: screened scores equal the full readout at 1..16 rows\n");
}
