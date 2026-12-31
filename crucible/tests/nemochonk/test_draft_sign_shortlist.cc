// SPDX-License-Identifier: Apache-2.0
#include "../../engine/model/nemochonk/kernels/draft_sign_shortlist.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <memory>
#include <random>

namespace {
using namespace crucible::nemochonk::kernels::draft_sign;
using crucible::nemochonk::kernels::format::Bfloat;
using Chunk = std::array<Pick, kSignChunk>;
using List = std::array<int, kPerChunk>;

bool Earlier(Pick a, Pick b) {
  return a.score == b.score ? a.id < b.id : a.score > b.score;
}

// Simulate two candidates per lane, including refills after a list runs dry.
List Merge(Chunk scores, int* rounds = nullptr) {
  List out;
  int taken = 0;
  while (taken < kPerChunk) {
    if (rounds) ++*rounds;
    auto remaining = scores;
    Pick list[32][kListed];
    int used[32]{};
    for (int w = 0; w < 32; ++w)
      for (Pick& p : list[w]) {
        p = kEmpty;
        for (int i = w * 32; i < (w + 1) * 32; ++i)
          p = Best(p, Best(remaining[i], remaining[i + kThreads]));
        remaining[p.id / kChunks] = kEmpty;
      }
    while (taken < kPerChunk) {
      Pick p = kEmpty;
      for (int w = 0; w < 32; ++w) p = Best(p, list[w][used[w]]);
      out[taken++] = p.id;
      if (++used[p.id / kChunks % kThreads / 32] == kListed) break;
    }
    for (int i = 0; i < kSignChunk; ++i) {
      const int w = i % kThreads / 32;
      const Pick last = used[w] ? list[w][used[w] - 1] : Pick{INFINITY, -1};
      scores[i] = Retire(scores[i], last);
    }
  }
  return out;
}

void CheckMerge() {
  assert(SignThreshold(0, 4 * kSignChunk) == 1.5f);
  assert(SignThreshold(3 * kSignChunk, 13 * kSignChunk) == 4.5f);
  assert(SignThreshold(5 * kSignChunk, 25 * kSignChunk) == 5.f);
  std::mt19937 rng(31);
  for (int trial = 0; trial < 100; ++trial) {
    Chunk c;
    for (int i = 0; i < kSignChunk; ++i) {
      float v = trial == 0 ? 1.f : trial == 1 ? NAN : float(rng() % 83);
      if (trial > 1 && i % 13 == 0) v = NAN;
      if (trial == 2 && i >= kThreads && i < kThreads + 32) v = 100;
      c[i] = Candidate(v, SignRow(trial * kSignChunk + i));
      assert(!std::isnan(c[i].score));
    }
    int rounds = 0;
    const auto ids = Merge(c, &rounds);
    if (trial < 3) assert(rounds == 4);
    std::partial_sort(c.begin(), c.begin() + kPerChunk, c.end(), Earlier);
    for (int j = 0; j < kPerChunk; ++j) assert(ids[j] == c[j].id);
  }
}

void Layout() {
  Moments m[kWidth]{};
  m[19] = {4, 20};
  m[2100] = {0, 128};
  m[500] = {8, 16};
  Column cols[kSignDims];
  SelectColumns(m, 4, cols);
  assert(cols[0].dim == 2100 && cols[0].spread == std::sqrt(32.f));
  assert(cols[1].dim == 19 && cols[1].spread == 2);
  assert(cols[2].dim == 500 && cols[2].spread == 0.0625f);
  assert(cols[3].dim == 0 && cols[3].spread == 1);
  uint8_t q[16];
  std::fill_n(q, 16, 0x87);
  uint16_t scale = Bfloat(-2.f);
  for (int i = 0; i < 32; ++i) cols[i] = {i, 2.f};
  float s = 0;
  assert(PackWord(q, &scale, cols, s) == 0xaaaaaaaa && s == 240);
  assert(Offset(123, 1) == kRows + 123);
  assert(Offset(123, kSignLeadWords) == kSignLeadWords * kRows + 123 * kSignRestWords);
  assert(Offset(kRows - 1, kSignDims / 32 - 1) == kRows * (kSignDims / 32) - 1);
  assert(SignRow(kSignChunk) == 1 && SignRow(kRows - 1) == kRows - 1);
}

constexpr int chunks = 2, n = chunks * kSignChunk;
struct Matrix {
  std::vector<uint8_t> codes = std::vector<uint8_t>(n * kWidth / 2);
  std::vector<uint16_t> scales = std::vector<uint16_t>(n * kWidth / 64);
  float At(int r, int j) const { return Q4(codes.data(), scales.data(), r * kWidth + j); }
  float Dot(int r, const float* x) const {
    float sum = 0;
    for (int j = 0; j < kWidth; ++j) sum = std::fma(At(r, j), x[j], sum);
    return sum;
  }
};

void Build(Matrix& a, ShortlistTable& table, std::mt19937& rng, bool dense_isotropic = false) {
  Moments m[kWidth]{};
  for (int r = 0; r < n; ++r) {
    for (int j = 0; j < kWidth; ++j) {
      const bool hot = dense_isotropic ? true : ((j / 64) % 2 == 1);
      const int i = r * kWidth + j;
      a.scales[i / 64] = Bfloat(hot ? (dense_isotropic ? (1.f - 0.5f * float(j) / float(kWidth)) : 1.f) : 0.015625f);
      const int q = (rng() & 1 ? 1 : -1) * int(6 + rng() % 2);
      a.codes[i / 2] |= (q & 15) << (4 * (i % 2));
      const float v = a.At(r, j);
      m[j].sum += v;
      m[j].square += v * v;
    }
  }
  SelectColumns(m, n, table.cols);
  if (!dense_isotropic) {
    for (auto col : table.cols) assert((col.dim / 64) % 2 == 1);
  }
  for (int slot = 0; slot < n; ++slot) {
    const int r = slot % kSignChunk * chunks + slot / kSignChunk;
    float sum = 0;
    for (int w = 0; w < kSignDims / 32; ++w) {
      float scale = 0;
      const auto bits = PackWord(a.codes.data() + r * kWidth / 2, a.scales.data() + r * kWidth / 64,
                                 table.cols + 32 * w, scale);
      table.bits[Offset(slot, w)] = bits;
      sum += scale;
      for (int i = 0; i < 32; ++i) assert(((bits >> i) & 1) == (a.At(r, table.cols[32*w+i].dim) >= 0));
    }
    table.scale[slot] = sum / kSignDims;
  }
}

List Screen(const ShortlistTable& table, const float* lut, int chunk, int& kept) {
  Chunk c;
  float acc[kSignChunk]{}, sum = 0, sq = 0;
  for (int i = 0; i < kSignChunk; ++i) {
    const int slot = chunk * kSignChunk + i;
    for (int w = 0; w < kSignLeadWords; ++w)
      acc[i] = AddWord(acc[i], table.bits[Offset(slot, w)], lut + w * 128);
    c[i] = Candidate(acc[i] * table.scale[slot], SignRow(slot));
    sum += c[i].score;
    sq += c[i].score * c[i].score;
  }
  const float threshold = SignThreshold(sum, sq);
  for (int i = 0; i < kSignChunk; ++i) {
    if (c[i].score < threshold) {
      c[i].score = -INFINITY;
      continue;
    }
    ++kept;
    const int slot = chunk * kSignChunk + i;
    for (int w = kSignLeadWords; w < kSignDims / 32; ++w)
      acc[i] = AddWord(acc[i], table.bits[Offset(slot, w)], lut + w * 128);
    c[i].score = acc[i] * table.scale[slot];
  }
  return Merge(c);
}

void Recall(bool dense_isotropic) {
  std::mt19937 rng(dense_isotropic ? 29 : 18);
  Matrix a;
  auto table = std::make_unique_for_overwrite<ShortlistTable>();
  Build(a, *table, rng, dense_isotropic);
  constexpr int trials = 128, row_bytes = kWidth / 2 + kWidth / 32;
  int one = 0, ten = 0, kept = 0;
  for (int t = 0; t < trials; ++t) {
    float x[kWidth]{}, lut[kSignDims * 4];
    // Noisy superposition of ten vocabulary embeddings, with one stronger component.
    for (int i = 0; i < 10; ++i) {
      const int r = rng() % n;
      for (int j = 0; j < kWidth; ++j) x[j] += (i ? 1.f : 1.5f) * a.At(r, j);
    }
    for (float& v : x) v += std::uniform_real_distribution<float>(-2, 2)(rng);
    for (int e = 0; e < kSignDims * 4; ++e)
      lut[e] = SignEntry(x, table->cols + (e / 16) * 4, e % 16);
    Pick all[n], selected[chunks * kPerChunk];
    for (int r = 0; r < n; ++r) all[r] = {a.Dot(r, x), r};
    for (int c = 0; c < chunks; ++c) {
      const auto ids = Screen(*table, lut, c, kept);
      for (int i = 0; i < kPerChunk; ++i) {
        const int r = ids[i] / kChunks * chunks + c;
        selected[c * kPerChunk + i] = {a.Dot(r, x), r};
      }
    }
    std::partial_sort(all, all + 10, all + n, Earlier);
    std::partial_sort(selected, selected + 10, selected + chunks * kPerChunk, Earlier);
    one += all[0].id == selected[0].id;
    for (int i = 0; i < 10; ++i)
      for (int j = 0; j < 10; ++j) ten += selected[i].id == all[j].id;
  }
  const double bytes = n * (4 * kSignLeadWords + 4) + kept * 4.0 * kSignRestWords / trials
      + chunks * kPerChunk * (row_bytes + 4) + sizeof(table->cols);
  std::printf("Synthetic recall (%s) top-1 %d/%d, top-10 %d/%d, estimated weight/index reads %.2f%% of full Q4\n",
              dense_isotropic ? "dense-3072" : "band-1536",
              one, trials, ten, trials * 10, 100 * bytes / (n * row_bytes));
  assert(one >= (dense_isotropic ? 124 : 127) && ten >= (dense_isotropic ? 1150 : 1268) && bytes * 3 < n * row_bytes);
}
}  // namespace

int main() {
  Layout();
  CheckMerge();
  Recall(false);
  Recall(true);
}
