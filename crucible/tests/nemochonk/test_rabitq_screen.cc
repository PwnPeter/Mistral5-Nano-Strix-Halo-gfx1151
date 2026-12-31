// SPDX-License-Identifier: Apache-2.0
// The math of the three-stage head screen, on its scalar reference: the rotation and the two scales keep every product, no
// row that can win is missing, and each score that it returns has the bits of the full readout.
// clang++ -std=c++20 -O2 tests/nemochonk/test_rabitq_screen.cc -o test-rabitq-screen
#include "../../engine/model/nemochonk/kernels/rabitq_screen.h"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace {
namespace format = crucible::nemochonk::kernels::format;
namespace screen = crucible::nemochonk::kernels::screen;
namespace rq = screen::rabitq;
constexpr int kWidth = screen::kScreenWidth;
using Vec = std::vector<float>;
std::mt19937 rng(0x5ab17);
std::normal_distribution<float> normal;

void Check(bool ok, const char* what, double got = 0, double want = 0) {
  if (ok) return;
  std::fprintf(stderr, "FAIL %s: got %.9g want %.9g\n", what, got, want);
  std::exit(1);
}
double Dot(const Vec& a, const Vec& b) {
  double s = 0;
  for (int i = 0; i < kWidth; ++i) s += double(a[i]) * b[i];
  return s;
}
Vec Gaussian(float size = 1) {
  Vec v(kWidth);
  for (float& x : v) x = size * normal(rng);
  return v;
}

struct Head {
  int rows;
  std::vector<uint16_t> w;
  explicit Head(int n) : rows(n), w(size_t(n) * kWidth) {}
  uint16_t* Row(int r) { return w.data() + size_t(r) * kWidth; }
  void Set(int r, const Vec& v) { for (int i = 0; i < kWidth; ++i) Row(r)[i] = format::Bfloat(v[i]); }
  Vec Get(int r) { Vec v(kWidth); for (int i = 0; i < kWidth; ++i) v[i] = format::Expand(Row(r)[i]); return v; }
  // FP32 chains of 32 lanes with four streams, as in the native readout.
  float Score(const float* x, int r) const {
    float lanes[32], *peer = lanes;
    const uint16_t* row = w.data() + size_t(r) * kWidth;
    for (int lane = 0; lane < 32; ++lane) {
      float a[4] = {};
      for (int i = 0; i < 96; ++i) {
        const int col = (i / 8 * 32 + lane) * 8 + i % 8;
        a[i / 24] = fmaf(format::Expand(row[col]), x[col], a[i / 24]);
      }
      lanes[lane] = (a[0] + a[1]) + (a[2] + a[3]);
    }
    for (int d = 16; d; d /= 2) for (int i = 0; i < d; ++i) lanes[i] = peer[i] + peer[i + d];
    return lanes[0];
  }
};
bool Same(float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }

void TestTransforms() {
  double worst = 0;
  for (int trial = 0; trial < 20; ++trial) {
    auto x = Gaussian(), w = Gaussian(0.01f);
    if (trial == 0) { std::fill(x.begin(), x.end(), 0.f); x[17] = 1; }  // One value spreads over the row.
    const auto rx = rq::host::RotateHost(x), rw = rq::host::RotateHost(w);
    const double nx = std::sqrt(Dot(x, x)), nw = std::sqrt(Dot(w, w));
    worst = std::max(worst, std::abs(std::sqrt(Dot(rx, rx)) / nx - 1));
    worst = std::max(worst, std::abs(Dot(rx, rw) - Dot(x, w)) / (nx * nw));
    if (trial == 0) for (float v : rx) Check(std::abs(v) < 0.2f, "a basis vector stays concentrated", v);
  }
  Check(worst < 1e-5, "the rotation is not orthonormal", worst);
  std::printf("PASS rotation: norms and products within %.1e\n", worst);

  // Columns over six decades and a strong mean direction.
  std::vector<double> sum(kWidth), square(kWidth);
  std::vector<uint16_t> gain(kWidth);
  for (int i = 0; i < kWidth; ++i) {
    const double rms = std::exp(1.5 * normal(rng));
    square[i] = 1000 * rms * rms, sum[i] = 300 * rms * normal(rng);
    gain[i] = format::Bfloat(std::exp(normal(rng)));
  }
  sum[5] = square[5] = 0;      // A column of zeros,
  square[6] = INFINITY;        // and one that overflows.
  worst = 0;
  for (const uint16_t* norm : {static_cast<const uint16_t*>(nullptr), static_cast<const uint16_t*>(gain.data())}) {
    const auto f = rq::FitColumns(sum.data(), square.data(), 1000, norm);
    Check(std::abs(Dot(f.mean, f.mean) - 1) < 1e-6, "mean direction", Dot(f.mean, f.mean), 1);
    for (int i = 0; i < kWidth; ++i) Check(f.columns[i] >= 1.f / 32 && f.columns[i] <= 32.f, "column factor", f.columns[i]);
    for (int trial = 0; trial < 20; ++trial) {
      const auto x = Gaussian(), w = Gaussian();
      const auto dw = rq::host::ScaleHost(w.data(), f.columns, f.mean, rq::kMeanScale);
      const auto dx = rq::host::ScaleHost(x.data(), f.inverse, f.mean, 1 / rq::kMeanScale);
      worst = std::max(worst, std::abs(Dot(dx, dw) - Dot(x, w)) / std::sqrt(Dot(dx, dx) * Dot(dw, dw)));
    }
  }
  Check(worst < 1e-5, "the scales are not inverse", worst);
  std::printf("PASS column and mean scales: products within %.1e\n", worst);
}

struct Totals { double rows = 0, rest = 0, refined = 0, exact = 0; };

// Screen one input and compare it with the scores of all rows.
rq::host::Survivors Screen(const Head& head, const rq::host::Index& index, const Vec& x, double margin, Totals* total) {
  Vec want(head.rows), prior(head.rows, NAN), got(head.rows, NAN);
  float top = -INFINITY;
  for (int r = 0; r < head.rows; ++r) {
    want[r] = head.Score(x.data(), r);
    if (want[r] > top) top = want[r];
  }
  const auto n = rq::host::ScreenHost(index, x.data(), margin, prior.data(), got.data(), [&](int r) { return head.Score(x.data(), r); });
  float best = -INFINITY;
  for (int r = 0; r < head.rows; ++r) {
    Check(std::isfinite(prior[r]), "the draft prior is not finite", prior[r]);
    best = std::max(best, prior[r]);
    if (got[r] == -INFINITY && !Same(want[r], got[r])) Check(double(want[r]) - top < margin, "missing candidate", want[r], top);
    else Check(Same(got[r], want[r]), "score differs from the readout", got[r], want[r]);
  }
  if (std::isfinite(top)) Check(best == top, "the prior does not rank the winner first", best, top);
  if (total) total->rows += head.rows, total->rest += n.rest, total->refined += n.refined, total->exact += n.exact;
  return n;
}

// The errors of the stage 1 estimates, as a part of their allowance: the largest one in the calibration of the bound.
double WorstError(const Head& head, const rq::host::Index& index, const Vec& x) {
  const auto a = rq::host::RotateHost(rq::host::ScaleHost(x.data(), index.factors.inverse, index.factors.mean, 1 / rq::kMeanScale));
  float top = 0;
  for (float v : a) top = std::max(top, std::fabs(v));
  const float add = rq::Allowance(index.slack[0][0], index.slack[0][1], float(std::sqrt(Dot(a, a))), top / rq::kInputMax);
  Vec prior(head.rows), got(head.rows);
  // Every score is far above this input's threshold, so each row ends with its stage 1 estimate.
  rq::host::ScreenHost(index, x.data(), 0, prior.data(), got.data(), [](int) { return 1e30f; });
  double worst = 0, mean = 0;
  for (int r = 0; r < head.rows; ++r) {
    if (!(index.scales[r].f[0] > 0)) continue;
    const double error = (double(prior[r]) - head.Score(x.data(), r)) / (index.scales[r].f[0] * add);
    worst = std::max(worst, std::abs(error)), mean += error / head.rows;
  }
  // The rotation and the dither leave no common error. A scale that is not undone does.
  Check(std::abs(mean) < 0.1, "the estimates have a bias", mean);
  return worst;
}

constexpr int kRows = 8192;
constexpr int kZero = 7, kTiny = 40, kSpike = 2049, kTieA = 100, kTieB = kRows - 1, kNearA = 3000, kNearB = 5001, kDouble = 6000;

// Columns of different sizes, a common mean and rows of different lengths, as in an output head.
Head Model(int rows, float common) {
  Head head(rows);
  Vec column(kWidth), mean = Gaussian(0.01f * common);
  for (float& c : column) c = std::exp(0.7f * normal(rng));
  for (int r = 0; r < rows; ++r) {
    auto v = Gaussian(0.01f * std::exp(0.3f * normal(rng)));
    for (int i = 0; i < kWidth; ++i) v[i] = (v[i] + mean[i]) * column[i];
    head.Set(r, v);
  }
  return head;
}
// An input that points to some rows, with a top score of about `size`. shape: the size of each column, or null.
Vec Toward(Head& head, std::initializer_list<int> rows, float size, const Vec* shape = nullptr) {
  auto x = Gaussian();
  if (shape) for (int i = 0; i < kWidth; ++i) x[i] *= (*shape)[i];
  for (int r : rows) {
    const auto v = head.Get(r);
    const double scale = 0.6 * std::sqrt(kWidth / Dot(v, v));
    for (int i = 0; i < kWidth; ++i) x[i] += scale * v[i];
  }
  const auto v = head.Get(*rows.begin());
  const double scale = size / std::abs(Dot(x, v));
  for (float& e : x) e = format::Expand(format::Bfloat(e * scale));
  return x;
}

void TestScreen() {
  auto head = Model(kRows, 0.5f);
  std::fill_n(head.Row(kZero), kWidth, 0);
  for (int i = 0; i < kWidth; ++i) head.Row(kTiny)[i] = format::Bfloat(std::ldexp(normal(rng), -int(rng() % 87) - 25));
  auto spike = head.Get(kSpike);
  spike[5] = 40;  // All of its length in one column.
  head.Set(kSpike, spike);
  std::copy_n(head.Row(kTieA), kWidth, head.Row(kTieB));
  std::copy_n(head.Row(kNearA), kWidth, head.Row(kNearB));
  head.Row(kNearB)[11] ^= 1;  // One unit in the last place of one weight.
  auto twice = head.Get(kDouble - 1);
  for (float& v : twice) v *= 2;
  head.Set(kDouble, twice);
  // Inputs with equal columns, and inputs whose columns follow the output norm as the fit expects.
  std::vector<uint16_t> gain(kWidth);
  Vec shape(kWidth);
  double size = 0;
  for (int i = 0; i < kWidth; ++i) {
    double square = 0;
    for (int r = 0; r < kRows; ++r) square += std::pow(double(format::Expand(head.Row(r)[i])), 2);
    gain[i] = format::Bfloat(std::exp(0.4f * normal(rng)));
    shape[i] = float(std::pow(format::Expand(gain[i]), 2.36) * std::pow(square / kRows, 0.676 / 2));
    size += double(shape[i]) * shape[i] / kWidth;
  }
  for (float& v : shape) v /= float(std::sqrt(size));
  const auto plain = rq::host::BuildHost(head.w.data(), kRows), fitted = rq::host::BuildHost(head.w.data(), kRows, gain.data());
  double exact[3];
  for (int variant : {0, 1, 2}) {
    const char* name[] = {"equal inputs", "shaped inputs", "shaped inputs, norm fit"};
    const auto& index = variant == 2 ? fitted : plain;
    const auto* columns = variant ? &shape : nullptr;
    std::vector<Vec> inputs{Toward(head, {kTieA}, 25, columns), Toward(head, {kNearA}, 25, columns), Toward(head, {kNearB, 17}, 30, columns),
                            Toward(head, {kDouble}, 25, columns), Toward(head, {kTieA, kNearA}, 18, columns)};
    for (int i = 0; i < 7; ++i) inputs.push_back(Toward(head, {int(rng() % kRows), int(rng() % kRows)}, 25, columns));
    for (double margin : {0., -6.}) {
      Totals n;
      for (const auto& x : inputs) Screen(head, index, x, margin, &n);
      exact[variant] = n.exact / n.rows;
      // The scales do not fit the inputs in variant 1. The scores are exact all the same.
      if (variant != 1) Check(exact[variant] < 0.05, "too many rows reach the exact stage", exact[variant], 0.05);
      std::printf("PASS %s, margin %.0f: of %d rows, %.1f enter stage 2, %.1f stage 3, %.1f the exact score (%.2f%% pruned)\n",
                  name[variant], margin, kRows, n.rest / inputs.size(), n.refined / inputs.size(), n.exact / inputs.size(),
                  100 * (1 - exact[variant]));
    }
    // Weak and hostile inputs: no pruning is required of them.
    auto outlier = Toward(head, {33}, 25, columns), spiked = outlier, negative = Toward(head, {kDouble}, 25, columns), noise = Gaussian();
    outlier[2953] = 3000;
    std::fill(spiked.begin(), spiked.end(), 0.f);
    spiked[5] = -1;
    for (float& v : negative) v = -v;
    for (const auto& x : {outlier, spiked, negative, noise}) {
      for (double margin : {0., -6.}) Screen(head, index, x, margin, nullptr);
      inputs.push_back(x);
    }
    double error = 0;
    for (const auto& x : inputs) error = std::max(error, WorstError(head, index, x));
    // The largest of 131 thousand errors is near 4.4 deviations for a normal distribution, and the bound allows 8.3.
    Check(error > 0.2 && error < 0.75, "the bound does not fit the errors", error);
    std::printf("PASS bound: the largest of %zu errors is %.2f of the allowance (%.1f deviations)\n", inputs.size() * kRows, error,
                error * rq::kSigmas);
  }
  Check(exact[2] < exact[1], "the fit to the norm does not tighten the bounds", exact[2], exact[1]);
}

void TestNegativeLogits() {
  auto head = Model(2048, 3.f);
  const auto index = rq::host::BuildHost(head.w.data(), head.rows);
  Vec x(kWidth);
  for (int r = 0; r < head.rows; ++r) for (int i = 0; i < kWidth; ++i) x[i] -= format::Expand(head.Row(r)[i]);
  for (float& v : x) v = format::Expand(format::Bfloat(v));
  float top = -INFINITY;
  for (int r = 0; r < head.rows; ++r) top = std::max(top, head.Score(x.data(), r));
  Check(top < 0, "the fixture has a positive score", top);
  for (double margin : {0., -6.}) Screen(head, index, x, margin, nullptr);
  Check(WorstError(head, index, x) < 0.75, "the bound does not fit an input along the mean");
  std::printf("PASS negative logits: the winner has %.4g\n", top);
}

void TestFailClosed() {
  auto head = Model(2048, 0.5f);
  const auto good = rq::host::BuildHost(head.w.data(), head.rows);
  const auto x = Toward(head, {5}, 25);
  for (float bad : {NAN, INFINITY, -INFINITY, 1e30f}) {
    auto y = x;
    y[1234] = bad;
    for (double margin : {0., -6.}) Check(Screen(head, good, y, margin, nullptr).exact == head.rows, "an input without a bound was screened");
  }
  for (float size : {0.f, 1e-30f}) {
    auto y = x;
    for (float& v : y) v *= size;
    Check(Screen(head, good, y, 0, nullptr).exact == head.rows, "an input below the range was screened");
  }
  // Rows without a bound get their exact score. The other rows keep their bounds.
  for (int i = 0; i < kWidth; ++i) head.Row(9)[i] = format::Bfloat(1e-25f * normal(rng));
  head.Row(10)[3] = format::Bfloat(1e30f);
  const auto mixed = rq::host::BuildHost(head.w.data(), head.rows);
  Check(std::isnan(mixed.scales[9].f[0]) && std::isnan(mixed.scales[10].f[2]) && std::isfinite(mixed.slack[0][0]), "row limits");
  auto y = x;
  y[3] = 0;
  const auto n = Screen(head, mixed, y, 0, nullptr);
  Check(n.exact >= 2 && n.exact < head.rows / 20, "rows without a bound", n.exact);
  head.Row(11)[3] = format::Bfloat(NAN);
  Screen(head, rq::host::BuildHost(head.w.data(), head.rows), y, -6, nullptr);
  std::puts("PASS inputs and rows without a bound: exact scores, finite prior");
}

void TestThreshold() {
  for (int i = 0; i < 100000; ++i) {
    const float peak = 30 * normal(rng);
    const double margin = -6. * (rng() % 1000) / 999;
    const float t = rq::Threshold(peak, margin);
    Check(double(t) <= double(peak) + margin && double(nextafterf(t, INFINITY)) > double(peak) + margin, "threshold", t, peak + margin);
  }
  Check(rq::MayReach(1.f, 1.f) && rq::MayReach(NAN, 1.f) && rq::MayReach(-INFINITY, -INFINITY) && !rq::MayReach(0.f, 1.f), "ties");
  std::puts("PASS threshold: rounds down, keeps ties and NaN");
}
}  // namespace

int main() {
  TestTransforms();
  TestThreshold();
  TestScreen();
  TestNegativeLogits();
  TestFailClosed();
}
