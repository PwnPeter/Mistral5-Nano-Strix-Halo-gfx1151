// SPDX-License-Identifier: Apache-2.0
// The math of the three-stage head screen, on its scalar reference: the rotation and the two scales keep every product, no
// row that can win is missing, and each score that it returns has the bits of the full readout. For the wide races: no
// two-bit bound is below its score, the tail covers the omitted mass, and a draw from a packet is the draw from all logits.
// clang++ -std=c++20 -O2 tests/nemochonk/test_rabitq_screen.cc -o test-rabitq-screen
#ifdef __APPLE__
extern "C" char** environ;  // The engine's switches take it from unistd.h, which only has it on Linux.
#endif
#include "../../engine/ffi/nemochonk_sampling.h"
#include "../../engine/gfx1151/cache_hints.h"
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
// Portable deterministic Box-Muller normal so libstdc++ and libc++ draw identical fixtures.
struct PortableNormal {
  bool cached = false;
  float spare = 0.f;
  float operator()(std::mt19937& g) {
    if (cached) { cached = false; return spare; }
    const double u1 = (double(g()) + 0.5) / 4294967296.0;
    const double u2 = (double(g()) + 0.5) / 4294967296.0;
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = 6.28318530717958647692 * u2;
    spare = float(r * std::sin(theta));
    cached = true;
    return float(r * std::cos(theta));
  }
} normal;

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
  for (int i = 0; i < kWidth; ++i) {
    const float z = normal(rng);
    const int exp = -int(rng() % 87) - 25;
    head.Row(kTiny)[i] = format::Bfloat(std::ldexp(z, exp));
  }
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
  const auto make_inputs = [&](const Vec* columns) {
    std::vector<Vec> out{Toward(head, {kTieA}, 25, columns), Toward(head, {kNearA}, 25, columns), Toward(head, {kNearB, 17}, 30, columns),
                         Toward(head, {kDouble}, 25, columns), Toward(head, {kTieA, kNearA}, 18, columns)};
    for (int i = 0; i < 7; ++i) {
      const int r0 = int(rng() % kRows), r1 = int(rng() % kRows);
      out.push_back(Toward(head, {r0, r1}, 25, columns));
    }
    return out;
  };
  const auto equal_inputs = make_inputs(nullptr);
  const auto shaped_inputs = make_inputs(&shape);
  double exact[3];
  for (int variant : {0, 1, 2}) {
    const char* name[] = {"equal inputs", "shaped inputs", "shaped inputs, norm fit"};
    const auto& index = variant == 2 ? fitted : plain;
    const auto* columns = variant ? &shape : nullptr;
    auto inputs = variant ? shaped_inputs : equal_inputs;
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

template <class T> void CheckLoads() {
  alignas(16) uint32_t words[32];
  for (uint32_t& w : words) w = uint32_t(rng());
  const auto* p = reinterpret_cast<const T*>(words);
  for (size_t i = 0; i < sizeof(words) / (sizeof(T)); ++i) {
    const T got = crucible::LoadOnce(p + i);
    Check(!std::memcmp(&got, reinterpret_cast<const char*>(words) + i * sizeof(T), sizeof(T)), "LoadOnce", double(i));
  }
}
void TestLoadOnce() {
  struct Two { float x, y; };
  struct alignas(16) Four { uint32_t v[4]; };
  CheckLoads<uint32_t>(), CheckLoads<float>(), CheckLoads<Two>(), CheckLoads<Four>();
  std::puts("PASS LoadOnce: the bits of a plain load");
}

Vec Scores(const Head& head, const Vec& x) {
  Vec want(head.rows);
  for (int r = 0; r < head.rows; ++r) want[r] = head.Score(x.data(), r);
  return want;
}
// The screen of a wide race against the scores of all rows. Returns the tail, in weights of the best row.
double WideScreen(const Head& head, const rq::host::Index& index, const Vec& x, const Vec& want, double margin, float rate, Vec& got,
                  size_t* bounds, int* scored) {
  Vec prior(head.rows, NAN);
  got.assign(head.rows, NAN);
  float top = -INFINITY;
  for (float v : want) if (v > top) top = v;
  unsigned long long units = 0;
  *scored = rq::host::ScreenHost(index, x.data(), margin, prior.data(), got.data(), [&](int r) { return want[r]; }, rate, &units).exact;
  const auto a = rq::host::RotateHost(rq::host::ScaleHost(x.data(), index.factors.inverse, index.factors.mean, 1 / rq::kMeanScale));
  float square = 0, peak = 0;
  for (float v : a) square = fmaf(v, v, square), peak = std::max(peak, std::fabs(v));
  const float add = rq::Allowance(index.slack[2][0], index.slack[2][1], sqrtf(square), peak / rq::kInputMax);
  double omitted = 0;
  for (int r = 0; r < head.rows; ++r) {
    if (got[r] == -INFINITY && !Same(want[r], got[r])) {
      // An omitted row leaves its two-bit estimate in prior.
      Check(want[r] <= prior[r] + index.scales[r].f[2] * add, "a two-bit bound is below the score", prior[r], want[r]);
      ++*bounds;
      Check(double(want[r]) - top < margin, "a wide race misses a candidate", want[r], top);
    } else Check(Same(got[r], want[r]), "a wide score differs from the readout", got[r], want[r]);
    if (double(want[r]) - top < margin) omitted += std::exp((double(want[r]) - top) * rate);
  }
  const double tail = double(units) * 0x1p-32;
  if (std::isfinite(top)) Check(omitted <= tail, "the tail does not cover the omitted rows", tail, omitted);
  return tail;
}

void TestWideBounds() {
  size_t bounds = 0;
  int scored = 0;
  for (float common : {0.f, 0.5f, 3.f}) {
    auto head = Model(2560, common);
    std::fill_n(head.Row(kZero), kWidth, 0);
    auto spike = head.Get(kSpike);
    spike[5] = 40;
    head.Set(kSpike, spike);
    const auto index = rq::host::BuildHost(head.w.data(), head.rows);
    std::vector<Vec> inputs{Gaussian(), Toward(head, {kSpike}, 25), Toward(head, {kZero + 1, 17}, 40), Toward(head, {33}, 300)};
    inputs.push_back(inputs[2]);
    inputs.back()[2953] = 3000;  // One large value.
    inputs.push_back(inputs[3]);
    for (float& v : inputs.back()) v = -v;
    // The worst case of the two-bit codes would be an input along the error of one row. The mean of all rows is another.
    Vec mean(kWidth);
    for (int r = 0; r < head.rows; ++r) for (int i = 0; i < kWidth; ++i) mean[i] += format::Expand(head.Row(r)[i]);
    inputs.push_back(mean);
    Vec got;
    for (const auto& x : inputs) {
      const auto want = Scores(head, x);
      for (const auto& [margin, rate] : {std::pair{0., 1.f}, {-11.5, 1.f}, {-16., 1.f}, {-12., 1.25f}})
        WideScreen(head, index, x, want, margin, rate, got, &bounds, &scored);
    }
    for (float bad : {NAN, INFINITY, 1e30f}) {
      auto x = inputs[2];
      x[7] = bad;
      WideScreen(head, index, x, Scores(head, x), -15, 1, got, &bounds, &scored);
      Check(scored == head.rows, "a wide race screened an input without a bound", scored);
    }
  }
  Check(bounds > 50000, "the fixture leaves too few bounds", double(bounds));
  Check(rq::TailUnits(0) == 1 && rq::TailWeight(true, 1e30f, 0, {-15, 1}) >= std::exp(-15.) * (1 - 1e-6), "tail units");
  std::printf("PASS wide races: 0 of %zu two-bit bounds below the score, each tail covers the omitted mass\n", bounds);
}

namespace nn = crucible::nemochonk;
namespace sampling = crucible::sampling;
// The packet that SelectTarget makes of a screened row. The device lists the tokens in any order.
nn::Packet Pack(const Vec& scores, double margin, unsigned long long tail) {
  nn::Packet p{};
  p.tail = tail;
  const double top = *std::max_element(scores.begin(), scores.end());
  std::vector<int> ids(scores.size());
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = int(i);
  std::shuffle(ids.begin(), ids.end(), rng);
  for (int id : ids) {
    if (double(scores[id]) - top < margin) continue;
    if (p.count < nn::Packet::capacity) p.items[p.count] = {id, scores[id]};
    ++p.count;
  }
  return p;
}
sampling::Options Filters(double temperature, int top_k, double top_p, double min_p) {
  sampling::Options o;
  o.temperature = temperature, o.top_k = top_k, o.top_p = top_p, o.min_p = min_p, o.seed = 0x5eed;
  return o;
}

// From a hidden row to the token, against the draw from the logits of the whole vocabulary.
void TestWideDraws() {
  constexpr int kDraws = 200;
  if constexpr (!nn::wave18::screen_bound_topp) return;
  auto head = Model(2560, 0.5f);
  const auto index = rq::host::BuildHost(head.w.data(), head.rows);
  std::vector<Vec> inputs, scores;
  for (float size : {14.f, 18.f, 22.f, 26.f, 34.f})
    for (int i = 0; i < 2; ++i) inputs.push_back(Toward(head, {int(rng() % head.rows), int(rng() % head.rows)}, size));
  for (const auto& x : inputs) scores.push_back(Scores(head, x));
  // Pure large top-k (k > 4 without top_p or min_p) bypasses the wide screen to avoid fallback overhead.
  Check(!nn::TargetRace(Filters(1., 40, 1., 0.), false, false).screen, "pure large top_k skips wide screen");
  struct Case { const char* name; int top_k; double top_p, min_p; } cases[] = {
      {"top_k 4", 4, 1, 0}, {"top_p 0.95", 0, .95, 0}, {"top_k 40, top_p 0.95, min_p 0.05", 40, .95, .05},
      {"top_k 40, min_p 0.05", 40, 1, .05}, {"top_p 0.9, min_p 0.02", 0, .9, .02}, {"top_k 1", 1, 1, 0}, {"top_p 0", 0, 0, 0}};
  for (const auto& c : cases) {
    int proven = 0, full = 0;
    for (double temperature : {.3, .7, 1., 1.6})
      for (size_t input = 0; input < inputs.size(); ++input) {
        const auto o = Filters(temperature, c.top_k, c.top_p, c.min_p);
        const auto race = nn::TargetRace(o, false, false);
        Check(race.screen && race.wide && race.margin >= nn::kWideMargin && race.margin < 0, "race", race.margin);
        Vec got, logits(nn::kVocab, -INFINITY);
        size_t bounds = 0;
        int scored = 0;
        std::copy(scores[input].begin(), scores[input].end(), logits.begin());
        const float rate = race.tail ? float(1 / temperature) : 0;
        const double tail = WideScreen(head, index, inputs[input], scores[input], race.margin, rate, got, &bounds, &scored);
        const auto p = Pack(got, race.margin, race.tail ? (unsigned long long)(tail * 0x1p32) : 0);
        const auto all = sampling::FromLogits(logits, o);
        for (int position = 0; position < kDraws; ++position) {
          const auto token = nn::PacketDraw(p, o, {}, position);
          if (!token) { full += kDraws; break; }  // The proof does not depend on the noise.
          ++proven;
          Check(*token == all.KeyedSample(o.seed, position), c.name, *token, all.KeyedSample(o.seed, position));
          if (position < 2) Check(*token == sampling::Draw(logits, o, {}, position), c.name, *token);
        }
      }
    Check(proven >= kDraws, "no packet proves its draw", proven);
    std::printf("PASS %s: %d draws from packets equal the full draws, %d need the full readout\n", c.name, proven, full);
  }
}

// Packets that do not decide the draw, each next to one that does.
void TestWideFallback() {
  if constexpr (!nn::wave18::screen_bound_topp) return;
  const auto draw = [](const nn::Packet& p, const sampling::Options& o) { return nn::PacketDraw(p, o, {}, 3); };
  // Weights of 1 and about 0.64, and a mass of 0.05 below the margin. With top_p 0.6, the first token is the nucleus of a sum
  // below 1 / 0.6. The listed sum is below it and the full one above. The omitted mass is far below (1 - top_p) times the
  // listed one, so a test of that alone would draw from the wrong nucleus.
  const auto nucleus = Filters(1, 0, .6, 0);
  constexpr double low = -15.5;
  Vec logits(nn::kVocab, float(low));
  const double hidden = std::exp(low) * (nn::kVocab - 2);
  logits[5] = 0, logits[9] = float(std::log(1 / .6 - 1 - hidden / 2));
  const auto race = nn::TargetRace(nucleus, false, false);
  auto p = Pack(logits, race.margin, 0);
  Check(p.count == 2, "the fixture lists two tokens", p.count);
  Check(sampling::FromLogits(logits, nucleus).Ids().size() == 2, "the full nucleus has two tokens");
  auto listed = logits;
  for (int i = 0; i < nn::kVocab; ++i) if (i != 5 && i != 9) listed[i] = -INFINITY;
  Check(sampling::FromLogits(listed, nucleus).Ids().size() == 1, "the listed nucleus has one token");
  Check(hidden < .4 * (1 / .6 - hidden / 2), "the omitted mass is small");
  Check(!draw(p, nucleus), "an open nucleus was drawn");
  p.tail = (unsigned long long)(hidden * 1.001 * 0x1p32);
  Check(!draw(p, nucleus), "an open nucleus was drawn with its mass");
  p.tail = (unsigned long long)(hidden * 0.4 * 0x1p32);
  Check(draw(p, nucleus) == 5, "a closed nucleus was not drawn");

  // Two of forty tokens.
  p = nn::Packet{2, {{5, 0.f}, {9, -1.f}}};
  Check(!draw(p, Filters(1, 40, 1, 0)), "top-k drawn from too few tokens");
  Check(draw(p, Filters(1, 2, 1, 0)).has_value() && draw(p, Filters(1, 40, 1, .05)).has_value(), "top-k with all of its tokens");
  Check(draw(p, Filters(1, 40, .95, 0)).has_value(), "top-k bounds the mass outside the list");
  Check(!draw(p, Filters(1, 40, .99999, 0)), "a nucleus of almost all of the mass");
  Check(!draw(p, Filters(2, 0, .95, 0)), "a temperature that leaves too much mass");
  for (const auto& o : {Filters(1, 2, 1, 0), Filters(1, 40, .95, 0), Filters(.5, 0, .5, 0)}) {
    auto q = p;
    Check(draw(q, o).has_value(), "a valid packet");
    q.items[1].value = NAN;
    Check(!draw(q, o), "a packet with NaN");
    for (int count : {0, -1, nn::Packet::capacity + 1}) {
      q = p, q.count = count;
      Check(!draw(q, o), "a packet without its tokens", count);
    }
    auto other = o;
    other.presence_penalty = .5;
    Check(!draw(p, other), "a penalized request");
  }
  // A temperature whose inverse has no FP32 value gets no mass from the device.
  Check(!nn::TargetRace(Filters(1e-40, 0, .9, 0), false, false).tail, "tiny temperature");
  std::puts("PASS fallback: open nuclei, short top-k lists, overflow and NaN need the full readout");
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
  TestLoadOnce();
  TestWideFallback();
  TestWideBounds();
  TestWideDraws();
}
