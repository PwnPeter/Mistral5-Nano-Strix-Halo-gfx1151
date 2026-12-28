// SPDX-License-Identifier: Apache-2.0
// The host state of a prompt pass: when a wait sleeps (pass_wait.h), which rows the last layers skip (final_rows.h), and
// the plan of the expert tiles (kernels/route_tiles.h).
#include "../../engine/model/nemochonk/dflash2_geometry.h"
#include "../../engine/model/nemochonk/final_rows.h"
#include "../../engine/model/nemochonk/kernels/route_tiles.h"
#include "../../engine/model/nemochonk/pass_wait.h"

#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace crucible::nemochonk;

namespace {

// A device that is done at the third test after each record.
struct FakeEvent {
  static inline int records = 0;
  int left = 0;
  void Record() { ++records, left = 2; }
  bool Ready() { return left-- == 0; }
};
using Wait = PassWait<FakeEvent>;

int Records(auto&& run) {
  const int before = FakeEvent::records;
  run();
  return FakeEvent::records - before;
}

void TestOneSleepForEachLongPass() {
  Wait wait;
  assert(Records([&] { assert(wait.Sleep() == 0); }) == 0);
  wait.Begin(true);
  assert(Records([&] { assert(wait.Sleep() == 2 && wait.Sleep() == 0); }) == 1);
}

// A long pass without logits has no wait of its own. The decode step after it must not sleep.
void TestDecodeStepDoesNotInheritTheWait() {
  Wait wait;
  wait.Begin(true);
  wait.Begin(false);
  assert(Records([&] { assert(wait.Sleep() == 0); }) == 0);
}

// Layers of a long pass, a decode step in a pause, the other layers, and the logits.
void TestLayerPause() {
  Wait wait;
  wait.Begin(true);
  assert(Records([&] {
    const Wait::Pause pause(wait);
    wait.Begin(false);
    assert(Records([&] { wait.Sleep(); }) == 0);
  }) == 1);
  assert(Records([&] { assert(wait.Sleep() == 2); }) == 1);

  // A decode step that throws, or a long pass in the pause, leaves the state of the outer pass.
  wait.Begin(true);
  try {
    const Wait::Pause pause(wait);
    wait.Begin(false);
    throw std::runtime_error("decode");
  } catch (const std::runtime_error&) {
  }
  assert(wait.Sleep() == 2);
  wait.Begin(false);
  assert(Records([&] {
    const Wait::Pause pause(wait);
    wait.Begin(true);
  }) == 0);
  assert(wait.Sleep() == 0);
}

void TestShortPrompt() {
  using namespace final_rows;
  static_assert(kShortPrompt == 32);
  for (int rows = 1; rows <= kShortPrompt; ++rows) {
    for (int logits = 0; logits <= std::min(16, rows); ++logits) {
      int passes = 0, start = 0, feedback = 0;
      StrandPrompt(rows, logits, 16, [&](int first, int n, int read) {
        assert(first == start && n > 0 && n <= 16 && start + n <= rows);
        assert(read <= n && read == (start + n == rows ? logits : 0));
        feedback += n - (start == 0);
        start += n;
        ++passes;
      });
      assert(start == rows && passes == (rows + 15) / 16 && feedback == rows - 1);
    }
  }
}

void TestSkippedRows() {
  using final_rows::Skipped;
  assert(Skipped(8192, 1, 65) == 8064 && Skipped(8192, 2048, 65) == 6144 && Skipped(16384, 1, 65) == 16256);
  assert(Skipped(128, 1, 65) == 0 && Skipped(255, 1, 65) == 0 && Skipped(256, 1, 65) == 128);
  assert(Skipped(100, 2048, 65) == 0 && Skipped(1, 1, 65) == 0);
  for (int m = 1; m <= 1200; ++m)
    for (int read : {1, 127, 128, 129, 512, 2048})
      for (int tile_min : {final_rows::kShortPrompt + 1, 65, 128, 300}) {
        const int skipped = Skipped(m, read, tile_min), left = m - skipped;
        assert(skipped >= 0 && skipped % 128 == 0);
        assert(!skipped || (left >= read && left >= 128 && left >= tile_min && skipped >= left));
      }
}

// A drafter reads the last rows of its tap. A tap of the last sublayer gets only the rows that were not skipped.
void TestTapsKeepTheirRows() {
  NemoDFlashGeometry geometry = kNemoDFlashTlwu;
  geometry.target_layer_ids[size_t(geometry.num_taps) - 2] = geometry.tap_sublayer_ids[size_t(geometry.num_taps) - 2] = 71;
  assert(geometry.IsValid() && geometry.TapSlotForSublayer(71) >= 0);
  const int sublayers = int(kPattern.size()), window = geometry.MaxLayerWindow();
  for (int m : {8192, 5000, 4096, 2048, 300}) {
    const int skipped = final_rows::Skipped(m, window, 65);
    for (int sublayer = 0; sublayer < sublayers; ++sublayer) {
      if (geometry.TapSlotForSublayer(sublayer) < 0) continue;
      // The input of the sublayer holds the rows of the pass from `first` on, and CaptureTap writes them from `to` on.
      const int first = sublayer + 1 == sublayers ? skipped : 0;
      const int to = final_rows::First(size_t(sublayer), size_t(sublayers), skipped);
      std::vector<int> tap(size_t(m), -1);
      for (int r = first; r < m; ++r) tap[size_t(to + r - first)] = r;
      for (int r = std::max(0, m - window); r < m; ++r) assert(tap[size_t(r)] == r);
    }
  }
}

// counts: the routes of each expert. The pairs and the single tiles of a plan cover every route once.
void CheckPanels(const std::vector<int>& counts) {
  using namespace kernels;
  const int slots = std::accumulate(counts.begin(), counts.end(), 0), bound = TileBound<256>(slots);
  assert(bound && bound <= TileBound<128>(slots));
  std::vector<Tile> tiles(static_cast<size_t>(bound));
  std::vector<int> owner, visits(static_cast<size_t>(slots));
  int head = 0, back = 0;
  for (int id = 0; id < int(counts.size()); ++id) {
    const int n = counts[size_t(id)], pairs = Pairs(n), single = n > 256 * pairs;
    if (!n) continue;
    assert(head + single + back + pairs <= bound);
    PlanPanels(tiles.data(), bound, head, back, id, int(owner.size()), n);
    head += single, back += pairs;
    owner.insert(owner.end(), size_t(n), id);
  }
  const auto read = [&]<bool Pair>() {
    int active = 0;
    for (int block = 0; block < PanelBlocks<Pair>(slots); ++block) {
      const Tile t = PanelTile<Pair>(tiles.data(), slots, block);
      if (!t.span) continue;
      assert((t.span > 128) == Pair && t.span == t.count && t.span <= 256);
      ++active;
      for (int i = t.first; i < t.first + t.span; ++i) assert(owner.at(size_t(i)) == t.expert && ++visits.at(size_t(i)) == 1);
    }
    assert(active == (Pair ? back : head));
  };
  read.operator()<true>();
  read.operator()<false>();
  assert(std::accumulate(visits.begin(), visits.end(), 0) == slots);
}

void TestExpertPanels() {
  for (int n=129;n<=256;++n) {
    const kernels::Tile t{29,13,n,n};
    const auto a=kernels::PanelHalf(t,0),b=kernels::PanelHalf(t,1);
    assert(a.first==13 && a.first+a.span==b.first && b.first+b.span==13+n);
    assert(a.expert==29 && b.expert==29 && a.span%16==0 && a.span<=128 && b.span<=128);
    assert(a.span/16-(b.span+15)/16<=1 && a.span>=b.span && b.span>0);
  }
#if defined(NEMOCHONK_PREFILL_16K)
  constexpr int kSlots = 163840;
  static_assert(kernels::PanelBlocks<true>(kSlots) == 894);
  // Saturate the bound with 513 active buckets and put the final 127 routes in the last pair.
  std::vector<int> tight(513, 129);
  for (int i = 0; i < 381; ++i) tight[size_t(i)] += 256;
  tight.back() += 127;
  assert(std::accumulate(tight.begin(), tight.end(), 0) == kSlots);
  CheckPanels(tight);
#else
  constexpr int kSlots = 40960;
#endif
  assert(!kernels::TileBound<256>(0) && !kernels::TileBound<256>(163841));
  for (int n = 1; n <= 1025; ++n) CheckPanels({n});
  CheckPanels({kSlots});
  CheckPanels(std::vector<int>(513, 129 * (kSlots / 40960) / 2));
  CheckPanels(std::vector<int>(512, kSlots / 512));
  CheckPanels({1, 128, 129, 255, 256, 257, 384, 385, 8192});
  std::mt19937 rng(395);
  for (int run = 0; run < 100; ++run) {
    std::vector<int> counts(513);
    const int n = 1 + int(rng() % kSlots);
    for (int i = 0; i < n; ++i) ++counts[rng() % (run % 2 ? 513 : 11)];
    CheckPanels(counts);
  }
}

}  // namespace

int main() {
  TestOneSleepForEachLongPass();
  TestDecodeStepDoesNotInheritTheWait();
  TestLayerPause();
  TestShortPrompt();
  TestSkippedRows();
  TestTapsKeepTheirRows();
  TestExpertPanels();
  std::puts("nemochonk_prompt_pass_test: PASS");
  return 0;
}
