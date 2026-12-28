// SPDX-License-Identifier: Apache-2.0
// The race of a request and its draws from the compact packet of the GPU, with the thinking loop guard on and off. The
// guard is a DRY penalty. It must not turn the race off, and a packet draw must be the draw from all logits.
#include "../../engine/ffi/nemochonk_sampling.h"
#include "../../engine/serve/phase_protocol.h"

#include <cassert>
#include <cstdio>
#include <random>

namespace {
using namespace crucible;
using namespace crucible::nemochonk;

sampling::Options Options(double temperature, bool guard) {
  sampling::Options o;
  o.temperature = temperature;
  o.min_p = .005;
  o.seed = 42;
  return guard ? DryPatch{}.Apply(o) : o;
}

void Races() {
  for (bool guard : {false, true}) {
    // The drafts share the noise of the target, and the target needs no full logits.
    const auto o = Options(.7, guard);
    const auto race = TargetRace(o, false, false);
    assert(race.temperature == .7 && race.seed == 42 && race.screen);
    assert(race.margin < .7 * std::log(.005) && race.margin > .7 * std::log(.005) - 1e-5);
    assert(!TargetRace(o, false, true).screen);
    assert(!TargetRace(o, true, false).screen && TargetRace(o, true, false).temperature == 0);
    // A greedy request can always keep a winner that no penalty lowers. A grammar with a penalty reads all logits.
    const auto greedy = Options(0, guard);
    assert(TargetRace(greedy, false, false).screen && !TargetRace(greedy, false, false).temperature);
    assert(TargetRace(greedy, true, false).screen == !guard);
    for (int i = 0; i < 5; ++i) {
      auto other = o;
      if (i == 0) other.presence_penalty = .5;
      if (i == 1) other.repetition_penalty = 1.1;
      if (i == 2) other.top_k = 40;
      if (i == 3) other.top_p = .9;
      if (i == 4) other.min_p = 0;
      const auto r = TargetRace(other, false, false);
      assert(!r.temperature && !r.screen);
    }
  }
  std::puts("PASS races: the loop guard keeps the keyed race and the screen");
}

// Each logit that can pass the min-p rule, like the screen of the device.
Packet Screen(const std::vector<float>& logits, const Race& race) {
  Packet p{};
  const float cut = *std::max_element(logits.begin(), logits.end()) + float(race.margin);
  for (int id = 0; id < kVocab; ++id) {
    if (logits[id] < cut) continue;
    assert(p.count < Packet::capacity);
    p.items[p.count++] = {id, logits[id]};
  }
  return p;
}

void Draws() {
  std::mt19937 rng(7);
  std::normal_distribution<float> normal;
  std::vector<float> logits(kVocab);
  for (auto& v : logits) v = -20 + normal(rng);
  std::vector<int> text(40);
  for (auto& id : text) id = 100 + int(rng() % 5000);
  int compact = 0, full = 0, changed = 0;
  for (int trial = 0; trial < 600; ++trial) {
    const auto o = Options(trial % 2 ? 1 : .6, trial % 5 != 0);
    // Some copies of a text. After three of them, the guard lowers the token that would continue the next copy.
    sampling::PenaltyHistory history(text, 0, kVocab);
    const int copies = 1 + int(rng() % 8), cut = int(rng() % text.size());
    for (int i = text.size(); i < copies * int(text.size()) + cut; ++i) history.Add(text[i % text.size()]);
    const int next = text[cut];
    auto row = logits;
    for (int i = 0; i < 6; ++i) row[rng() % kVocab] = 5 + normal(rng);
    row[next] = 5 + normal(rng);
    const auto p = Screen(row, TargetRace(o, false, false));
    const uint64_t position = rng() % 100000;
    const int want = sampling::Draw(row, o, history, position);
    if (const auto got = PacketDraw(p, o, history, position)) {
      assert(*got == want);
      ++compact;
      auto plain = o;
      plain.dry_multiplier = 0;
      changed += *got != sampling::Draw(row, plain, history, position);
    } else {
      // Only a lower maximum can let a token in that the screen left out.
      assert(history.DryPenalty(int(std::max_element(row.begin(), row.end()) - row.begin()), o) > 0);
      ++full;
    }
  }
  std::printf("PASS packet draws: %d from packets, %d of them with an effect of the guard, %d from all logits\n", compact,
              changed, full);
  assert(compact > 400 && changed > 10 && full > 20);

  // A packet that overflowed, holds a value that is not finite, or belongs to other rules cannot decide.
  const sampling::PenaltyHistory history(text, 0, kVocab);
  const auto o = Options(1, true);
  Packet p{2, {{5, 1.f}, {6, 0.f}}};
  assert(PacketDraw(p, o, history, 1) && !PacketDraw(p, o, {}, 1) && !PacketDraw(p, Options(0, true), history, 1));
  p.items[1].value = NAN;
  assert(!PacketDraw(p, o, history, 1));
  for (int count : {0, -1, Packet::capacity + 1}) {
    p.count = count;
    assert(!PacketDraw(p, o, history, 1));
  }
}
}  // namespace

int main() {
  Races();
  Draws();
}
