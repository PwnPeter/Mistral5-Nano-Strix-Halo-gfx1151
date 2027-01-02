// SPDX-License-Identifier: Apache-2.0
// Link the same backend as the plugin. Lookup is a batch-v1 option, so the
// public session C ABI cannot request it and copy full logits in one test.
#include "../../engine/ffi/backend.h"
#include "../../engine/runtime/draft_policy.h"
#include "../../engine/runtime/sha256.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>

namespace {
using namespace crucible::ffi;
constexpr int kLength=128;
// Tekken v15. Rename by_content to seen in a Python duplicate-file finder.
// Unchanged lines give long matches. Each rename breaks a copied span.
constexpr int prompt[]={
    1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3,203256,1327,
    10995,1834,26912,1376,15404,1046,12813,1327,8030,13488,4035,3756,1369,4558,177335,2644,
    20768,1010,4558,41793,2644,179454,2733,2884,3882,2564,124930,30251,1058,20768,3620,1284,
    1834,9443,1354,179454,25612,1472,1284,1476,5336,1320,33493,30251,5615,172169,120124,13782,
    1708,1358,1784,5336,6502,10400,1622,1413,1913,5336,6502,2484,1121,207110,13698,1483,
    1834,9443,1091,8261,101041,3549,1371,9443,3233,19012,20897,1472,1284,1476,5022,1044,
    5160,1320,1834,9443,31940,13698,1358,1784,8787,63061,1041,1453,1032,1050,1708,1483,
    9757,1010,1358,1834,26912,1354,179454,25612,1472,1358,1476,5336,1320,5160,1708,1483,
    1834,26912,1091,8261,12284,55416,1622,3233,19012,20897,1472,1358,1476,24098,1320,1834,
    26912,34345,13698,1483,1784,8787,5363,27852,1041,2485,1032,1049,1708,1678,16964,5022,
    1044,24098,2733,1414,6044,2061,2075,2576,52537,4512,72526,1284,1476,5022,1044,36156,
    1320,3882,2564,124930,129161,2496,18299,149817,1358,4123,29225,1044,36156,1472,4,34,
    35};

void Check(bool ok,const char* message) {
  if (!ok) throw std::runtime_error(message);
}
#ifdef NEMO_LOOKUP_HOST_TEST
// Replay edits against the linear reference, including a gap older than the default ring.
void CheckHostLookup() {
  using crucible::LookupIndex;
  for (int minimum : {1,4,5,8,32}) {
    std::vector<int> history(std::begin(prompt),std::end(prompt));
    history.resize(33000,0);
    LookupIndex index(minimum,history.size()+std::size(prompt),LookupIndex::Mode::PrimaryOnly);
    index.Append(history);
    const auto single=LookupIndex::ExpectedMemoryBytes(minimum,index.WindowCapacity(),LookupIndex::Mode::PrimaryOnly);
    Check(index.MemoryBytes()==single && single==LookupIndex::ExpectedMemoryBytes(4,index.WindowCapacity()),
          "fixed lookup allocated a short-anchor table");
    int hits=0,misses=0;
    for (int token:prompt) {
      if (token==1834) token=42;
      history.push_back(token);
      index.Append({&token,1});
      const auto proposal=index.Draft(7);
      Check(proposal==crucible::LookupDraft(history,7,minimum),"edit differs from linear lookup");
      if (proposal.empty()) ++misses; else ++hits;
    }
    Check(hits && misses,"edit must cover both hits and misses");
  }
}

// Request-local rename-aware CopySuffix parity corpus (adapted from basalt MIT / Splash v1.5.0) +
// Crucible ring-buffer eviction, Truncate(), MemoryBytes(), and Tekken v15 by_content->seen verification.
void CheckRenameAwareCopySuffix() {
  using crucible::LookupIndex;
  const auto proposes = [](const LookupIndex& idx, std::initializer_list<int> want, int min_m = 3) {
    const auto p = idx.CopySuffixPropose(int(want.size()), min_m);
    return p.tokens.size() == want.size() && std::equal(want.begin(), want.end(), p.tokens.begin());
  };
  const auto agrees = [](LookupIndex d, std::initializer_list<int> taken) {
    const std::vector<int> extra(taken.begin(), taken.end());
    const auto before = d.CopySuffixPropose(3, 3);
    const auto a = d.CopySuffixProposeAfter(extra, 3, 3);
    const auto after_look = d.CopySuffixPropose(3, 3);
    if (before.tokens != after_look.tokens || before.match_len != after_look.match_len) return false;
    d.Append(extra);
    const auto b = d.CopySuffixPropose(3, 3);
    return !a.tokens.empty() && a.tokens == b.tokens && a.match_len == b.match_len && d.CopySuffixLength() == a.match_len;
  };

  const std::vector<int> src{100, 101, 102, 103, 7,   8,   104, 105, 106, 107, 7,
                             8,   108, 109, 110, 111, 112, 7,   8,   113, 114, 115};
  const auto after = [&](std::initializer_list<int> reply, bool mark_prompt = true, bool batched = false) {
    LookupIndex d(3, 4096, LookupIndex::Mode::PrimaryOnly);
    if (mark_prompt) d.MarkAndAppendPrompt(src);
    else d.Append(src);
    const int sep = 1;
    d.Append({&sep, 1});
    if (batched) {
      const std::vector<int> all(reply.begin(), reply.end());
      d.Append(all);
    } else {
      for (const int t : reply) {
        d.Append({&t, 1});
        (void)d.CopySuffixPropose(1, 3);
      }
    }
    return d;
  };

  // 1. Learned rename proposed across all occurrences (single-token AND batched DFlash-2 append).
  for (const bool batched : {false, true}) {
    auto d = after({100, 101, 102, 103, 9, 104, 105, 106}, true, batched);
    Check(proposes(d, {107, 9, 108, 109, 110, 111, 112, 9, 113}),
          "a rename seen once is proposed wherever the old name stands");
    Check(proposes(d, {107, 9}) && proposes(d, {107}), "a shorter proposal is the same one cut");
    const std::array<int, 4> taken{107, 9, 108, 109};
    const auto a = d.CopySuffixProposeAfter(taken, 3, 3);
    d.Append(taken);
    const auto b = d.CopySuffixPropose(3, 3);
    Check(a.tokens.size() == 3 && a.tokens == b.tokens && a.tokens[0] == 110 &&
              d.CopySuffixLength() == 7 && a.match_len == 7,
          "copy keeps place and length across rename, and lookahead agrees");
  }

  // 2. Lookahead agrees when reply rejects rename or learns rename mid-extra.
  const std::initializer_list<int> renamed{100, 101, 102, 103, 9,   104, 105, 106,
                                           107, 9,   108, 109, 110, 111, 112};
  Check(agrees(after(renamed), {7}) && agrees(after(renamed), {7, 8, 113}),
        "lookahead agrees where reply keeps old name");
  Check(agrees(after({100, 101, 102, 103}), {9, 104, 105, 106}),
        "lookahead agrees where rename is learned on the way");

  // 3. Expanding rename (7, 8 -> 9, 9, 9) and resuming mid-replacement.
  Check(proposes(after({100, 101, 102, 103, 9, 9, 9, 104, 105, 106, 107, 9}), {9, 9, 108}),
        "proposal starts inside longer new name");

  // 4. Mid-replacement rejection rolls back break start and relearns cleanly.
  {
    auto partial = after({100, 101, 102, 103, 9, 9, 9, 104, 105, 106, 107, 9});
    const std::vector<int> rollback{42, 108, 109, 110};
    partial.Append(rollback);
    Check(proposes(partial, {111, 112, 9, 42, 113}), "partial replacement rejection rolls back and relearns");
  }

  // 5. Rejected rename is forgotten; copy continues with old name (length 13).
  Check(proposes(after({100, 101, 102, 103, 9, 104, 105, 106, 107, 7, 8, 108, 109, 110}), {111, 112, 7, 8, 113}),
        "unfollowed rename is forgotten");
  const auto again = after({100, 101, 102, 103, 9, 104, 105, 106, 107, 9, 108, 109, 110, 111, 112, 7, 8, 113});
  Check(proposes(again, {114, 115}) && again.CopySuffixLength() == 13, "copy continues where reply keeps old name");

  // 6. Pure insertion is not a rename; unmarked self-copy learns no rename.
  Check(proposes(after({100, 101, 102, 103, 50, 7, 8, 104, 105, 106}), {107, 7, 8, 108}), "insertion is no rename");
  Check(proposes(after({100, 101, 102, 103, 9, 104, 105, 106}, false), {107, 7, 8, 108}), "unmarked learns no rename");

  // 7. Request-local Clear/reset isolates sessions completely.
  {
    auto d = after({100, 101, 102, 103, 9, 104, 105, 106});
    d.Clear();
    d.MarkAndAppendPrompt(src);
    const std::array<int, 4> start{1, 104, 105, 106};
    d.Append(start);
    Check(proposes(d, {107, 7, 8, 108}), "fresh/cleared index forgets previous request renames");
  }

  // 8. Truncated prompt boundary: old name and resync must stand wholly inside prompt.
  {
    LookupIndex end(3, 4096, LookupIndex::Mode::PrimaryOnly);
    end.MarkAndAppendPrompt(std::span(src).first(7));
    for (const int t : {1, 100, 101, 102, 103, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9}) end.Append({&t, 1});
    Check(end.Size() == 24, "source ending in break is not read past prompt");

    const auto first_tok = [](const std::vector<int>& pr, std::initializer_list<int> rep) {
      LookupIndex s(3, 4096, LookupIndex::Mode::PrimaryOnly);
      s.MarkAndAppendPrompt(pr);
      for (const int t : rep) s.Append({&t, 1});
      const auto p = s.CopySuffixPropose(1, 3);
      return p.tokens.empty() ? -1 : p.tokens[0];
    };
    Check(first_tok({100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7},
                    {8, 100, 101, 102, 103, 9, 104, 105, 106, 107}) == 7 &&
              first_tok({100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7, 8},
                        {1, 100, 101, 102, 103, 9, 104, 105, 106, 107}) == 9,
          "name cut by end of prompt is not replaced");
    Check(first_tok({110, 111, 112, 7, 8, 113, 100, 101, 102, 103, 7},
                    {8, 104, 105, 106, 100, 101, 102, 103, 9, 104, 105, 106, 110, 111, 112}) == 7,
          "no rename learned past end of prompt");
  }

  // 9. Overlapping prefixes: longest old name wins.
  {
    LookupIndex alike(3, 4096, LookupIndex::Mode::PrimaryOnly);
    const std::vector<int> names{11, 12, 13, 5, 14, 15, 16, 7, 8, 17, 18, 19, 5, 20, 21,
                                 22, 7,  23, 24, 25, 7, 8, 26, 27, 28, 7, 29, 30, 31};
    alike.MarkAndAppendPrompt(names);
    for (const int t : {11, 12, 13, 6, 14, 15, 16, 10, 17, 18, 19, 5, 20, 21, 22, 9, 23, 24, 25}) alike.Append({&t, 1});
    Check(proposes(alike, {10, 26, 27, 28, 9, 29}), "longest overlapping old name wins");
  }

  // 10. 8-token rename accepted, 9-token rejected.
  {
    std::vector<int> p8{300, 301, 302}, p9{300, 301, 302};
    for (int i = 0; i < 8; ++i) p8.push_back(400 + i);
    p8.insert(p8.end(), {303, 304, 305});
    for (int i = 0; i < 8; ++i) p8.push_back(400 + i);
    p8.push_back(306);
    LookupIndex len8(3, 4096, LookupIndex::Mode::PrimaryOnly);
    len8.MarkAndAppendPrompt(p8);
    const std::vector<int> r8{300, 301, 302, 500, 501, 502, 503, 504, 505, 506, 507, 303, 304, 305};
    len8.Append(r8);
    Check(proposes(len8, {500, 501, 502, 503, 504, 505, 506, 507, 306}), "8-token rename accepted");

    for (int i = 0; i < 9; ++i) p9.push_back(400 + i);
    p9.insert(p9.end(), {303, 304, 305});
    for (int i = 0; i < 9; ++i) p9.push_back(400 + i);
    p9.push_back(306);
    LookupIndex len9(3, 4096, LookupIndex::Mode::PrimaryOnly);
    len9.MarkAndAppendPrompt(p9);
    const std::vector<int> r9{300, 301, 302, 500, 303, 304, 305};
    len9.Append(r9);
    Check(proposes(len9, {400, 401, 402}), "9-token rename rejected");
  }

  // 11. Round-robin eviction past kRenames (8 slots).
  {
    std::vector<int> pr;
    for (int i = 0; i < 9; ++i) {
      const int base = 1000 + i * 20;
      pr.insert(pr.end(), {base, base + 1, base + 2, 2000 + i, base + 3, base + 4, base + 5});
    }
    pr.insert(pr.end(), {3000, 3001, 3002, 2000, 3003, 3004, 3005, 2008, 3006});
    LookupIndex ev(3, 4096, LookupIndex::Mode::PrimaryOnly);
    ev.MarkAndAppendPrompt(pr);
    for (int i = 0; i < 9; ++i) {
      const int base = 1000 + i * 20;
      const std::array<int, 7> step{base, base + 1, base + 2, 4000 + i, base + 3, base + 4, base + 5};
      ev.Append(step);
    }
    const std::array<int, 3> check{3000, 3001, 3002};
    ev.Append(check);
    Check(proposes(ev, {2000, 3003, 3004, 3005, 4008, 3006}), "9th rename evicts slot 0 round-robin");
  }

  // 12. Resume replay with immutable prompt boundary + ordinary prose control.
  {
    LookupIndex resumed(3, 4096, LookupIndex::Mode::PrimaryOnly);
    resumed.MarkPrompt(src.size());
    std::vector<int> full = src;
    full.insert(full.end(), {1, 100, 101, 102, 103, 9, 104, 105, 106});
    resumed.Append(full);
    Check(proposes(resumed, {107, 9, 108, 109, 110, 111, 112, 9, 113}), "resume replay restores renames");

    std::vector<int> prose;
    for (int i = 0; i < 200; ++i) prose.push_back(10 + i);
    LookupIndex marked(4, 4096, LookupIndex::Mode::PrimaryOnly), raw(4, 4096, LookupIndex::Mode::PrimaryOnly);
    marked.MarkAndAppendPrompt(prose);
    raw.Append(prose);
    const std::array<int, 5> rep{999, 50, 51, 52, 53};
    marked.Append(rep);
    raw.Append(rep);
    Check(marked.CopySuffixDraftWithMatch(7, 4).tokens == raw.CopySuffixDraftWithMatch(7, 4).tokens,
          "ordinary prose with prompt mark matches raw CopySuffix");
  }

  // 13. Crucible ring-wrap eviction safety + Truncate() exact rollback + zero-alloc hot path + adversarial fixtures.
  {
    LookupIndex ring_small(3, 64, LookupIndex::Mode::PrimaryOnly);
    ring_small.MarkAndAppendPrompt(src);
    std::vector<int> filler(120, 7777);
    ring_small.Append(filler);  // Evicts entire prompt past window_start_!
    Check(ring_small.LiveSize() == ring_small.WindowCapacity(), "ring wrapped cleanly");
    const std::array<int, 4> probe{100, 101, 102, 103};
    ring_small.Append(probe);
    Check(ring_small.CopySuffixPropose(7, 3).tokens.empty(), "evicted prompt tokens must not match after wraparound");

    auto tr = after({100, 101, 102, 103, 9, 104, 105, 106});
    const size_t before_trunc = tr.Size();
    const std::array<int, 6> wrong{107, 7, 8, 108, 109, 110};  // forgets rename 7,8->9!
    tr.Append(wrong);
    Check(proposes(tr, {111, 112, 7, 8, 113}), "rename forgotten before truncate");
    tr.Truncate(before_trunc);  // Rewind before wrong branch -> rename 7,8->9 restored!
    Check(proposes(tr, {107, 9, 108, 109, 110, 111, 112, 9, 113}), "Truncate restores exact rename state");
    Check(tr.MemoryBytes() == LookupIndex::ExpectedMemoryBytes(3, tr.WindowCapacity(), LookupIndex::Mode::PrimaryOnly),
          "inline rename tracker adds zero heap overhead");

    // P1-10: Cyclic CopySuffix continuation preserved with MarkPrompt active.
    LookupIndex cyc_marked(3, 4096, LookupIndex::Mode::PrimaryOnly), cyc_plain(3, 4096, LookupIndex::Mode::PrimaryOnly);
    const std::array<int, 3> ones{1, 1, 1};
    const int one = 1;
    cyc_marked.MarkAndAppendPrompt(ones);
    cyc_marked.Append({&one, 1});
    cyc_plain.Append(ones);
    cyc_plain.Append({&one, 1});
    const auto cm = cyc_marked.CopySuffixPropose(7, 3).tokens;
    const auto cp = cyc_plain.CopySuffixPropose(7, 3).tokens;
    Check(cm.size() == 7 && cm == cp, "P1-10 cyclic CopySuffix must propose all 7 tokens with MarkPrompt");

    // P1-11: Truncate replay excludes future entries from historical hop budget.
    LookupIndex hist(1, 1024, LookupIndex::Mode::PrimaryOnly);
    const std::array<int, 7> hp{1, 7, 2, 3, 4, 5, 7};
    hist.MarkAndAppendPrompt(hp);
    const std::array<int, 5> hr1{1, 9, 2, 3, 4};
    hist.Append(hr1);
    std::vector<int> many_ones(513, 1);
    hist.Append(many_ones);
    const std::array<int, 2> hr2{99, 5};
    hist.Append(hr2);
    const size_t saved = hist.Size();
    const auto before_hop = hist.CopySuffixPropose(1, 1).tokens;
    const int extra42 = 42;
    hist.Append({&extra42, 1});
    hist.Truncate(saved);
    const auto after_hop = hist.CopySuffixPropose(1, 1).tokens;
    Check(!before_hop.empty() && before_hop[0] == 9 && after_hop == before_hop,
          "P1-11 Truncate replay must preserve rename across dense future bucket entries");

    // P1-12 + P0-03: Lookahead agrees with Append+Find even under 4097-token extra & INT_MAX probes.
    LookupIndex la(3, 8192, LookupIndex::Mode::PrimaryOnly);
    const std::array<int, 7> base_seq{4, 5, 6, 7, 1, 2, 3};
    la.Append(base_seq);
    std::vector<int> big_extra(4097, 9);
    big_extra.insert(big_extra.end(), {1, 2, 3});
    const auto la_pred = la.CopySuffixProposeAfter(big_extra, 1, 3);
    const auto la_maxp = la.CopySuffixProposeAfter(big_extra, 1, 3, std::numeric_limits<int>::max());
    la.Append(big_extra);
    const auto la_real = la.CopySuffixPropose(1, 3);
    Check(!la_real.tokens.empty() && la_pred.tokens == la_real.tokens && la_maxp.tokens == la_real.tokens,
          "P1-12/P0-03 CopySuffixProposeAfter must match Append+Find and handle INT_MAX probes");

    // P1-12 reduced-probe cursor seeding parity: hypothetical cursor uses Append's internal limits.
    LookupIndex rp(3, 1024, LookupIndex::Mode::PrimaryOnly);
    const std::array<int, 12> rp_prompt{1, 2, 3, 4, 9, 2, 3, 4, 8, 1, 2, 3};
    rp.MarkAndAppendPrompt(rp_prompt);
    const std::array<int, 1> rp_extra{4};
    const auto rp_look = rp.CopySuffixProposeAfter(rp_extra, 1, 3, 1);
    rp.Append(rp_extra);
    const auto rp_real = rp.CopySuffixPropose(1, 3, 1);
    Check(rp_look.tokens == rp_real.tokens && rp_look.match_len == rp_real.match_len &&
              rp_look.tokens == (std::vector<int>{9}) && rp_look.match_len == 4,
          "P1-12 CopySuffixProposeAfter must match Append+Propose under reduced probe limit");

    // P1-13: Zero-reallocation buffer reuse on CopySuffixDraftInto & CopySuffixProposeInto.
    std::vector<int> reused;
    reused.reserve(LookupIndex::kCopySuffixMaxDraft);
    const int* const buf_ptr = reused.data();
    const size_t buf_cap = reused.capacity();
    for (int iter = 0; iter < 16; ++iter) {
      const int mlen = tr.CopySuffixDraftInto(reused, 7, 3);
      Check(mlen >= 3 && reused.size() == 7 && reused.data() == buf_ptr && reused.capacity() == buf_cap,
            "P1-13 CopySuffixDraftInto must never reallocate pre-reserved buffer");
    }
    std::array<int, 7> stack_buf{};
    int stack_len = 0;
    Check(tr.CopySuffixProposeInto(stack_buf, stack_len, 3) >= 3 && stack_len == 7 && stack_buf[0] == 107 &&
              stack_buf[1] == 9,
          "P1-13 CopySuffixProposeInto must populate stack span directly");
  }

  // 14. Real Tekken v15 by_content -> seen prompt: Rename-Aware CopySuffix beats raw CopySuffix!
  {
    std::vector<int> pr(std::begin(prompt), std::end(prompt));
    LookupIndex aware(4, 4096, LookupIndex::Mode::PrimaryOnly), plain(4, 4096, LookupIndex::Mode::PrimaryOnly);
    aware.MarkAndAppendPrompt(pr);
    plain.Append(pr);
    int aware_hits = 0, plain_hits = 0;
    std::vector<int> reply;
    for (int t : pr) reply.push_back(t == 1834 ? 42 : t);  // Rename 1834 -> 42 across all occurrences!
    for (size_t i = 0; i + 1 < reply.size(); ++i) {
      aware.Append({&reply[i], 1});
      plain.Append({&reply[i], 1});
      const auto a = aware.CopySuffixDraftWithMatch(7, 4).tokens;
      const auto p = plain.CopySuffixDraftWithMatch(7, 4).tokens;
      if (!a.empty() && a[0] == reply[i + 1]) ++aware_hits;
      if (!p.empty() && p[0] == reply[i + 1]) ++plain_hits;
    }
    Check(aware_hits > plain_hits, "rename-aware CopySuffix must beat raw CopySuffix on Tekken v15 rename");
    std::printf("PASS: Rename-Aware CopySuffix (14 suites + Tekken v15 %d vs %d hits)\n", aware_hits, plain_hits);
  }
}
}  // namespace

int main() {
  CheckHostLookup();
  CheckRenameAwareCopySuffix();
  std::puts("PASS: Nano host lookup edit replay");
}
#else
struct Transcript {
  std::vector<int> ids;
  std::vector<std::array<uint8_t,32>> hashes;
  int proposed=0,accepted=0,peak=0;
  bool done=false;
};

void Record(EngineBackend& engine,const Events& events,std::vector<Transcript>& runs) {
  int row=0;
  std::vector<float> logits(engine.Info().vocab);
  for (const auto& event:events) {
    auto& run=runs.at(event.request_id-1);
    Check(!run.done,"event after completion");
    if (event.kind==CRUCIBLE_EVENT_DONE) {
      run.done=true;
      run.accepted=int(event.draft_accepted);
      continue;
    }
    Check(event.kind==CRUCIBLE_EVENT_TOKEN,"unexpected event");
    run.peak=std::max(run.peak,int(event.draft_proposed)-run.proposed);
    run.proposed=int(event.draft_proposed);
    run.ids.push_back(event.token);
    engine.CopyLogits(row++,1,logits.data());
    Check(std::all_of(logits.begin(),logits.end(),[](float x){return std::isfinite(x);}),"invalid target logits");
    crucible::Sha256 hash;
    hash.Update(reinterpret_cast<const uint8_t*>(logits.data()),logits.size()*sizeof(float));
    run.hashes.push_back(hash.Digest());
  }
  Check(row>0 && row==engine.LogitRows(),"uncommitted or missing logits");
}

constexpr double temperatures[]={0,0.7,1};
// Align all four widest streams so one pass fills all 32 physical rows.
enum class Routing { Native, Mixed, Widest };
std::vector<Transcript> Generate(EngineBackend& engine,SessionBackend& session,int width,int start,int spec,int lookup,
                                 Routing routing=Routing::Native) {
  OpenRequest r;
  r.ids.assign(std::begin(prompt),std::end(prompt));
  r.default_stop=false;
  r.cache_control="bypass";
  r.max_tokens=kLength;
  r.seed=42;
  r.spec=spec;
  r.lookup=lookup;
  std::vector<Transcript> runs(width);
  std::vector<uint64_t> active(width);
  std::iota(active.begin(),active.end(),1);
  for (auto id:active) {
    // Different draws expose a swapped row map even for identical prompts.
    const int policy=routing==Routing::Widest ? 0 : (start+id-1)%3;
    r.temperature=temperatures[policy];
    if (routing!=Routing::Native) {
      constexpr int widths[]={32,10,12};
      r.phases.in_thinking=true;
      r.phases.think_end_id=35;
      r.phases.think_moe_top_k=widths[policy];
      r.phases.think_moe_alpha_norm=policy==2;
    }
    r.min_p=r.temperature ? 0.005 : 0;
    session.Open(id,r);
    Record(engine,session.Prefill(id,{},0,{}),runs);
  }
  for (int i=1;!active.empty() && i<kLength;++i) {
    auto events=spec || lookup ? session.VerifyStep(active) : session.Step(active);
    Record(engine,events,runs);
    std::erase_if(active,[&](uint64_t id){return runs[id-1].done;});
    std::reverse(active.begin(),active.end());
  }
  for (const auto& run:runs) Check(run.done && run.ids.size()==kLength,"incomplete copy");
  return runs;
}
}  // namespace

int main(int argc,char** argv) {
  if (argc!=2) return 2;
  try {
    std::array<Transcript,3> serial,routed;
    for (int width:{1,4,8}) {
      auto engine=LoadEngineBackend({argv[1],1048576/width,16,-1});
      SessionConfig config;
      config.slots=width;
      config.slot_resume=false;
      auto session=engine->CreateSession(config);
      if (width==1) {
        for (int t=0;t<3;++t) routed[t]=Generate(*engine,*session,1,t,0,0,Routing::Mixed).front();
      } else {
        for (auto mode:{Routing::Widest,Routing::Mixed}) {
          if (width>4 && mode==Routing::Widest) continue;  // Four eight-row windows fill the batch.
          const auto runs=Generate(*engine,*session,width,0,mode==Routing::Mixed ? 3 : 0,7,mode);
          for (int i=0;i<width;++i) {
            const auto& run=runs[i];
            const auto& reference=routed[mode==Routing::Widest ? 0 : i%3];
            Check(run.ids==reference.ids && run.hashes==reference.hashes,"routed lookup differs from serial AR");
            if (mode==Routing::Widest) Check(run.peak==7 && run.accepted>0,"missing full-width routed lookup");
          }
          std::printf("PASS slots=%d routed=%s lookup=7 full_rows=%d\n",width,
                      mode==Routing::Widest ? "k32" : "mixed",width*kLength);
        }
      }
      for (int t=0;t<3;++t) {
        const double temp=temperatures[t];
        if (width==1) serial[t]=Generate(*engine,*session,1,t,0,0).front();
        for (int depth:{0,3}) {
          const auto runs=Generate(*engine,*session,width,t,depth,7);
          for (int i=0;i<width;++i) {
            const auto& run=runs[i];
            const auto& reference=serial[(t+i)%3];
            Check(run.ids==reference.ids && run.hashes==reference.hashes,"lookup differs from serial AR");
            if (!depth) Check(run.peak>=(width==8 ? 3 : 7) && run.accepted>0 && run.accepted<run.proposed,
                              "missing full match or lookup rejection");
          }
          const auto& r=runs.front();
          std::printf("PASS slots=%d T=%g spec=%d lookup=7 accepted=%d/%d full_rows=%d\n",
                      width,temp,depth,r.accepted,r.proposed,width*kLength);
          std::fflush(stdout);
        }
      }
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr,"lookup: %s\n",error.what());
    return 1;
  }
}
#endif
