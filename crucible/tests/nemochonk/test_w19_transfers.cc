// SPDX-License-Identifier: Apache-2.0
// Offline host unit tests for Wave 19 transfers and upstream #724 runtime contracts:
//   1. Bounded-probe (< 20 us on 100K adversarial prompts) CPU CopySuffix (K <= 7),
//      per-request isolation, and 0-sync stale/miss guard.
//   2. LookupIndex::OutputTail + live PromptViews activation without pause_at.
//   3. Spare-row 2nd-choice DFlash-2 bucket packing, reach filtering, cap_ bounds,
//      TreeFork/NarrowDFlashFork parity, and best-first tree bucket extension.
//   4. ServeConstraintFactory single-pass CompileAndOpen (#724) and TryReloadGdpCheckpoint (#724).
#include "../../engine/ffi/nemochonk_sampling.h"
#include "../../engine/model/nemochonk/c4.h"
#include "../../engine/model/nemochonk/dflash2_spare_row.h"
#include "../../engine/model/nemochonk/model.h"
#include "../../engine/model/nemochonk/tree.h"
#include "../../engine/model/nemochonk/verify_plan.h"
#include "../../engine/runtime/constraint_vocab.h"
#include "../../engine/runtime/draft_policy.h"
#include "../../engine/runtime/kv_spill_io.h"
#include "../../engine/runtime/prompt_views.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void Check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

// 1. CopySuffix: < 20 us latency on a 100K adversarial repetitive prompt, K <= 7 cap,
//    per-request isolation, and 0-sync stale/miss guard.
void TestCopySuffixLatencyAndGuard() {
  using crucible::CopySuffixGuard;
  using crucible::LookupIndex;

  // Adversarial 100K prompt where the same 4-gram repeats thousands of times,
  // followed by a fresh code suffix near the end.
  constexpr size_t kPromptLen = 100000;
  std::vector<int> prompt(kPromptLen);
  for (size_t i = 0; i < kPromptLen; ++i) {
    prompt[i] = 100 + int(i % 5);  // collides heavily in the 5-gram bucket
  }
  // Insert a distinctive 16-token refactoring block near the tail.
  const std::array<int, 16> block{501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515, 516};
  std::copy(block.begin(), block.end(), prompt.begin() + 99500);

  LookupIndex req_a(5, kPromptLen + 256, LookupIndex::Mode::PrimaryOnly);
  req_a.Append(prompt);

  // Measure median probe latency over 512 calls on the worst-case colliding 5-gram.
  std::vector<double> us;
  us.reserve(512);
  for (int iter = 0; iter < 512; ++iter) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto prop = req_a.CopySuffixDraft(15, 5);
    const auto t1 = std::chrono::steady_clock::now();
    Check(prop.size() <= size_t(LookupIndex::kCopySuffixMaxDraft), "CopySuffix exceeded K <= 7 cap");
    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(us.begin(), us.end());
  const double median_us = us[us.size() / 2];
  Check(median_us < 20.0, "CopySuffix median probe exceeded 20 us budget on 100K adversarial prompt");

  // Verify exact continuation copy capped at K <= 7 on the refactoring block.
  req_a.Append(std::span<const int>(block.data(), 6));
  const auto hit = req_a.CopySuffixDraft(12, 5);
  Check(hit.size() == 7, "CopySuffix should cap verbatim copy at K=7");
  for (size_t i = 0; i < hit.size(); ++i) Check(hit[i] == block[6 + i], "CopySuffix token mismatch");

  // Per-request isolation: a second request with a disjoint prompt never sees req_a's tokens.
  LookupIndex req_b(5, 1024, LookupIndex::Mode::PrimaryOnly);
  std::vector<int> prompt_b(64);
  std::iota(prompt_b.begin(), prompt_b.end(), 9000);
  req_b.Append(prompt_b);
  req_b.Append(std::span<const int>(block.data(), 6));
  Check(req_b.CopySuffixDraft(7, 5).empty(), "Cross-request CopySuffix leak detected");

  // 0-sync stale/miss guard: backs off when neural drafter is active, resets on hit,
  // and stays transparent in lookup-only mode (has_neural == false).
  CopySuffixGuard guard;
  Check(guard.ShouldProbe(true) && guard.EffectiveMinMatch(5, true) == 5, "initial guard state");
  guard.Observe(/*proposed=*/5, /*accepted=*/0, /*has_neural=*/true);
  Check(guard.EffectiveMinMatch(5, true) == 8, "first miss raises min_match to 8");
  Check(!guard.ShouldProbe(true), "first miss triggers 1-step cooldown");
  Check(guard.ShouldProbe(true), "cooldown expires cleanly");
  guard.Observe(/*proposed=*/5, /*accepted=*/0, /*has_neural=*/true);
  Check(guard.EffectiveMinMatch(5, true) == 12, "second miss raises min_match to 12");
  Check(!guard.ShouldProbe(true) && !guard.ShouldProbe(true) && guard.ShouldProbe(true),
        "second miss triggers 2-step cooldown");
  // Verified hit resets guard immediately.
  guard.Observe(/*proposed=*/5, /*accepted=*/4, /*has_neural=*/true);
  Check(guard.consecutive_misses == 0 && guard.cooldown == 0 && guard.EffectiveMinMatch(5, true) == 5,
        "verified hit must reset guard");
  // Lookup-only mode never suppresses probes or raises min_match.
  guard.Observe(/*proposed=*/5, /*accepted=*/0, /*has_neural=*/false);
  Check(guard.ShouldProbe(false) && guard.EffectiveMinMatch(5, false) == 5,
        "lookup-only mode must remain unaffected by neural backoff");
  guard.Reset();
  Check(guard.consecutive_misses == 0 && guard.cooldown == 0, "guard reset");

  std::printf("PASS: CopySuffix 100K adversarial median=%.2f us (< 20 us), K<=7, isolated, 0-sync guard\n", median_us);
}

// 2. OutputTail + live PromptViews activation without pause_at.
void TestOutputTailAndLivePromptViews() {
  using crucible::LookupIndex;
  using crucible::prompt_views::NemoSlotViews;
  using crucible::prompt_views::TekkenViewVocab;

  // Build a minimal byte-level TekkenViewVocab (specials = 1000, byte b -> token 1000 + b).
  auto vocab = std::make_shared<TekkenViewVocab>();
  vocab->pieces.resize(TekkenViewVocab::kSpecials);
  for (int b = 0; b < 256; ++b) {
    std::string s(1, char(b));
    vocab->pieces.push_back(s);
    vocab->rank_by_bytes.emplace(s, uint32_t(TekkenViewVocab::kSpecials + b));
  }
  auto encode = [&](std::string_view text) {
    std::vector<uint32_t> u;
    vocab->EncodeText(text, u);
    std::vector<int> out(u.size());
    for (size_t i = 0; i < u.size(); ++i) out[i] = int(u[i]);
    return out;
  };

  // Prompt contains a line-numbered code block; generated output writes bare unnumbered code.
  const auto prompt = encode(
      "File:\n"
      "10| int add(int a, int b) {\n"
      "11|   return a + b;\n"
      "12| }\n"
      "13| int sub(int a, int b) {\n"
      "14|   return a - b;\n"
      "15| }\n");
  const auto gen_prefix = encode("int add(int a, int b) {\n  return");
  const auto expected_rest = encode(" a + b;");

  LookupIndex idx(5, 1024, LookupIndex::Mode::PrimaryOnly);
  idx.Append(prompt);

  // Before any generated token is committed, OutputTail(0) MUST return 0 (never self-match prompt!).
  std::array<int, 64> tail{};
  Check(idx.OutputTail(0, tail) == 0, "OutputTail(0) must be empty");

  NemoSlotViews views;
  views.Start(prompt, vocab);
  views.lookup.WaitForTest();

  // Commit generated tokens into LookupIndex (simulating Emit() with pause_at == 0, so s.output stays empty).
  idx.Append(gen_prefix);
  const size_t n = idx.OutputTail(gen_prefix.size(), tail);
  Check(n == gen_prefix.size(), "OutputTail length mismatch");
  Check(std::equal(gen_prefix.begin(), gen_prefix.end(), tail.begin()), "OutputTail content mismatch");

  std::vector<int> proposal;
  views.DraftInto(proposal, std::span<const int>(tail.data(), n), /*min_match=*/5, /*depth=*/7, /*json_hint=*/false);
  Check(proposal.size() == expected_rest.size() &&
            std::equal(expected_rest.begin(), expected_rest.end(), proposal.begin()),
        "Live PromptViews failed to fire from OutputTail without pause_at");

  std::puts("PASS: LookupIndex::OutputTail + live PromptViews activation (pause_at=0)");
}

// 3. Spare-row 2nd-choice DFlash-2 bucket packing & tree-fork exactness.
void TestSpareRowDFlash2() {
  using namespace crucible::nemochonk;
  using namespace crucible::nemochonk::dflash2_gpu;

  // Verify bucket map matches DecodeWidth<R> instantiations {1,2,3,4,5,6,8,10,12,16}.
  constexpr int kExpectedBuckets[17] = {0, 1, 2, 3, 4, 5, 6, 8, 8, 10, 10, 12, 12, 16, 16, 16, 16};
  for (int m = 1; m <= 16; ++m) {
    Check(DFlashSpareRowBucket(m) == kExpectedBuckets[m], "DFlashSpareRowBucket mismatch");
  }

  // M=1..6 have zero spare rows; M=8 NEVER crosses M=8->9 cliff; M=7 has 1 spare row when max_total >= 8.
  for (int m = 1; m <= 6; ++m) Check(DFlashSpareRowRoom(m, 16) == 0, "M<=6 must add 0 spare rows");
  Check(DFlashSpareRowRoom(7, 8) == 1, "M=7 in narrow bucket should have 1 spare row");
  Check(DFlashSpareRowRoom(7, 7) == 0, "M=7 at cap_ limit must add 0 rows");
  Check(DFlashSpareRowRoom(8, 16) == 0, "M=8 must never cross into wide verify");
  Check(DFlashSpareRowRoom(9, 16) == 1, "M=9->10 should have 1 spare row");
  Check(DFlashSpareRowRoom(11, 16) == 1, "M=11->12 should have 1 spare row");
  Check(DFlashSpareRowRoom(13, 16) == 3, "M=13->16 should have 3 spare rows");
  Check(DFlashSpareRowRoom(14, 16) == 2, "M=14->16 should have 2 spare rows");
  Check(DFlashSpareRowRoom(15, 16) == 1, "M=15->16 should have 1 spare row");
  Check(DFlashSpareRowRoom(16, 16) == 0, "M=16 is full");

  // Case A: Narrow bucket M=7 (count=6, max_d=7 -> max_total=8) picks the highest-reach distinct 2nd choice.
  DraftLinearOut lin{};
  lin.count = 6;
  int second_tok[15]{};
  float second_reach[15]{};
  for (int e = 0; e < 6; ++e) {
    lin.tokens[e] = 100 + e;
    second_tok[e] = 200 + e;
    second_reach[e] = 0.05f;
  }
  second_reach[2] = 0.28f;  // highest reach at step 2 -> parent row 2 (sibling of row 3)
  second_reach[4] = 0.19f;
  SelectSpareRowAlternates(lin.count, /*max_total_rows=*/8, lin.tokens, second_tok, second_reach, lin.alt_tokens,
                           lin.alt_parents, &lin.alt_count);
  Check(lin.alt_count == 1 && lin.alt_tokens[0] == 202 && lin.alt_parents[0] == 2,
        "Narrow M=7->8 spare-row selection mismatch");

  std::vector<int> input;
  DFlashTreeFork fork{};
  ApplyLinearWithSpareAlts(/*anchor=*/99, /*max_d=*/7, lin, /*allow_alts=*/true, input, fork);
  Check(input.size() == 8 && fork.Branched(), "Expected 8-row branched narrow window");
  Check(input[7] == 202 && fork.parent[7] == 2, "Row 7 must carry 2nd-choice alt under parent 2");
  // Primary acceptance parity: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6.
  Check(fork.Child(input, 2, 102) == 3, "Primary child at row 2 must resolve to row 3");
  // 2nd-choice acceptance parity: 0 -> 1 -> 2 -> 7!
  Check(fork.Child(input, 2, 202) == 7, "2nd-choice child at row 2 must resolve to row 7");
  int8_t path[16]{};
  const int depth = fork.Path(7, path);
  Check(depth == 3 && path[0] == 0 && path[1] == 1 && path[2] == 2 && path[3] == 7,
        "Lateral 2nd-choice path must be [0, 1, 2, 7]");
  // NarrowDFlashFork conversion preserves exact topology for M <= 8 mapped GDP path.
  const TreeFork narrow = NarrowDFlashFork(fork);
  Check(narrow.Branched() && narrow.parent[7] == 2 && narrow.Child(input, 2, 202) == 7,
        "NarrowDFlashFork parity mismatch");

  // Exact mode / allow_alts=false strips alternates cleanly.
  std::vector<int> exact_in;
  DFlashTreeFork exact_fork{};
  ApplyLinearWithSpareAlts(/*anchor=*/99, /*max_d=*/7, lin, /*allow_alts=*/false, exact_in, exact_fork);
  Check(exact_in.size() == 7 && !exact_fork.Branched(), "allow_alts=false must keep strict linear chain");

  // Case B: Wide bucket M=13->16 (count=12, max_d=15) picks top 3 alternates above 0.10 threshold,
  // skipping duplicates equal to primary token and below-threshold candidates.
  DraftLinearOut wide{};
  wide.count = 12;
  for (int e = 0; e < 12; ++e) {
    wide.tokens[e] = 300 + e;
    second_tok[e] = 400 + e;
    second_reach[e] = 0.04f;
  }
  second_tok[0] = wide.tokens[0];  // duplicate of primary -> must skip!
  second_reach[0] = 0.90f;
  second_reach[1] = 0.35f;
  second_reach[5] = 0.22f;
  second_reach[9] = 0.15f;
  second_reach[11] = 0.12f;
  SelectSpareRowAlternates(wide.count, /*max_total_rows=*/16, wide.tokens, second_tok, second_reach, wide.alt_tokens,
                           wide.alt_parents, &wide.alt_count);
  Check(wide.alt_count == 3, "M=13->16 should pack 3 spare alternates");
  Check(wide.alt_parents[0] == 1 && wide.alt_tokens[0] == 401, "alt 0 mismatch");
  Check(wide.alt_parents[1] == 5 && wide.alt_tokens[1] == 405, "alt 1 mismatch");
  Check(wide.alt_parents[2] == 9 && wide.alt_tokens[2] == 409, "alt 2 mismatch");

  // Case C: ExtendTreeToSpareBucket extends M=7->8 only when marginal reach >= 0.10.
  float prefix_e[17]{};
  prefix_e[7] = 3.50f;
  prefix_e[8] = 3.64f;  // marginal 0.14 >= 0.10 -> extend to 8!
  Check(ExtendTreeToSpareBucket(7, 10, prefix_e) == 8, "Should extend M=7->8 on 0.14 marginal reach");
  prefix_e[8] = 3.55f;  // marginal 0.05 < 0.10 -> keep 7!
  Check(ExtendTreeToSpareBucket(7, 10, prefix_e) == 7, "Should not extend on low marginal reach");
  prefix_e[13] = 5.00f;
  prefix_e[14] = 5.20f;
  prefix_e[15] = 5.35f;
  prefix_e[16] = 5.38f;  // stops at 15
  Check(ExtendTreeToSpareBucket(13, 16, prefix_e) == 15, "Wide tree extension should stop before low-reach node");

  std::puts("PASS: Spare-row 2nd-choice DFlash-2 (buckets, reach filter, narrow/wide TreeFork parity)");
}

// 4. Upstream #724 runtime contracts: ConstraintVocab + KvPageSpillStore::TryReloadGdpCheckpoint
//    zero-fill-free roundtrip and untouched-caller-buffer on corruption.
void TestUpstream724RuntimeContracts() {
  using crucible::PageKey;
  using crucible::SpillTicket;
  using namespace crucible::nemochonk;
  // 4a. ConstraintVocab pin + single-pass ServeConstraintFactory wiring check.
  std::vector<std::string> pieces;
  for (int i = 0; i < 128; ++i) pieces.emplace_back(1, char(i));
  auto vocab = crucible::MakeConstraintVocab(pieces, 0);
  Check(vocab != nullptr && crucible::ConstraintVocabRows(*vocab) == 128, "MakeConstraintVocab failed");
  Check(!crucible::ConstraintLibraryVersion().empty(), "ConstraintLibraryVersion empty");

  // 4b. TryReloadGdpCheckpoint roundtrip + corrupted-file leaves caller buffer untouched.
  const char* tmp_env = std::getenv("TMPDIR");
  const std::filesystem::path base =
      tmp_env && *tmp_env ? std::filesystem::path(tmp_env) : std::filesystem::path("/private/tmp");
  const std::filesystem::path dir = base / ("crucible_w19_spill_" + std::to_string(uintptr_t(&pieces)));
  std::filesystem::remove_all(dir);
  {
    SpillStoreConfig cfg;
    cfg.state_dir = dir.string();
    cfg.page_payload_bytes = 64 * 1024;
    cfg.max_disk_bytes = 16 * 1024 * 1024;
    cfg.runtime_identity = KvPageSpillStore::ComputeRuntimeIdentity("w19-test-id");
    KvPageSpillStore store(cfg);
    Check(store.Enabled(), "KvPageSpillStore failed to initialize");

    std::vector<uint8_t> payload(8192);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = uint8_t((i * 131 + 17) & 0xFFu);
    PageKey key{};
    for (size_t i = 0; i < key.prefix_block_hash.size(); ++i) key.prefix_block_hash[i] = uint8_t(i + 1);
    store.EnqueueGdpSpill(key, payload, SpillTicket{});
    store.Flush();
    Check(store.HasGdpCheckpoint(key), "HasGdpCheckpoint false after Flush");

    std::vector<uint8_t> loaded;
    Check(store.TryReloadGdpCheckpoint(key, loaded, payload.size()), "TryReloadGdpCheckpoint failed");
    Check(loaded == payload, "TryReloadGdpCheckpoint payload mismatch");

    // Corrupt 1 byte on disk and verify caller's existing buffer stays untouched on failure.
    std::filesystem::path ckpt_file;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
      if (entry.is_regular_file() && entry.path().extension() == ".gdp") {
        ckpt_file = entry.path();
        break;
      }
    }
    Check(!ckpt_file.empty(), "failed to locate .gdp checkpoint file");
    {
      std::fstream f(ckpt_file, std::ios::in | std::ios::out | std::ios::binary);
      Check(f.good(), "failed to open checkpoint file for corruption check");
      f.seekp(-1, std::ios::end);
      char cbyte = 0;
      f.read(&cbyte, 1);
      f.seekp(-1, std::ios::end);
      cbyte ^= 0x55;
      f.write(&cbyte, 1);
    }
    std::vector<uint8_t> sentinel{1, 2, 3, 4};
    Check(!store.TryReloadGdpCheckpoint(key, sentinel, payload.size()), "corrupted checkpoint must be rejected");
    Check(sentinel == (std::vector<uint8_t>{1, 2, 3, 4}), "failed reload must leave caller buffer untouched");
  }
  std::filesystem::remove_all(dir);

  std::puts("PASS: #724 ConstraintVocab + TryReloadGdpCheckpoint contracts");
}

// 5. Long-range CopySuffix probe window (kCopySuffixProbeLimit=128 + kCopySuffixMaxComparisons=4096)
//    and true match_len arbitration with PromptViews (including resume bypass during raw cooldown).
void TestCopySuffixLongRangeAndViewsArbitration() {
  using crucible::CopySuffixGuard;
  using crucible::LookupIndex;
  using namespace crucible::prompt_views;

  // Build a 100K prompt where a common 5-gram anchor repeats 80 times after an early 20-token
  // needle block: probe limit 32 missed it, probe limit 128 finds it within < 20 us!
  constexpr size_t kPromptLen = 100000;
  std::vector<int> prompt(kPromptLen);
  for (size_t i = 0; i < kPromptLen; ++i) prompt[i] = 2000 + int(i % 997);
  const std::array<int, 5> anchor{301, 302, 303, 304, 305};
  // Early long-range target block at offset 500: 12 unique prefix tokens + 5-token anchor + 7 continuation tokens.
  for (int k = 0; k < 12; ++k) prompt[500 + size_t(k)] = 700 + k;
  std::copy(anchor.begin(), anchor.end(), prompt.begin() + 512);
  for (int k = 0; k < 7; ++k) prompt[517 + size_t(k)] = 800 + k;
  // Insert 80 later colliding occurrences of the exact same 5-token anchor with distinct prefixes.
  for (int c = 0; c < 80; ++c) {
    const size_t pos = 5000 + size_t(c) * 1100;
    prompt[pos - 1] = 4000 + c;
    std::copy(anchor.begin(), anchor.end(), prompt.begin() + ptrdiff_t(pos));
    prompt[pos + 5] = 5000 + c;
  }

  LookupIndex idx(5, kPromptLen + 256, LookupIndex::Mode::PrimaryOnly);
  idx.Append(prompt);
  std::vector<int> query;
  for (int k = 0; k < 12; ++k) query.push_back(700 + k);
  query.insert(query.end(), anchor.begin(), anchor.end());
  idx.Append(query);

  // Old 32-probe cap stops at the later 5-token collisions; new 128-probe cap finds the full 17-token block!
  const auto narrow = idx.CopySuffixDraftWithMatch(7, 5, 32);
  Check(narrow.match_len == 5, "32-probe window should only see short recent collision");
  const auto wide = idx.CopySuffixDraftWithMatch(7, 5);
  Check(wide.match_len == 17 && wide.tokens.size() == 7, "128-probe window must find 17-token early needle");
  for (int k = 0; k < 7; ++k) Check(wide.tokens[size_t(k)] == 800 + k, "wide probe continuation mismatch");

  // Latency proof on the 80-collision 100K prompt (< 20 us median).
  std::vector<double> us;
  us.reserve(512);
  for (int iter = 0; iter < 512; ++iter) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto res = idx.CopySuffixDraftWithMatch(7, 5);
    const auto t1 = std::chrono::steady_clock::now();
    Check(res.match_len == 17, "consistent match_len");
    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(us.begin(), us.end());
  Check(us[us.size() / 2] < 20.0, "128-probe median latency exceeded 20 us budget on 100K colliding prompt");

  // True match_len arbitration: when raw CopySuffix finds a 17-token verbatim match, passing
  // context_match=17 prevents a shorter 10-token virtual view match from overwriting it.
  NemoSlotViews views;
  auto vocab = std::make_shared<TekkenViewVocab>();
  vocab->pieces.resize(TekkenViewVocab::kSpecials + 256);
  for (uint32_t b = 0; b < 256; ++b) {
    std::string s(1, char(b));
    const uint32_t id = TekkenViewVocab::kSpecials + b;
    vocab->pieces[id] = s;
    vocab->rank_by_bytes[s] = id;
  }
  const auto enc = [](std::string_view text) {
    std::vector<int> ids;
    for (unsigned char c : text) ids.push_back(int(TekkenViewVocab::kSpecials + c));
    return ids;
  };
  const std::string doc =
      "File:\n"
      "10| int add(int a, int b) {\n"
      "11|   return a + b;\n"
      "12| }\n"
      "13| int sub(int a, int b) {\n";
  const std::vector<int> vprompt = enc(doc);
  views.Start(vprompt, vocab);
  views.lookup.WaitForTest();

  const std::vector<int> tail_ids = enc("int add(int a, int b) {\n  return");
  std::vector<int> chosen{901, 902, 903, 904, 905, 906, 907};
  // Stronger raw match (context_match=40 > 32-char view match) must keep chosen intact.
  views.DraftInto(chosen, tail_ids, 6, 7, false, 40);
  Check(chosen[0] == 901, "stronger 40-token raw match must not be overwritten by shorter view match");
  // Without raw match (context_match=0), DraftInto picks the bare-code view continuation (" a + b;").
  chosen.clear();
  views.DraftInto(chosen, tail_ids, 6, 7, false, 0);
  Check(chosen.size() == 7 && chosen[0] == int(TekkenViewVocab::kSpecials + ' ') &&
            chosen[1] == int(TekkenViewVocab::kSpecials + 'a'),
        "view match must trigger when stronger");
  views.ObserveAccepted(chosen.size());
  Check(views.HasResume(), "accepted view draft must arm resume");

  // During raw CopySuffix cooldown, DraftFromSlot must still allow active PromptViews resume to run.
  CopySuffixGuard guard;
  guard.Observe(5, 0, true);  // arms 1-step cooldown on raw copy
  LookupIndex raw(5, 1024, LookupIndex::Mode::PrimaryOnly);
  raw.Append(vprompt);
  raw.Append(tail_ids);
  std::vector<int> resumed;
  Check(views.DraftFromSlot(resumed, raw, guard, 7, 6, true, tail_ids.size(), false),
        "DraftFromSlot must run while PromptViews HasResume is active even during raw cooldown");
  Check(resumed.size() == 7 && resumed[0] == int(TekkenViewVocab::kSpecials + ' '),
        "resumed PromptViews draft must return continuation during raw cooldown");

  std::puts("PASS: CopySuffix 128-probe 100K long-range hit (< 20 us) + true match_len PromptViews arbitration");
}

// 6. Clean-room A1: Multi-slot 0-ULP JSON/grammar spec boost (ProposeForced, CutDrafts, TrimConstraintDrafts,
//    CopySuffixGuard non-pollution, AR witness isolation, kPendingThink safety, 262K vocab latency).
void TestA1ConstrainedSpecBoost() {
  using namespace crucible;
  using namespace crucible::nemochonk;

  // Build a real XGrammar ConstraintVocab with printable ASCII char tokens + stop,
  // plus a full 262,144-row NemoChonk-sized XGrammar ConstraintVocab for real 262K mask benchmarks.
  std::vector<std::string> toks;
  toks.reserve(100);
  for (int c = 32; c < 127; ++c) toks.push_back(std::string(1, char(c)));
  toks.push_back("\n");       // 95
  toks.push_back("<|end|>");  // 96 (stop)
  toks.push_back("</think>"); // 97
  toks.push_back("[THINK]");  // 98
  constexpr int kStop = 96, kThinkEnd = 97, kThinkStart = 98;
  auto id_of = [](char c) { return int(c) - 32; };
  auto vocab = MakeConstraintVocab(toks, kStop);
  std::vector<std::string> toks_262k = toks;
  toks_262k.reserve(size_t(kVocab));
  for (int i = int(toks_262k.size()); i < kVocab; ++i) toks_262k.push_back("<u" + std::to_string(i) + ">");
  auto vocab_262k = MakeConstraintVocab(toks_262k, kStop);
  Check(ConstraintVocabRows(*vocab_262k) == kVocab, "vocab_262k must have full 262,144 rows");

  const std::string schema =
      R"({"type":"object","properties":{"status":{"const":"ok"},"code":{"type":"integer"}},"required":["status","code"],"additionalProperties":false})";
  ConstraintSpec spec{"json_schema", schema, false};

  // 1. ForcedToken + ProposeForced chain on REAL 262,144-row XGrammar vocab with exact rollback & latency check.
  {
    auto c262 = MakeConstraint(*vocab_262k, spec);
    Check(c262 && c262->Armed() && !c262->Terminated(), "262K json_schema constraint must start armed");
    std::vector<int> f262;
    const int nf = c262->ProposeForced(7, f262);
    Check(nf >= 1 && f262[0] == id_of('{'), "262K XGrammar must force '{'");
    // Advance to a multi-choice state (after '{"status":"ok","code":') where digits 0..9 are all legal -> unforced.
    const std::string to_digit = R"({"status":"ok","code":)";
    for (char ch : to_digit) Check(c262->Accept(id_of(ch)), "262K schema accepts prefix to integer value");
    const auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < 50; ++iter) {
      f262.clear();
      Check(c262->ProposeForced(7, f262) == 0, "262K multi-choice integer state must return 0 forced tokens");
    }
    const double us_262k =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50.0;
    Check(us_262k < 5000.0, "real 262K XGrammar FillMask+ForcedToken probe stays well-bounded");
  }

  auto c = MakeConstraint(*vocab, spec);
  Check(c && c->Armed() && !c->Terminated(), "json_schema constraint must start armed");
  std::vector<uint32_t> mask_before, mask_after;
  c->FillMask(mask_before);
  const long tokens_before = c->counts.tokens;
  std::vector<int> forced;
  const int n_forced = c->ProposeForced(7, forced);
  Check(n_forced >= 1 && int(forced.size()) == n_forced, "must propose forced JSON prefix");
  Check(forced[0] == id_of('{'), "first forced token of JSON object must be '{'");
  c->FillMask(mask_after);
  Check(mask_before == mask_after && c->counts.tokens == tokens_before,
        "ProposeForced must roll back cleanly without mutating mask or token counts");

  // 2. ProposeForced after hypothetical prefix advances cleanly and rolls back BOTH prefix & forced.
  // Inside a JSON key string ("sta...), every character through the closing quote is uniquely forced;
  // after '"', optional JSON whitespace makes ':' non-unique so ProposeForced stops strictly (0-ULP!).
  const std::vector<int> prefix_open{id_of('{'), id_of('"'), id_of('s'), id_of('t'), id_of('a')};
  std::vector<int> ext = prefix_open;
  const int added = c->ProposeForced(7, ext, prefix_open);
  Check(added == 4, "after '{\"sta', exactly 'tus\"' must be uniquely forced before optional whitespace");
  Check(ext[prefix_open.size()] == id_of('t') && ext[prefix_open.size() + 1] == id_of('u') &&
            ext[prefix_open.size() + 2] == id_of('s') && ext[prefix_open.size() + 3] == id_of('"'),
        "forced continuation after prefix must match exact schema key");
  c->FillMask(mask_after);
  Check(mask_before == mask_after && c->counts.tokens == tokens_before,
        "ProposeForced with prefix must roll back prefix + forced cleanly");

  // 3. Rollback cap safety: prefix of size >= kConstraintRollback returns 0 without throwing.
  std::vector<int> huge_prefix(size_t(kConstraintRollback), id_of(' '));
  std::vector<int> out_cap;
  Check(c->ProposeForced(7, out_cap, huge_prefix) == 0 && out_cap.empty(),
        "ProposeForced must stay strictly within kConstraintRollback");

  // 4. kPendingThink & kInThink unarmed safety + dead-end (0 bits set) safety.
  struct StaticMaskState final : GrammarState {
    std::vector<int> allowed;
    int step = 0;
    explicit StaticMaskState(std::vector<int> a) : allowed(std::move(a)) {}
    bool Accept(int tok) override {
      if (step >= int(allowed.size()) || allowed[size_t(step)] != tok) return false;
      ++step;
      return true;
    }
    void Rollback(int n) override { step = std::max(0, step - n); }
    void FillMask(std::span<uint32_t> words) override {
      std::fill(words.begin(), words.end(), 0u);
      if (step < int(allowed.size()) && allowed[size_t(step)] >= 0) {
        const int tok = allowed[size_t(step)];
        words[size_t(tok) / 32] |= 1u << (tok % 32);
      }
    }
    bool Terminated() const override { return false; }
  };
  {
    // Optional [THINK] (kPendingThink): must NOT force before arming!
    Constraint pending(std::make_unique<StaticMaskState>(std::vector<int>{10, 11, 12}), kVocab, 2, true,
                       kThinkEnd, kThinkStart, 0);
    std::vector<int> out;
    Check(!pending.Armed() && pending.ProposeForced(7, out) == 0 && out.empty(),
          "kPendingThink must not force tokens before arming");
    Check(pending.Accept(kThinkStart) && !pending.Armed() && pending.ProposeForced(7, out) == 0,
          "kInThink must not force tokens");
    Check(pending.Accept(kThinkEnd) && pending.Armed(), "think_end arms grammar");
    Check(pending.ProposeForced(7, out) == 3 && out == (std::vector<int>{10, 11, 12}),
          "armed 262K-vocab constraint forces full unique chain");
    // Dead-end (0 legal bits) returns 0 cleanly.
    Constraint dead(std::make_unique<StaticMaskState>(std::vector<int>{-1}), kVocab, 2, false);
    out.clear();
    Check(dead.ProposeForced(7, out) == 0 && out.empty(), "dead-end grammar returns 0 forced tokens");

    // 262K-vocab latency benchmark on non-forced (early exit on word 0) and forced probes.
    struct MultiMaskState final : GrammarState {
      bool Accept(int) override { return true; }
      void Rollback(int) override {}
      void FillMask(std::span<uint32_t> words) override {
        std::fill(words.begin(), words.end(), 0u);
        words[0] = 0x3u;  // 2 legal tokens -> exits on word 0
      }
      bool Terminated() const override { return false; }
    };
    Constraint wide_unforced(std::make_unique<MultiMaskState>(), kVocab, 2, false);
    const auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < 500; ++iter) {
      out.clear();
      Check(wide_unforced.ProposeForced(7, out) == 0, "unforced returns 0");
    }
    const double us_unforced =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 500.0;
    Check(us_unforced < 50.0, "262K non-forced probe must stay fast (< 50 us)");
  }

  // 5. PrepareConstrainedDrafts: AR witness isolation, CRUCIBLE_EXACT=1 isolation (P1-01), rejected-lookup
  //    neural fallback (P1-07), EOS/stop_ cut (P1-08), SpecStats forced non-pollution (P2),
  //    PlanTree2 allow_branch=false (P1-06), and C4Round::Select constrained legal filtering (P1-05)!
  {
    auto g = MakeConstraint(*vocab, spec);
    // AR witness (spec==0 && lookup==0): untouched!
    std::vector<int> ar_lookup;
    DecodeRow ar_row{0, id_of('{'), 10, 0, false};
    Check(PrepareConstrainedDrafts(g.get(), true, false, 0, 0, 32, 7, 0, ar_lookup, ar_row) == 0, "AR copied=0");
    Check(ar_lookup.empty() && ar_row.depth == 0 && ar_row.trim_drafts == nullptr,
          "AR witness (spec=0, lookup=0) must remain completely untouched");

    // Non-verify Step(): untouched!
    std::vector<int> step_lookup;
    DecodeRow step_row{0, id_of('{'), 10, 0, false};
    Check(PrepareConstrainedDrafts(g.get(), false, false, 7, 7, 32, 7, 0, step_lookup, step_row) == 0, "Step copied=0");
    Check(step_lookup.empty() && step_row.trim_drafts == nullptr, "non-verify Step must stay untouched");

    // P1-01: CRUCIBLE_EXACT=1 (exact=true) keeps lookup/depth untouched and binds no A1 filter!
    std::vector<int> exact_lookup{id_of('!')};
    DecodeRow exact_row{0, id_of('{'), 10, 0, true};
    Check(PrepareConstrainedDrafts(g.get(), true, true, 3, 7, 32, 7, 3, exact_lookup, exact_row) == 1,
          "exact mode preserves original copied length");
    Check(exact_lookup.size() == 1 && exact_lookup[0] == id_of('!') && exact_row.trim_drafts == nullptr &&
              exact_row.depth == 0,
          "P1-01 CRUCIBLE_EXACT=1 must not mutate lookup or bind fast-only A1 filter");

    // P1-07: Rejected lookup with multiple legal continuations restores neural depth instead of zeroing it!
    {
      auto g_multi = MakeConstraint(*vocab, spec);
      const std::string pre = R"({"status":"ok","code":)";
      for (char ch : pre) Check(g_multi->Accept(id_of(ch)), "advance to multi-choice digit");
      std::vector<int> bad_lookup{id_of('X'), id_of('Y')};
      DecodeRow fallback_row{0, id_of(':'), 30, 0, true};
      const int cp = PrepareConstrainedDrafts(g_multi.get(), true, false, 3, 7, 32, 7, 3, bad_lookup, fallback_row);
      Check(cp == 0 && bad_lookup.empty() && fallback_row.lookup.empty() && fallback_row.depth == 3,
            "P1-07 rejected lookup with multiple continuations must restore neural depth");
    }

    // P1-08: Terminal stop_ token is cut from speculative lookup & neural prefixes (ordinary WalkDrafts keeps stop_).
    {
      auto g_end = MakeConstraint(*vocab, spec);
      const std::string done_json = R"({"status":"ok","code":7})";
      for (char ch : done_json) Check(g_end->Accept(id_of(ch)), "advance to valid JSON end");
      const std::array<int, 2> with_stop{kStop, id_of(' ')};
      Check(g_end->WalkDrafts(with_stop, false) == 1, "ordinary WalkDrafts still accepts stop_");
      Check(g_end->WalkDrafts(with_stop, true) == 0, "P1-08 WalkDrafts(stop_before_eos=true) excludes stop_");
      Check(TrimConstraintDrafts(g_end.get(), with_stop) == 0, "P1-08 TrimConstraintDrafts excludes stop_");
      std::vector<int> stop_lookup{kStop};
      DecodeRow stop_row{0, id_of('}'), 40, 0, true};
      const int cp = PrepareConstrainedDrafts(g_end.get(), true, false, 3, 7, 32, 7, 3, stop_lookup, stop_row);
      Check(cp == 0 && stop_lookup.empty() && stop_row.depth == 3, "P1-08 stop_ lookup cut cleanly");
    }

    // Verify with lookup [legal '{', legal '"', illegal 'X']: CutDrafts trims 'X', copied stays 2,
    // ProposeForced appends forced tokens after '{"', neural draft trim callback is bound,
    // and SpecStats::Record credits ONLY the 2 copied tokens (not forced tokens — P2).
    std::vector<int> mixed_lookup{id_of('{'), id_of('"'), id_of('X')};
    DecodeRow mix_row{0, 0, 10, 0, true};
    const int copied = PrepareConstrainedDrafts(g.get(), true, false, 3, 7, 32, 7, 3, mixed_lookup, mix_row);
    Check(copied == 2, "copied length must reflect legal copied prefix only (excluding forced tokens)");
    Check(int(mixed_lookup.size()) > copied && mixed_lookup[0] == id_of('{') && mixed_lookup[1] == id_of('"'),
          "ProposeForced must extend after legal copied prefix");
    Check(mix_row.lookup.size() == mixed_lookup.size() && mix_row.depth == 0, "forced drafts set lookup & zero depth");
    Check(mix_row.trim_drafts == &TrimConstraintDrafts && mix_row.trim_ctx == g.get(), "trim callback bound");
    Check(g->counts.cut_drafts >= 1, "illegal lookup draft counted in cut_drafts");
    SpecStats stats{};
    stats.Record(mix_row, int(mix_row.lookup.size()) + 1, int(mix_row.lookup.size()) + 1,
                 int(mix_row.lookup.size()), true, copied, copied);
    Check(stats.hits == 1 && stats.proposed == 2 && stats.accepted == 2,
          "P2 SpecStats must count only copied tokens, never forced grammar tokens");
    SpecStats forced_only{};
    DecodeRow fonly_row{0, 0, 10, 0, true, mixed_lookup};
    forced_only.Record(fonly_row, int(mixed_lookup.size()) + 1, int(mixed_lookup.size()) + 1,
                       int(mixed_lookup.size()), true, 0, 0);
    Check(forced_only.hits == 0 && forced_only.proposed == 0 && forced_only.accepted == 0,
          "P2 SpecStats with zero copied tokens must record zero lookup hits");

    // Test rank-free TrimConstraintDrafts directly on a linear neural draft [legal '{', illegal 'X', legal '"'].
    const int neural[3] = {id_of('{'), id_of('X'), id_of('"')};
    const long cuts_before = g->counts.cut_drafts;
    const int legal = mix_row.trim_drafts(mix_row.trim_ctx, std::span<const int>(neural));
    Check(legal == 1 && g->counts.cut_drafts == cuts_before + 2,
          "TrimConstraintDrafts must keep legal prefix and count cut suffix");

    // P1-06: PlanTree2 with allow_branch=false suppresses lateral alternates too!
    const auto tree_win = PlanTree2(
        id_of('{'),
        [&](int step, int) -> DraftPair {
          if (step == 0) return {id_of('"'), id_of(' '), 0.6f, 0.4f};
          return {-1, -1, 0.f, 0.f};
        },
        [&](int, int) { return std::pair{DraftPair{}, DraftPair{}}; }, 3, 6, false, 1.f, false);
    Check(!tree_win.fork.Branched() && tree_win.count == 2,
          "P1-06 PlanTree2(allow_branch=false) must suppress lateral branch insertion");

    // P1-05: C4Round::Select checks legal filter and hands the saved row to a legal peer!
    {
      auto g0 = MakeConstraint(*vocab, spec);
      auto g1 = MakeConstraint(*vocab, spec);
      std::array<DecodeRow, 4> c4_rows = {
          DecodeRow{0, 0, 10, 3, true},
          DecodeRow{1, 0, 10, 3, true},
          DecodeRow{2, 0, 10, 0, false},
          DecodeRow{3, 0, 10, 0, false},
      };
      c4_rows[0].trim_drafts = &TrimConstraintDrafts; c4_rows[0].trim_ctx = g0.get();
      c4_rows[1].trim_drafts = &TrimConstraintDrafts; c4_rows[1].trim_ctx = g1.get();
      C4Round round(c4_rows, 5);  // 4 roots + only 1 spare verification row!
      struct StepCand { int token; float lead; };
      const std::array<int, 2> order{0, 1};
      // Lane 0 has higher lead (9.0) but ILLEGAL token '!'; Lane 1 has lower lead (4.0) and LEGAL token '{'.
      const std::array<StepCand, 2> steps{{{id_of('!'), 9.0f}, {id_of('{'), 4.0f}}};
      std::array<std::vector<int>, 4> chosen{};
      round.Select(0, order, steps, [&](int i, int tok) { chosen[size_t(i)].push_back(tok); },
                   [&](int i, int tok) {
                     const int t[1] = {tok};
                     return c4_rows[size_t(i)].trim_drafts(c4_rows[size_t(i)].trim_ctx, std::span<const int>(t)) == 1;
                   });
      Check(chosen[0].empty() && chosen[1].size() == 1 && chosen[1][0] == id_of('{') && !round.lane[0].live,
            "P1-05 C4Round::Select must reject illegal lane and give its row to legal peer");
    }
  }

  // 6. Real logit-masked stateful KV AR-vs-A1 parity test (P1-09):
  //    Exercises the FULL 262,144-row XGrammar vocabulary (`vocab_262k`), computes deterministic dense float logits
  //    from the EXACT per-slot committed KV history + active window, injects BOTH illegal drafts (trimmed before
  //    target verify) AND grammar-legal WRONG drafts (digit '8' when target predicts '7', triggering real Save()/
  //    Rollback() with rollbacks_seen > 0!), and dispatches BOTH single-slot C1 AND real 4-slot mixed C4 batches
  //    through Model::DecodeBatch!
  {
    const std::string target_json = R"({"status":"ok","code":7})";
    std::vector<int> expected_body;
    for (char ch : target_json) expected_body.push_back(id_of(ch));
    expected_body.push_back(kStop);
    const std::vector<int> free_script{id_of('h'), id_of('e'), id_of('l'), id_of('l'), id_of('o'), kStop};

    struct MultiSlotStatefulModel final : Model {
      int vocab_n = kVocab;
      int bad_draft_tok = 0;
      int wrong_legal_tok = 0;  // Grammar-legal digit '8' when target predicts '7' -> triggers real Rollback!
      int selected = 0;
      std::array<std::vector<int>, 4> kv{};
      std::array<std::vector<int>, 4> saved_kv{};
      std::array<std::vector<int>, 4> scripts{};
      std::array<bool, 4> inject_wrong_legal{};
      std::vector<float> logits;
      int target_rows_seen = 0;
      int target_passes_seen = 0;
      int rollbacks_seen = 0;

      void Reset() override { kv[size_t(selected)].clear(); saved_kv[size_t(selected)].clear(); }
      void Select(int s) override { selected = s; }
      size_t SnapshotBytes(int, bool) const override { return 0; }
      void Transfer(int, uint8_t*, bool, bool) override {}
      void Readout() override {}
      void Synchronize() override {}
      void Save() override { saved_kv[size_t(selected)] = kv[size_t(selected)]; }
      void Rollback(std::span<const int> kept, int pos) override {
        ++rollbacks_seen;
        auto& sk = saved_kv[size_t(selected)];
        Check(int(sk.size()) == pos, "Rollback pos must match saved KV length");
        kv[size_t(selected)] = sk;
        for (int t : kept) kv[size_t(selected)].push_back(t);
      }
      void Commit(std::span<const int> kept, int pos, bool) override {
        Check(int(kv[size_t(selected)].size()) == pos + int(kept.size()),
              "Commit must observe exact rolled-back KV length");
      }
      void Target(std::span<const int> input, int pos, int count) override {
        Check(count == int(input.size()), "Target count must match input span");
        auto& skv = kv[size_t(selected)];
        Check(int(skv.size()) == pos, "Target pos must match live KV length");
        target_rows_seen += count;
        ++target_passes_seen;
        logits.assign(size_t(count) * size_t(vocab_n), -5.0f);
        std::vector<int> ctx = skv;
        const auto& script = scripts[size_t(selected)];
        for (int r = 0; r < count; ++r) {
          ctx.push_back(input[size_t(r)]);
          uint64_t h = 1469598103934665603ull ^ uint64_t(selected + 1);
          for (int tok : ctx) h = (h ^ uint32_t(tok)) * 1099511628211ull;
          float* row = logits.data() + size_t(r) * size_t(vocab_n);
          // Plant a higher illegal logit ('!') for constrained slots so ChooseGreedy MUST actively mask it out.
          if (selected < 2) row[bad_draft_tok] = 12.0f;
          const int step = int(ctx.size()) - 2;  // ctx[0]=prompt0, ctx[1]=prompt_root
          int want = (step >= 0 && step < int(script.size())) ? script[size_t(step)] : kStop;
          bool prefix_ok = (step >= 0 && step <= int(script.size()));
          for (int k = 0; prefix_ok && k < step; ++k) {
            if (ctx[size_t(k + 2)] != script[size_t(k)]) prefix_ok = false;
          }
          if (!prefix_ok) want = int(h % 95u);
          row[want] = 8.0f + float(h & 7u) * 0.01f;
        }
        skv = ctx;
      }
      std::span<const float> Logits(int row) override {
        return {logits.data() + size_t(row) * size_t(vocab_n), size_t(vocab_n)};
      }
      std::vector<int> Propose(int token, int, int depth) override {
        if (inject_wrong_legal[size_t(selected)] && token == (int(':') - 32)) {
          // Propose grammar-legal WRONG digit '8' followed by illegal '!' -> '8' passes trimming and hits target verify,
          // target predicts '7', forcing a genuine speculative rejection and Save/Rollback!
          std::vector<int> p;
          if (depth >= 1) p.push_back(wrong_legal_tok);
          for (int i = 1; i < depth; ++i) p.push_back(bad_draft_tok);
          return p;
        }
        return std::vector<int>(size_t(depth), selected < 2 ? bad_draft_tok : wrong_legal_tok);
      }
    };

    // 6a. Single-slot C1 full 262,144-row XGrammar vocab with BOTH trimmed illegal drafts AND rejected legal draft!
    auto run_c1 = [&](bool use_a1, bool wrong_legal) {
      MultiSlotStatefulModel m;
      m.vocab_n = kVocab;
      m.bad_draft_tok = id_of('!');
      m.wrong_legal_tok = id_of('8');
      m.scripts[0] = expected_body;
      m.inject_wrong_legal[0] = wrong_legal;
      m.kv[0] = {0};
      auto g = MakeConstraint(*vocab_262k, spec);
      std::vector<int> emitted;
      int pos = 1, last = 0;
      while (pos < int(expected_body.size()) + 2 && !g->Terminated()) {
        std::vector<int> lookup;
        DecodeRow r{0, last, pos, use_a1 ? 3 : 0, use_a1};
        if (use_a1)
          PrepareConstrainedDrafts(g.get(), true, false, 3, 0, int(expected_body.size()) + 3 - pos, 7, 3, lookup, r);
        m.DecodeBatch({&r, 1}, [&](int, int offset, std::span<const int> input, TreeFork) {
          int kept = 0;
          for (int row = 0; row < int(input.size()); ++row) {
            const auto row_logits = m.Logits(offset + row);
            const int raw_top = int(std::max_element(row_logits.begin(), row_logits.end()) - row_logits.begin());
            const int tok = ChooseGreedy(*g, raw_top, [&] { return row_logits; });
            Check(tok != m.bad_draft_tok, "ChooseGreedy must mask illegal logit on 262K vocab");
            emitted.push_back(tok);
            last = tok;
            ++kept;
            if (row + 1 == int(input.size()) || tok != input[size_t(row + 1)] || tok == kStop || g->Terminated()) break;
          }
          pos += kept;
          return kept;
        });
      }
      std::vector<uint32_t> final_mask;
      g->FillMask(final_mask);
      return std::tuple{emitted, m.kv[0], final_mask, m.target_rows_seen, m.target_passes_seen,
                        m.rollbacks_seen, g->counts.cut_drafts};
    };

    const auto [ar_toks, ar_kv, ar_mask, ar_rows, ar_passes, ar_rb, ar_cuts] = run_c1(false, false);
    const auto [a1_toks, a1_kv, a1_mask, a1_rows, a1_passes, a1_rb, a1_cuts] = run_c1(true, false);
    const auto [rb_toks, rb_kv, rb_mask, rb_rows, rb_passes, rb_rb, rb_cuts] = run_c1(true, true);
    Check(a1_toks == ar_toks && a1_toks == expected_body && rb_toks == ar_toks,
          "P1-09 262K stateful logit-masked A1 (clean & rejected-draft) must match AR bit-identically");
    Check(a1_kv == ar_kv && rb_kv == ar_kv, "P1-09 final KV history after Rollback/Commit must match AR bit-identically");
    Check(a1_mask == ar_mask && rb_mask == ar_mask, "P1-09 final 262K grammar mask must match AR bit-identically");
    Check(a1_cuts > 0 && rb_cuts > 0, "A1 must trim illegal neural drafts before target verify");
    Check(a1_rows == ar_rows, "clean A1 must waste zero target rows on illegal drafts or stop tokens");
    Check(rb_rb > 0 && rb_rows == ar_rows + 1,
          "P1-09 grammar-legal wrong draft ('8' vs '7') must exercise real Rollback() and match AR bit-identically");
    Check(a1_passes * 2 <= ar_passes, "A1 forced JSON drafting must slash target forward passes by >= 2x");

    // 6b. Real mixed 4-slot C4 dispatch through Model::DecodeBatch (262K constrained + rejected-legal + unconstrained):
    auto run_c4_mixed = [&](bool use_spec) {
      MultiSlotStatefulModel m;
      m.vocab_n = kVocab;
      m.bad_draft_tok = id_of('!');
      m.wrong_legal_tok = id_of('8');
      m.scripts = {expected_body, expected_body, free_script, free_script};
      m.inject_wrong_legal = {true, false, false, false};  // Slot 0 hits real grammar-legal wrong draft Rollback!
      for (int s = 0; s < 4; ++s) m.kv[size_t(s)] = {0};
      std::array<std::shared_ptr<Constraint>, 4> gs{};
      gs[0] = MakeConstraint(*vocab_262k, spec);
      gs[1] = MakeConstraint(*vocab_262k, spec);
      std::array<std::vector<int>, 4> emitted{};
      std::array<int, 4> pos{1, 1, 1, 1}, last{0, 0, 0, 0};
      std::array<bool, 4> done{false, false, false, false};
      while (std::any_of(done.begin(), done.end(), [](bool d) { return !d; })) {
        std::vector<DecodeRow> batch;
        std::array<std::vector<int>, 4> lookups{};
        std::vector<int> slot_of_row;
        for (int s = 0; s < 4; ++s) {
          if (done[size_t(s)]) continue;
          const int rem = int(m.scripts[size_t(s)].size()) + 2 - pos[size_t(s)];
          DecodeRow r{s, last[size_t(s)], pos[size_t(s)], use_spec ? 3 : 0, use_spec};
          if (use_spec && s == 2 && rem > 1) {
            // Slot 2: unconstrained lookup slot with one valid + one wrong draft (also exercises rollback!).
            lookups[2] = {id_of('h'), id_of('z')};
            r.lookup = lookups[2];
            r.depth = 0;
          }
          if (use_spec && gs[size_t(s)]) {
            PrepareConstrainedDrafts(gs[size_t(s)].get(), true, false, 3, 0, rem, 7, 3, lookups[size_t(s)], r);
          }
          batch.push_back(r);
          slot_of_row.push_back(s);
        }
        m.DecodeBatch(batch, [&](int idx, int offset, std::span<const int> input, TreeFork) {
          const int s = slot_of_row[size_t(idx)];
          int kept = 0;
          for (int row = 0; row < int(input.size()); ++row) {
            const auto row_logits = m.Logits(offset + row);
            const int raw_top = int(std::max_element(row_logits.begin(), row_logits.end()) - row_logits.begin());
            const int tok = gs[size_t(s)] ? ChooseGreedy(*gs[size_t(s)], raw_top, [&] { return row_logits; }) : raw_top;
            emitted[size_t(s)].push_back(tok);
            last[size_t(s)] = tok;
            ++kept;
            if (tok == kStop || (gs[size_t(s)] && gs[size_t(s)]->Terminated()) ||
                int(emitted[size_t(s)].size()) >= int(m.scripts[size_t(s)].size())) {
              done[size_t(s)] = true;
              break;
            }
            if (row + 1 == int(input.size()) || tok != input[size_t(row + 1)]) break;
          }
          pos[size_t(s)] += kept;
          return kept;
        });
      }
      return std::tuple{emitted, m.kv, m.rollbacks_seen, gs[0]->counts.cut_drafts + gs[1]->counts.cut_drafts};
    };

    const auto [c4_ar_toks, c4_ar_kv, c4_ar_rb, c4_ar_cuts] = run_c4_mixed(false);
    const auto [c4_a1_toks, c4_a1_kv, c4_a1_rb, c4_a1_cuts] = run_c4_mixed(true);
    Check(c4_a1_toks == c4_ar_toks && c4_a1_kv == c4_ar_kv,
          "P1-09 real mixed 4-slot C4 dispatch must match AR tokens & KV state bit-identically across all 4 slots");
    Check(c4_a1_rb > 0 && c4_a1_cuts > 0,
          "P1-09 mixed 4-slot C4 must exercise both illegal draft trimming and real speculative Rollback()");

    // Mixed ragged C4 planner check: constrained lane trimmed from 7 -> 2 frees rows for unconstrained peers.
    NemoRaggedDFlashPlan ragged{};
    NemoDFlashCalibration cal{};
    const float high[7] = {0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f};
    ragged.Include(0, cal, high, 2);
    ragged.Include(1, cal, high, 7);
    ragged.Include(2, cal, high, 7);
    const auto rw = ragged.Choose(4, 3, 16, 4, NemoRaggedDFlashPlan::LookupExpectedTokens(4));
    Check(rw[0] <= 2 && 4 + 4 + rw[0] + rw[1] + rw[2] <= 16 && (rw[1] + rw[2]) >= 6,
          "P1-09 mixed ragged batch redistributes rows freed by constrained trimming to peers");
    std::printf("PASS: Clean-room A1 JSON spec boost (262K vocab + C1/C4 stateful Rollback=%d AR=%d/%d vs A1=%d/%d, cut=%ld)\n",
                rb_rb + c4_a1_rb, ar_passes, ar_rows, a1_passes, a1_rows, a1_cuts);
  }
}

}  // namespace

int main() {
  try {
    TestCopySuffixLatencyAndGuard();
    TestOutputTailAndLivePromptViews();
    TestSpareRowDFlash2();
    TestUpstream724RuntimeContracts();
    TestCopySuffixLongRangeAndViewsArbitration();
    TestA1ConstrainedSpecBoost();
    std::puts("PASS: All transfer & runtime contract tests passed (0 skipped)");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
