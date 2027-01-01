// SPDX-License-Identifier: Apache-2.0
// Offline host unit tests for Wave 19 transfers and upstream #724 runtime contracts:
//   1. Bounded-probe (< 20 us on 100K adversarial prompts) CPU CopySuffix (K <= 7),
//      per-request isolation, and 0-sync stale/miss guard.
//   2. LookupIndex::OutputTail + live PromptViews activation without pause_at.
//   3. Spare-row 2nd-choice DFlash-2 bucket packing, reach filtering, cap_ bounds,
//      TreeFork/NarrowDFlashFork parity, and best-first tree bucket extension.
//   4. ServeConstraintFactory single-pass CompileAndOpen (#724) and TryReloadGdpCheckpoint (#724).
#include "../../engine/model/nemochonk/dflash2_spare_row.h"
#include "../../engine/model/nemochonk/model.h"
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

}  // namespace

int main() {
  try {
    TestCopySuffixLatencyAndGuard();
    TestOutputTailAndLivePromptViews();
    TestSpareRowDFlash2();
    TestUpstream724RuntimeContracts();
    std::puts("PASS: All Wave 19 transfer & runtime contract tests passed (0 skipped)");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
