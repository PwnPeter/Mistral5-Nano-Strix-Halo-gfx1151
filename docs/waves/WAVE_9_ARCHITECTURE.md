# Astra Wave 9 on Radeon 8060S

Wave 9 changes which speculative rows reach the native target, how the GPU reads those rows and where prefill work can overlap. **The measurements below are from Wave 8.** All Wave 9 checks in this checkout are offline. There was no GPU access, serving process or run on the full checkpoint.

## 1. Evidence and release controls

The MS-S1 Max couples 40 gfx1151 CUs and the CPU to 124 GiB of LPDDR5X-8000. The owner's sustained UMA range of 212–220 GiB/s makes a 1.5–2.0 ms saving equivalent to roughly 326–451 MiB of exposed transfers at saturation. This is a cost reference. A change to instruction issue or synchronization can save time without changing that many bytes.

The controlled Wave 8 benchmark comparison and the two Wave 8 sources give different reasons for keeping each part of the design.

| Native C4 at 100K | Rows per full pass | Tokens per stream per pass | ms per pass |
|---|---:|---:|---:|
| Astra W6 | 11.51 | 2.07 | 63.4 |
| Astra W8 `392fe88` | 7.98 | 1.74 | 49.95–51.13 |
| Opus W8 `bb2d925` | 8.28–8.42 | 1.94–2.08 | 54.97–57.00 |

Astra kept a roughly 5 ms lead at comparable widths. The dispatch-only comparison did not recover that difference. Grouping two BF16 or four MXFP8 strips per 128-bit load in `strand.h::RawOffset` and `native_decode.h::ReadStrip` preserves ascending K in each wave. Opus gained about 17% in yield at 2.04 versus 1.74. Its best counters reported 496–505 accepted drafts in 493–502 passes. Its `SlotDraftBar` and `ProposeBatch` can extend a confident chain without requiring another lane to run cold. Wave 9 combines these ideas. The live comparison is evidence for choosing the experiments, without a measured Wave 9 speedup.

Build with `NEMOCHONK_WAVE7=239`, `NEMOCHONK_WAVE8=255` and `NEMOCHONK_WAVE9=255`. The following sections give single-bit control values for the last mask, keeping the others fixed. W9=0 selects the Wave 8 algorithms. The masks are validated decimal integers from 0 to 255. `kernels/wave7.h` defines the flags. CMake, HIP compilation, the emulator, the build plan and both image labels use the same values. Paths below are relative to `crucible/engine/model/nemochonk` unless qualified.

The target keeps native BF16, MXFP8 and routed MXFP4 weights with their original scales. The current schema selects ten of 512 experts in each of 28 routed sublayers. The existing screen and draft proposals are provisional. The native target verifies them. No replacement target checkpoint, new quantization, learned calibration or external drafter is needed.

## 2. Confidence and the row budget · bit 1 · control 254

**Pourquoi.** `BalanceC4` could promote an 80% lane only by finding a free row or taking one from a lane below 40%. Four productive lanes typically stayed at one draft each. W6 shows why simply admitting three drafts per slot makes the route union too expensive.

**Comment.** `crucible/engine/ffi/nemochonk_sampling.h::SpecStats::Recent` maintains two independent histories per request, one for thinking and one for the answer. The last ten verified draft positions determine a hit percentage after five observations. Below 35%, request depth zero. After three root-only turns a lane may probe with one draft. A failed gate consumes that probe. The smoothed acceptance starts at 0.75. Each verified nonempty draft suffix contributes `(kept − 1) / (count − 1)`, clamped to [0,1], with weight 1/8. Discarded attempts do not count as verified misses. The request resets both histories on open. The C2/C3 credit path stays separate.

`batch_forward.h::Network::ProposeC4` packs only active slots at each step. The first source is the committed anchor, then the previous compact hidden row. The next draft consumes the last proposal token. The scoring race uses the same slot seed, min-p policy and absolute position. The MTP cache starts at `pos − 1` and advances one position per step. `gpu::AdvanceProposal` returns one token and one lead per active lane, eight bytes total per lane. One blocking readback remains per attempted step. A shorter next grid avoids calculating dead branches. A hot batch can still pay for several competing proposals before the row limit chooses the winners.

`c4.h::C4Round::Select` uses the gap between the winning and runner-up **block maxima**. The gap may include sampling noise. The two best individual vocabulary entries can share a block. This statistic is a confidence proxy. The values 1.734602 and 2.197225 are rounded log odds for 85% and 90% in a two-choice race. They do not establish calibrated target acceptance probabilities.

1. For smoothed share `a`, set `bar = 0.8 × clamp(1 + 2 × (0.75 − a), 0.6, 1.3)`. An invalid share falls back to 0.75.
2. `model.h::PlanDraft` keeps step `j`, numbered from zero, at lead ≥ `(2 + j) × bar`. The weakest lead in the prefix must also clear the 85% floor for a second draft and the 90% floor for a third. To start the next step it must already clear its floor and `3 × bar`. Reject NaN, negative leads and invalid token IDs. Positive infinity can represent a sole eligible candidate.
3. At each step rank admissible prefixes by descending weakest lead, then ascending stable slot ID. Commit only as many as fit. Keep each slot's last compact source index separate from its final target offset. A lookup can reserve one additional row. No filler is used.

`C4Budget` stores credit in fifths of a row. At zero initial credit the first limit is eight. With credit `c`, the limit is `8 + floor((c + 4) / 5)`. After the target accepts or rejects the proposed suffixes and `CommitBatch` completes, charge all verified rows `R` and set `c′ = min(6, c + 4 − 5 × (R − 8))`. The admission check keeps credit nonnegative. Summing the inequality over any prefix of `n` passes from empty gives `5 × ΣR ≤ 44n`. Capping saved credit at six gives a hard maximum of ten and prevents a long burst after idle turns. Leaving C4 resets the budget. The desired workload mean is 8.3–8.8. Weak prompts, short finishes and lookup restrictions can lower it.

Only native non-exact four-slot batches with 16-row capacity and W7 budgeting use the scheduler. `TeachBatch` repairs accepted suffix KV from the proper target predecessors and teaches the root when speculation was skipped. The target still controls tokens, logits and rollback. C1 uses the W8 lazy `PlanTree2`. Exact mode and DFlash retain their own windows. `test_c4.cc` exercises thresholds, phase isolation, cold probes, compact feedback, mixed lookup, 1,000 saturated passes and 20,000 shuffled batches. `native_model.cc::CheckC4` rejects suffixes while checking the true next roots.

**Transférabilité.** On GB10 SM121a, debit a token window for the measured cost of its expert union and tensor-parallel synchronization. On RTX PRO 4000 SM120a, keep the compact per-slot windows and retune their cost against PCIe cache misses and the 60 W power limit. Refit the lead thresholds on each workload.

## 3. Ten-row execution · bit 2 · control 253

**Pourquoi.** Nine rows formerly selected the 12-row native bucket and lost the shared update dispatch. The screened vocabulary head rounded past eight to 16. These are separate costs.

**Comment.** `kernels/native_decode.h::DecodeWidth` now maps 9–10 to `R=10` and retains 12 for 11–12. `native_fused.h::kShareUpdate` extends the joint expert W1 and GDP or DSA projection grid. With W7 dispatch, `kWideUpdate` adds wide `DecodeQueue` work in groups of eight within `NativeUpdate`. A second trip handles longer descriptors. `NativeShared` runs the existing bidirectional `Direct` W2 traversal beside shared W1, reusing its 64 KiB of LDS. `kernels/head_screen.h` selects `Coarse<10>`. The runtime row count masks tail reads and stores. The native decode, fused and screened head tests check boundary rows, inactive destinations and full-readout agreement.

**Transférabilité.** GB10 can specialize CUDA graph shapes around measured pass widths and keep the same routing order across ranks. On SM120a, combine independent CTA ranges only where register and shared-memory allocation allow the desired occupancy. Compare nine real rows against padding and split launches.

## 4. Strands read-ahead · bit 4 · control 251

**Pourquoi.** Variable-length exponent lookups form a dependency chain. Fixed-offset sign and mantissa reads can issue earlier. Wider exponent loads reduce refill frequency while the native representation and arithmetic stay fixed.

**Comment.** In `kernels/native_decode.h::StrandBlock`, eight- and ten-row buckets with K ≥ 1,536 request the following literal strip before decoding the current one. The final iteration issues no next-strip read. `RowCodes` uses `ExponentStream<4>` in these two row buckets. Each lane loads 16 bytes, filling a 128-word bank per wave. Two banks require 1 KiB per wave. Fewer than 32 words remain at a refill, so the new 128 words cannot overwrite unread data in the 256-word ring. The buffer descriptor bounds each aligned read to the padded strand. The original two-word reader remains for other widths and GDP panel restoration. Lane ballots, escape literals, LUT, reduction order and ascending-K dot chains are unchanged. More LDS or live registers can offset fewer load instructions. Inspect the control before attributing a gain.

**Transférabilité.** On GB10 or SM120a, use aligned vector reads and warp prefix counts with the same tail proof. Tune shared-memory bank size and prefetch distance separately. GB10 shares LPDDR bandwidth with its CPU. On the RTX, include cache locality and energy per decoded token in the comparison.

## 5. Compact C4 metadata · bit 64 · control 191

**Pourquoi.** A full `gpu::Pass` reserves nine maps for 32 rows. Blocking 16,216-byte host uploads between small draft steps and before verification can create launch gaps.

**Comment.** `batch_pass.h::StageC4Draft` passes 1,048 bytes by value, including exact source and prior pointers, per-row race, token, position and shifted cache row. `StageC4Target` passes 1,864 bytes with four GDP windows, four base rows per DSA layer, races and live token IDs. One Wave32 per slot reconstructs up to four positions across eight layers. `Cache::Row` varies only in position inside a slot, including at a 64-token page boundary. Host counts and context stay in `PassScope`. The default stream orders the staging kernel before its consumers. The proposal and teacher paths use the same draft layout. Other batch geometries retain full uploads. `test_native_fused.hip::Metadata` compares every consumed field for 4/3/2/1 windows, including GDP history and distinct page tables.

**Transférabilité.** GB10 can stage rank-local descriptors on the consumer stream, with identical logical positions on all ranks. SM120a can replace small synchronous PCIe copies with kernel arguments or a pinned descriptor ring. Measure the extra launch against the removed stalls.

## 6. GDP panels and the prefill tile · bit 8 · control 247

**Pourquoi.** At 25,600 tokens the difference between 2,989.9 and 3,018.8 tokens/s is about 82 ms. The two first repetitions were 3,001.5 and 3,034.1. The source inspection rules out one explanation for the gap. Opus Wave 8 `native_prefill_forward.h::NativeRecurrent` expands four Huffman inputs for each GDP layer, while Astra restores four matrices in one `RestoreGdpPanels` launch from Strands. Both materialize `18,432 × 3,072 × 2 × 32 = 3,623,878,656` bytes per eligible chunk. Even a partial second chunk pays for its weights. The 25.6K pass therefore writes 6.75 GiB. Reading different compressed inputs and transposing them can cost different amounts. Equal output sizes alone cannot explain the timing.

The reference profile attributed 26.2% to GDP tiles and 13.4% to dense tiles. At 215 GiB/s the **writes alone** correspond to roughly 15.7 ms per chunk. The actual duration also depends on compressed reads, decompression, cache reuse and concurrent work. Reaching 3,060–3,100 would save roughly 196–304 ms against Astra W8 at 25.6K. Savings are also needed in experts and attention. The W7 120-VGPR retile regressed to 2,740.5 at the same length. W8 recovered with the high-reuse tile. Keep `kernels/native_tile.h::TileProduct` unchanged at 256 threads, eight waves, a 256 × 128 output, 128 accumulators per lane and 24 KiB LDS. The seven compiled variants use 208–212 VGPRs.

**Comment.** `forward.h::Target` keeps a pointer local to the current pass. `native_prefill_forward.h::PrefillFfn` runs a dense or expert sublayer on the default stream while `RestoreStack` launches `kernels/strand_expand.h::ExpandGdp<true>` on `trunk_device.h::Overlap`'s nonblocking stream. The producer waits for prior arena users. The default stream joins the producer before the next reader. The stack is consumed once by `NativeRecurrent` and the pointer is cleared with `std::exchange`. Shape checks on Q, K, V and gate run for both schedules. The compact BF16 and rounded FP32 TileProduct paths use the same panel bytes. Causal scan order, history, layer indices and the final skipped-row policy stay intact.

The first GDP layer has no predecessor. Of the 31 eligible transitions, 28 follow experts and three follow a dense sublayer. The 72 MiB arena front holds the largest FFN expansion. The disjoint 108 MiB tail holds the next stack. Static assertions cover the MoE wrapper and both shared tiles. At 16K the existing 152 MiB arena grows to 180 MiB. This schedule retains no expanded panels between chunks. Keeping all 32 would cost 3.375 GiB.

The overlap requires native prefill with shared GDP, the BF16 and MX8 paths, at least 128 rows and the tile minimum, a following GDP without the Huffman input copy, no explicit overlap schedule and no active profiler. A layer boundary that can yield to another pass stays serial. Existing overlap event pairs are retired in batches. The exception path synchronizes both streams before workspace reuse. GPU scheduling can serialize independent kernels or let them compete for UMA. Verify elapsed time with W9=255 versus 247 **without** profiling. Use `CRUCIBLE_PROFILE=1` separately for serialized `gdp_inputs_ms`, `tile_gdp`, `experts` and `dsa_attend`. W7=111 versus 103 with W9=247 holds vision residency constant while comparing representations.

**Transférabilité.** On GB10 SM121a, budget the disjoint regions per rank and check whether stream waits contend with collective operations. Retune tensor-core tiles for `mma.sync`. On SM120a, reserve the tail only after KV and the expert cache fit. Check energy and memory traffic during overlap on the 60 W board.

## 7. Expert activation strips · bit 16 · control 239

**Pourquoi.** Routed experts accounted for about 30.5% of the reference prefill profile. W1 already publishes four scales per aligned word. W2 previously needed two activation loads over those same four groups.

**Comment.** `kernels/native_activation.h::Bytes` groups 128 columns in four groups of 32 when W7 packed scales are enabled. Within a strip each of 16 lanes owns one aligned eight-byte bundle per route. Pair `p` from group `g` occupies bytes `8p + 2g` and `8p + 2g + 1`. `StoreGroup` and `native_expert_pair.h::PairFirst` write disjoint halfwords in the common layout. `native_expert_sparse.h::SparseSecondKernel` fetches one b64 per four steps and shifts by 16 bits per use. The scale shifts by eight. The 64-column b32 control remains available. Activation payload size, code generation, scale fallback for small values, sparsity ballots, route order, WMMA order and rounding stay fixed. Poisoned tails, bytewise epilogue comparisons and long mixed expert plans check the layout. The tradeoff is a wider W1 store footprint and additional W2 register pressure.

**Transférabilité.** On GB10, group producer stores and consumer loads around the native block-scale cadence, then check sectors per warp. On SM120a, compare the cost of strided producer stores and register lifetime against the load count at sustained power. Preserve scale and code pairing across the two kernels.

## 8. DSA value scaling · bit 32 · control 223

**Pourquoi.** In `kernels/native_gather.h::GatherRows`, the 16 heads of a subtile previously repeated the same maximum over value scales and the same power-of-two multiplication. Long prompts keep those operations inside the repeated sparse gather loop.

**Comment.** With W7 half-wave ownership, each lower half-wave resolves 16 consecutive rows. For each of the two value groups, the row producer tests whether any scale is positive and whether any is at least 2⁻⁶⁴. Masking the two votes to the lower 16 lanes implements `0 < max(0, scales) < 2⁻⁶⁴`, including empty rows. The producer multiplies tiny scales by 2⁶⁴ once and saves 2⁻⁶⁴ for compensation, otherwise one. The two alternating factors use offsets 16 and 17 in each 20-float `peak` row. The 16 head peaks use offsets 0–15. After the score and softmax barriers, head zero in `StageWeights` copies the current factor into `down`. A further barrier publishes it to `AccumulateSubtile`. This separation is necessary because a fast wave can begin publishing the block two iterations ahead while a slow wave is still accumulating the current block. The slow wave reads only `down`, which is protected until the next score barrier. The W8 pitch of 18 keeps the total at 31,168 LDS bytes with four static barrier sites. The score order, head-specific peak normalization, FP16 conversion, split order and compensated WMMA accumulation stay unchanged. `test_native_gather.hip` checks zero, tiny and exact-threshold scales, paged tails and 100,003 positions against the prior gather.

**Transférabilité.** On GB10 and SM120a, express the vote over exactly the participating lanes using CUDA warp masks. Preserve the two in-flight scale planes and validate numerical boundaries. Measure shared-memory occupancy on GB10 and the effect on sustained clocks on SM120a.

## 9. Vision and memory · bit 128 · control 127

**Pourquoi.** W8 reached readiness in 19 s with 14 resident layers and 16 streamed layers. Its two-color smoke test took 1.31 s. The W9 target is 1.2 s. The resident prefix and W8 parallel expert scale packing remain unchanged to protect cold start.

**Comment.** `vision_gpu.h::LayerPipeline::Prime` starts reading the first streamed layer while `GpuEncodeVisionImage` submits the resident prefix. The future owns no HIP work. It joins before either phase reads the result and before pipeline destruction. `weights.h::VisionStream::ReadPhase` uses the original open files, offsets and native BF16 bytes. Two coherent mapped slots alternate by layer. Each slot has disjoint attention and MLP regions, each with its own completion event. Reuse waits only for that region. A failed allocation retries with one slot. If a mapping is unavailable the existing blocking upload path remains. Unwinding drains stream zero before releasing mappings. `tests/emu/vision_arena.cc` checks five synthetic layers, region isolation and both wraps.

| Increment at the 16K production setting | Bytes |
|---|---:|
| Larger GDP tile arena | 29,360,128 |
| One extra mapped vision slot while encoding | 109,060,096 |
| Both vision slots together | 218,120,192 |
| Additional persistent target weights | 0 |

Adding 28 MiB to the 70.69 GiB W8 high-water mark gives 70.72 GiB for text. Even adding both mapped slots to that estimate gives 70.92 GiB. This is allocation arithmetic. It excludes allocator changes, event bookkeeping and page cache variability. Measure boot, idle, first and repeated images, text after vision and four-stream 100K peaks separately against 71.2 GiB. No new always-resident vision layer is charged to boot.

**Transférabilité.** GB10 can overlap descriptor reads and resident compute on its unified memory after checking CPU and GPU contention. The discrete SM120a path should use pinned staging, explicit asynchronous DMA and per-slot completion. Count the device copy against VRAM.

### Resident allocations inherited from Wave 8

The supplied checkpoint headers give 30 identical transformer layers with nine tensors and 109,060,096 bytes each. The 14 resident layers cover 126 slices. The 16 streamed layers cover 144. The emulator checks both sides of the boundary, mapped region reuse and the scratch bounds. The table counts identifiable payload allocations against Wave 6. The Huffman lower bound includes one low byte per weight, at least one bit per exponent pair, a 144-byte descriptor per row and one 4,096-byte table per matrix. A raw fallback row is larger. Guards, word padding, temporary staging, allocator rounding and page cache are excluded.

| Change or quantity | Bytes |
|---|---:|
| 589,824 rows × 3,072 low bytes | 1,811,939,328 |
| Minimum exponent stream, 192 bytes per row | 113,246,208 |
| Huffman row descriptors | 84,934,656 |
| 128 code tables | 524,288 |
| Minimum separate GDP image removed | 2,010,644,480 |
| Added vision prefix, 14 layers | 1,526,841,344 |
| Minimum net reduction in these resident allocations | **483,803,136 (0.451 GiB)** |
| Remaining layer bytes read for an uncached image | 1,744,961,536 |

### Historical allocation reference

The original Wave 6 gross reduction against the 16K Opus seed is preserved below for reproducibility. This historical comparison used a fully streamed tower. Do not add its gross figure a second time to the Wave 7 difference.

| Allocation removed in the historical comparison | Bytes |
|---|---:|
| Long FP32 residual streams | 301,989,888 |
| Separate dense activation input | 301,989,888 |
| Thirty vision transformer layers, including norms | 3,271,802,880 |
| Dedicated vision workspace | 704,692,224 |
| **Gross reduction** | **4,580,474,880 (4.266 GiB)** |

## Decode traffic reference

The Wave 6 sample extrapolation for the current strand geometry was 3,966.4 MB of fixed projections plus a 429.0 MB head screen. The W7 sign and mantissa permutation changes load width without changing these bytes. The following older 16-row layout estimate uses 240 GB/s, excludes expert, KV, activation and cache traffic, and is retained for the shape-based checks in `tests/check_delivery.py`. Neither estimate measures DRAM traffic or pass latency.

| Fixed traffic of a pass | Historical packs | Huffman rows | 16-row strands | Extra time over packs |
|---|---:|---:|---:|---:|
| GDP projections (1.97 G weights) | 1,151.6 MB | 2,755.0 MB | 2,650.8 MB | 6.2 ms |
| Router, routed down and up | 181.7 MB | 247.4 MB | 238.6 MB | 0.2 ms |
| DSA projections and index keys | 190.1 MB | 238.1 MB | 195.4 MB | 0.0 ms |
| Shared FFN | 484.4 MB | 726.7 MB | 613.9 MB | 0.5 ms |
| Dense FFN | 207.6 MB | 311.4 MB | 258.6 MB | 0.2 ms |
| Q4 screen of the head | 429.0 MB | 429.0 MB | 429.0 MB | 0 |
| **Sum** | **2,644.5 MB** | **4,707.6 MB** | **4,386.3 MB** | **7.3 ms** |

## 10. Offline verification and limits

The pinned ROCm 10.2 compiler emitted 857 backend and 74 drafter entries, or **931 Wave32 kernels**. The assembly audit checks all of them for zero private bytes, SGPR and VGPR spills, folded spills and scratch instructions. The 90 standalone decode specializations cover ten widths. Control-flow inspection found no workgroup barrier on a loop in a standalone Strands projection.

| Selected default kernel | VGPRs | LDS bytes | Interpretation |
|---|---:|---:|---|
| `Inputs<8,false>` | 120 | 12,288 | The baseline used 112 registers and 8,192 bytes. The wider ring removes b64 refills here. |
| `NativeUpdate<8,1536>` | 162 | 8,192 | Up from 144 registers in W8. Time this width separately. |
| `NativeUpdate<10,1536/4096>` | 144 | 8,192 | Both widths retain BF16 dot instructions. |
| `NativeShared<10>` | 169 | 65,536 | The routed W2 folds still bound shared storage. |
| `StageDraft` / `StageTarget` | 13 / 16 | 0 | Separate stream-ordered staging launches. |
| `SparseSecondKernel<16/32>` | 177 | 65,536 | The 16- and 32-row controls used 173 and 167 registers respectively. The four-group path emits b64 activation loads. |
| `GatherRows<false>` | 217 | 31,168 | Up from 215 registers. The padding holds the next factor and leaves four barrier sites. |

`tests/offline_fedora.sh host-all` passed all 84 registered tests, including the recorded PyTorch parity stream. The W9=0 control passed all 22 NemoChonk CTests. The 108 source checks passed. The scheduler test checks the bound after every pass. It reached 8,800 rows in 1,000 saturated passes and exercised 20,000 randomized batches under permutation. Both session policies replayed 64 rotating batches with hot and cold streams.

The 18 CPU-translated HIP suites covered projection widths 1–16, expert payloads and canaries, native scales, GDP panel restoration, compact metadata, DSA gathers, vision slot reuse and DFlash state parity. Additional expert tests checked 9 and 16 rows. The synthetic scale loader compared 12,288 matrices byte for byte per sweep. With 11,520 staged, two reader sweeps took 1.217 and 1.241 s. The serial sweeps took 2.744 and 2.688 s. These CPU timings cover the synthetic scales only.

The short synthetic network passed 105 row checks on each of W9=255 and W9=0. All 86 printed KL values and all six first proposals agreed between builds. Short and long median KL were 0.00151 and 0.00113 nats against the scalar reference. The maxima were 0.0219 and 0.00137. The draft at position 24 disagreed with the scalar reference in both builds. The target verified the draft. The independent `c1-wave9` comparison of eight greedy and keyed windows matched all proposal inputs, parent indices, branch flags and 33 full target rows byte for byte.

The `c4-wave9` comparison exercises the actual compact MTP loop on translated HIP. It runs the same lead policy with W9=255 and W9=1, which uses the prior kernel widths and metadata copy. Slot order rotates. A tight keyed min-p cutoff produces strong leads. A root-only pass banks credit, then one slot gets three drafts while its peers each get one. The harness forces different amounts of partial acceptance and compares the following roots. Both arms matched all proposal inputs and 35 full target rows byte for byte at widths 4, 10, 8, 9 and 4. This isolates execution parity. The forced acceptance counts cannot predict throughput.

The default gather has 20 static `v_max3_f32` instructions versus 28 in the W9=0 control. Both issue 32 FP16 WMMA instructions in the assembly and use four barrier sites. `Inputs<8,false>` has 35 b128 and zero b64 buffer-load sites, compared with ten and 23. `SparseSecondKernel<32>` has eight b64 and 20 b32 sites, compared with zero and 28. Static counts include both the initial loads and the loop body. Execution counts and DRAM traffic depend on the input and the cache.

W9=255 and W9=0 each emit 931 kernels with zero spills and zero private scratch. Even with the old host dispatch, ROCm emits the added ten-row specializations and both staging kernels. The control's ten-row `NativeUpdate` uses zero LDS and contains no BF16 projection. `tests/isa/linked.py` checks the eight- and ten-row projection LDS sizes and the gather layout as well as the AMDGPU scratch and spill fields. This detects a stale build that a kernel count alone would miss.

The final offline link produced the plugin, the short CPU reference and 28 gfx1151 test programs. Static ELF inspection confirmed all 931 plugin entries and 12,976 test kernel records including duplicates. Every record declared Wave32, zero private scratch and zero scalar and vector spills. The linked plugin and all test bundles containing the gather use the final 31,168-byte layout. The GPU binaries were never executed.

All 28 delivery checks passed. The locked offline Rust release build succeeded with the cached static codecs. Its executable embeds the verified source ID. The source manifest contains 2,781 entries. The engine source ID is `e83ecb62537c03b1ab9ad8791d104e281ddecbc3`. The two planned local tags are `localhost/mistral5-nano-astra:wave9` and `localhost/mistral5-nano-astra:wave9-tests`. No new image was built or published.

The compiler runner uses rootless, digest-pinned Podman, read-only sources, private writable scratch, no network and no device mappings. It checks ports and removes each compiler container by ID. The private audit stays outside the tracked source.

`VERIFY_FEDORA.md` specifies separate controls and the device-only acceptance procedure. CPU emulation cannot measure GPU scheduling overlap, power, high-water memory, throughput or cross-wave timing. Full-checkpoint PPL, vision latency, the 11 device suites, independent single-stream retrieval and all four 100K needles remain hardware checks.
