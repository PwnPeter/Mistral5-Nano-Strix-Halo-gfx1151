# Astra Wave 9 · native Mistral 5 Nano 95B

**Wave 9 is an offline candidate.** It replaces the eight-row donor rule with confidence-gated drafts and enforces a cumulative ceiling of 8.8 rows per C4 pass. It also keeps nine and ten rows on the fused path and overlaps restoration of up to 31 of the 32 GDP input stacks per eligible prefill chunk. The next decision requires device measurements. No GPU, live server or full checkpoint was used in this wave.

## Pourquoi

The MS-S1 Max's 40 gfx1151 CUs and CPU share 124 GiB of LPDDR5X-8000. At roughly 212–220 GiB/s sustained, rereading projections, fetching additional experts and waiting for small synchronous copies can all matter. The Wave 8 comparison separates two effects.

* **Cost per pass.** Astra W8's 128-bit grouped Strands and ascending-K Wave32 reductions ran at 49.95–51.13 ms with 7.98 rows. Opus W8 ran at 54.97–57.00 ms with 8.28–8.42 rows. The dispatch-only comparison did not recover Astra's roughly 5 ms advantage. The native representation and dot order stay in place.
* **Yield.** Astra averaged 1.74 tokens per stream per pass. A lane below 40% rarely existed to donate a row. Opus used a score lead with a slot-local acceptance estimate and reached 2.04–2.08 on its best runs, about 17% higher at 2.04. W6's 11.51 rows cost 63.4 ms. The new scheduler prices a limited number of extra rows.
* **Prefill.** Astra W8 measured 2,989.9 tokens/s at 25.6K and Opus measured 3,018.8. The first repetitions were 3,001.5 and 3,034.1. Both write 3.375 GiB of expanded inputs per eligible chunk. Opus expands four Huffman matrices in `NativeRecurrent`. Astra restores the stack from the shared Strands image. That leaves an observed gap of about 82 ms per 25,600 tokens with no established cause. The unprofiled serial control tests the overlap hypothesis. The high-reuse 208–212 VGPR `TileProduct` remains unchanged.

## Comment and Transférabilité

The build defaults are `NEMOCHONK_WAVE7=239`, `NEMOCHONK_WAVE8=255` and `NEMOCHONK_WAVE9=255`. The W9 column shows the value to **disable just that change**. Use W9=0 for the combined Wave 8 algorithm control. Paths refer to `crucible/engine/model/nemochonk` unless qualified. `ARCHITECTURE.md` gives the data layouts, guard conditions and tests.

| W9 control | Why and how it works on gfx1151 | GB10 SM121a | RTX PRO 4000 SM120a |
|---|---|---|---|
| 254 · C4 | `crucible/engine/ffi/nemochonk_sampling.h::SpecStats` tracks each phase's last ten draft outcomes and 1/8-smoothed acceptance. `batch_forward.h::ProposeC4` and `c4.h::C4Round` compact live prefixes, gate the weakest lead and rank by lead then slot ID. Cold lanes below 35% teach their root and periodically probe. `C4Budget` caps bursts at ten and prefixes at 8.8. | Price extra experts and inter-rank waits before admitting another draft. | Keep ragged batches and charge PCIe misses against yield. |
| 253 · row width | `kernels/native_decode.h::DecodeWidth`, `native_fused.h::NativeUpdate` and `NativeShared` keep rows 9–10 with the wide W1 queue and Direct W2. `kernels/head_screen.h::Coarse<10>` avoids padding to 16. Real row masks guard every tail. | Select graphs for common batch widths. | Check occupancy of combined CTA ranges at 60 W. |
| 251 · Strands | `kernels/native_decode.h::StrandBlock` overlaps the next literal strip with variable-length decoding for K ≥ 1,536 in the 8/10 buckets. `ExponentStream<4>` reads four words per lane into two wave-private banks. The descriptor bounds every load. Dot order is identical. | Use aligned vectors with warp prefix counts. | Balance deeper buffering against occupancy and energy. |
| 247 · GDP | `forward.h::Target` and `native_prefill_forward.h::PrefillFfn` restore the next stack on a separate stream during the preceding FFN. A 72 MiB front and 108 MiB tail cannot overlap. Stream events protect reuse. Pauses, profiles and small prompts retain serial work. | Budget scratch per rank and check contention with collectives. | Reuse temporary storage only when KV and the expert cache still fit. |
| 239 · experts | `kernels/native_activation.h::Bytes` and `native_expert_pair.h::PairFirst` arrange four 32-column groups per strip. `native_expert_sparse.h::SparseSecondKernel` replaces two b32 activation reads with one b64. Codes, scales, sparsity and WMMA order stay fixed. | Match native scale and activation cadence. | Compare wider stores and longer register lifetimes with fewer loads. |
| 223 · DSA | `kernels/native_gather.h::GatherRows` votes once per 16-row group on the tiny-scale test, then shares the exact rescaling across 16 heads. Two pending factors fit in LDS padding. A barrier protects the factor still in use. Causal visibility and reduction order stay fixed. | Use masked warp votes and measure shared-memory occupancy. | Check the numerical boundary and sustained clocks. |
| 191 · metadata | `batch_pass.h::StageC4Draft` and `StageC4Target` pass 1,048 and 1,864 bytes as launch arguments instead of blocking 16,216-byte uploads. Each target wave reconstructs a slot's positions with its own page table. The consumer follows on the same stream. | Use local descriptors on each rank. | Compare launch arguments with pinned DMA. |
| 127 · vision | `vision_gpu.h::LayerPipeline` primes the first remote layer during the resident prefix. Two temporary mapped slots have separate attention and MLP completion events. A one-slot retry and blocking fallback cover allocation failure. Boot retains the 14+16 split. | Overlap file reads and resident compute within the UMA budget. | Double-buffer pinned transfers with explicit completion events. |

The confidence signal is the gap between the top two **block maxima**, including keyed sampling noise when applicable. The second and third draft floors of 1.734602 and 2.197225 correspond to 85% and 90% in a two-choice race. Actual acceptance is uncalibrated. A full pass gets four mandatory roots, at most one lookup row per slot and up to six additional rows in total. Starting from zero credit, every completed pass earns four fifths of a row and spends one row per row above eight. Credit is capped at six fifths. The target verifies every token. A weak workload can run below 8.3 rows. Exact mode, DFlash and the C1 `PlanTree2` scheduler keep their own rules.

## What the next hardware comparison must establish

| Metric | Measured Astra W8 | Wave 9 goal |
|---|---:|---:|
| Full C4 rows and yield | 7.98 and 1.74 | 8.3–8.8 and 1.95–2.08 |
| Full C4 time | 49.95–51.13 ms | 48–49 ms or less |
| 100K C4 aggregate generation | 135.49 tokens/s, 138.81 summed | 150–158 aggregate |
| Short C4 aggregate generation | 151.32 tokens/s | 164–172 |
| Short C1 prose / code / low | 65.22 / 70.61 / 75.56, low peak 81.86 | ≥65.2 / 72 / 76 |
| Cold PP at 6.5K / 25.6K / 51.2K | 2,901.0 / 2,989.9 / 2,893.1 | ≥2,940 / 3,060–3,100 / ≥2,940 |
| 100K C4 PP and needles | 2,806.9 and 4/4 | ≥2,850 and 4/4 |
| Cold readiness and UMA | 19 s and 65.19 → 70.69 GiB | ≤19 s and ≤71.2 GiB peak |
| Two-color vision | 1.31 s | ≤1.2 s |
| Device suites and exact-oracle PPL deltas | 11/11 and −0.044% / +0.116% | Recheck all 11 and reproduce both deltas |

At 1.95 tokens per stream and 49 ms, four fully occupied slots would yield 159.18 tokens/s before overhead. At 2.04 and 49 ms the corresponding figure is 166.53. These arithmetic checks exclude arrival, drain and host costs. Count elapsed aggregate throughput separately. The W8 single-stream 100K needle missed its length limit. Verify it independently of the four-stream result.

The 16K tile allocation increases by 28 MiB. Adding this and both temporary mapped vision slots to the W8 peak gives 70.92 GiB before allocator, cache and workload variation. This estimate needs measurement. Keep all native target formats and the parallel scale loader. No persistent expanded GDP image is added.

## Offline verification

* **84/84 CTests** passed with no skips, including the recorded parity oracle. The control passed all **22/22** NemoChonk CTests. All **108** source and layout checks passed.
* ROCm 10.2 emitted **931 Wave32 kernels** for gfx1151. All passed the zero-spill and zero-private-scratch checks. The seven high-reuse tile variants stayed at 208–212 VGPRs. The eight-row GDP update grew from 144 to 162 VGPRs. Profile this tradeoff separately.
* The scheduler test admitted exactly 8,800 rows in 1,000 saturated passes and checked 20,000 mixed batches under permutation. The **18 CPU-emulated HIP suites** checked 1–16-row native projections, compact metadata across page boundaries, four-matrix GDP restoration, expert activation bytes, paged DSA at 100,003 positions, two-slot vision reuse and DFlash 1/6/16-row state equality.
* The 105-row synthetic network passed on both masks, matching all reported KL values. The short and long median KL were 0.00151 and 0.00113 nats against the scalar reference. The two builds shared one first-draft disagreement with that reference at position 24. A separate C1 comparison matched every proposal, parent, branch flag and all 33 full target-logit rows across eight windows byte for byte.
* With the lead policy held fixed, the new execution path matched W9=1 byte for byte on all proposals and 35 full target rows. The comparison rotated slots across widths 4, 10, 8, 9 and 4 with forced partial acceptance and rollback.
* The plugin, CPU reference and **28 GPU test programs** linked. ELF inspection found zero spills and zero private scratch in the plugin and all **12,976** test kernel records including duplicates. GPU execution remains pending.
* All 28 delivery checks passed. The offline locked Rust build embeds the verified engine source ID. All 2,781 entries in `SHA256SUMS` verified.

The build plan targets `localhost/mistral5-nano-astra:wave9` and `localhost/mistral5-nano-astra:wave9-tests`. The plan was verified offline. Neither image was built, published or run. The rootless compiler containers had no GPU mappings, network or published ports. The shared Wave 8 ROCm toolchain and Rust compiler images were verified by manifest digest and image ID. `VERIFY_FEDORA.md` provides the reproducible controls and separate hardware acceptance checklist. Snapshots are in `docs/waves/WAVE_9_FINAL_SUMMARY.md` and `docs/waves/WAVE_9_ARCHITECTURE.md`.
