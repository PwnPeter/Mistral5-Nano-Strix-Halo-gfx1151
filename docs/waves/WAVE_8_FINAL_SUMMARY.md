# Astra Wave 8 · Native Mistral 5 Nano 95B on Strix Halo

28 December 2026 · `wave8-astra` · W7 base `8393bbd312c4` · ROCm 10.2 · gfx1151

**Offline candidate.** Wave 8 restores the Wave 6 prompt tile, retains the Wave 7 decode kernels, and caps full C4 verification at eight real rows while letting high-acceptance streams borrow a second draft. The shipping configuration compiles to **916 Wave32 kernels with zero spills and zero private scratch**. The device performance and quality gates remain open.

## Why these changes

Astra W7 took **49.89–50.90 ms/pass** over 7.99 rows at 100K C4. It generated 135.95 aggregate / 140.32 summed tokens/s, but returned roughly 1.75 tokens per stream per pass. Opus W7 returned 1.86–1.92 at 8.08 rows. Its C1 result was 63.3 / 71.8 / 75.2 versus Astra’s 61.7 / 67.4 / 72.2. The read-only Opus comparison informed the request-local scheduler, on-demand tree and partial-panel review.

The prompt loss was broad. Cold 25.6K PP fell from 2,997.8 to 2,740.5 tokens/s and 100K C4 PP from 2,811.2 to 2,570.9 (**−8.5%**). The 16-wave, 120-VGPR `TileProduct` halved accumulator reuse and reduced prefetch distance. On the 40-CU 8060S, extra LDS and shared LPDDR5X traffic outweighed theoretical occupancy. The target still uses original BF16, prescribed MXFP8 values and native MXFP4 expert codes with lossless scales. Proposal formats do not replace target weights.

## Changes and independent controls

Use `NEMOCHONK_WAVE7=239` and `NEMOCHONK_WAVE8=255` by default. The control column clears a single Wave 8 bit unless explicitly marked W7. All masks retain the corrected tile. See [the architecture](ARCHITECTURE.md) for lane mappings, numerical order, memory accounting and the hardware-specific test plan.

| Area and control | Pourquoi | Comment and determinism guard | Transférabilité |
|---|---|---|---|
| WMMA · W7 revision vs its mask 239 | The 120-VGPR tile regressed prefill across lengths. | `kernels/native_tile.h::TileProduct` exactly matches `47e2be43`. Eight waves, 128 accumulators per lane, 24 KiB LDS, 208–212 VGPRs. ISA checks pin all seven shapes. W7 bit 16 is retired. | On GB10 SM121a and RTX PRO 4000 SM120a, measure tile reuse and issue distance before raising occupancy. |
| GDP · 251 | Re-expansion writes 3.375 GiB per full chunk. Permanent BF16 panels would exceed the 0.78 GiB margin. | `kernels/strand_expand.h::ExpandGdp<true>` uses a wave-private XOR transpose with 64-byte runs. Three workgroup barrier sites become one. `NativeRecurrent` reports `gdp_inputs_ms` separately for both restorers. | Use warp-local exchanges and measure sector traffic. Compare W7=111/103 to isolate the encoding change at equal vision residency. |
| Experts · 239 | The historical expert stage used 30.5% of prefill time. | `kernels/native_experts.h::WaveMixPanel` gives one token to each wave, retains ten ordered FMAs, the original RMS reduction tree and BF16 boundaries. One block barrier replaces 25 on eight real rows. | Retune register and shared-memory use per CUDA warp. Preserve route order and tie rounding. |
| Gather · 247 | Pitch 20 repeats LDS banks within 16 keys. | `kernels/native_gather.h::GatherRows` uses pitch 18, saves 1,024 LDS bytes and omits one redundant wait per nonterminal block. The preceding weight barrier releases the score plane. Check W7=191 separately for selection. | Recompute bank conflicts, page cost and scale dependencies for each device. |
| C4 · 254 | Uniform depth spends scarce expert bandwidth on repeated misses. | `engine/ffi/nemochonk_sampling.h::SpecStats::Recent` and `model.h::BalanceC4` use ten outcomes per phase, five-sample warmup, ≥80% recipients, <40% donors and a probe after three donations. Stable slot ties, real prefix lengths, teacher-forced donor KV and a hard eight-row guard protect rollback. | Charge GB10 collectives per rank and SM120a cold-expert transfers per active row. |
| C1 · 253 | Eager MTP computed unused siblings and continuations. | `batch_forward.h::DecodeBatch` lets `PlanTree2` request only needed ranks. The same 0.8 scale, position-keyed noise, primary feedback and path promotion apply. A compact host fetch per callback can cost time on long confident chains. | Compare skipped work with host synchronization. Use separate graph shapes only when justified. |
| Index keys · 223 | Four adjacent pairs can avoid about 422 MB of logical reads across eight layers at 100K. | `batch_attention.h::IndexRuns` and `kernels/dsa_index.h::index_scores` share K only at consecutive positions with the same mapping. Keep independent causal endpoints and signed 64-bit reductions. Draft shift stays separate. | Refit the 16K crossover using L2 misses and register pressure on each GPU. |
| Sparse dispatch · 127 | Routing and output preparation each cost an extra launch per DSA layer. | `decode_rows.h::PackIndexedRoute` runs disjoint cache and route blocks. `AttendBatch<PrepareMx>` converts after the original compensated merge. Up to 16 fewer launches per eligible pass. | On both NVIDIA targets, preserve a grid boundary before all-page reads. |
| Boot · 191 | The uploader serialized 2.82 GB of target expert scale processing. | `loader.h::Stream`, `weights.h::Weights` and `kernels/expert_scales.h::StageMatrix` prepare scales in the four existing reader slots. Upload, MTP overlays and slab allocation stay ordered. Oversized escapes leave raw bytes intact. | Throttle shared-memory traffic on GB10. Transfer compact scales from pinned slots on SM120a. |

The W7 `RawOffset` / `ReadStrip` vector layout, `NativeUpdate` with `DecodeQueue`, bidirectional `sparse_decode.h::Direct` W2 traversal, `IndexNormPack` and 14-resident / 16-streamed vision split remain in place. No additional persistent GPU buffer is required.

## Interpretation and release gates

At 48.5 ms, 1.90 tokens per stream implies an ideal 156.70 tokens/s across four streams. At 1.95 the figure is 160.82. Reaching 1.95 requires 95% of the four draft slots to survive on average. A mean above two is impossible within eight rows. Include the second MTP step, arrival, drain and client overhead in measurements.

| Gate | Historical W7 live evidence | Wave 8 requirement, unmeasured on device |
|---|---|---|
| Cold prefill 6.5K / 25.6K / 51.2K | 2,677.1 / 2,740.5 / 2,659.7 | ≥2,940 / 3,060–3,100 / ≥2,950 tokens/s |
| 100K C4 prefill and recall | 2,570.9 and 2/4, two length-capped replies | ≥2,880 tokens/s and 4/4 needles |
| Short C1 and C4 aggregate | 61.7 / 67.4 / 72.2 and 151.79 | ≥65 / 74 / 79 and 162–170 tokens/s |
| 100K C4 generation | 135.95 aggregate, 49.89–50.90 ms/pass | 148–158 tokens/s, 47.5–48.5 ms/pass |
| Quality and GPU tests | −0.044% / +0.116% exact PPL, 11/11 | Reproduce both deltas and 11/11, including DFlash 1/6/16 |
| Memory, readiness, vision | 65.22 → 70.72 GiB, 22 s, 1.19 s | ≤71.5 GiB, ≤20 s, ≤1.2 s, four 262K slots |

The GDP write volume corresponds to 15.7 ms at 215 GiB/s if all writes reach UMA. Both W6 and W7 write the same output panels. Only a profiled difference at matched chunk lengths can determine whether the additional cost exceeds 10 ms. The candidate retains a transient panel until that comparison is available.

## Offline validation

The compiler produced 842 backend plus 74 drafter kernel records. All use Wave32 with zero SGPR, VGPR and folded spills, zero private segment bytes and no scratch instructions. The 81 standalone decode specializations retain the barrier checks. The restored header compares byte for byte with Wave 6. The W7/W8 = 191/0 control emitted 915 records with the same zero spill and scratch results.

The default passed **82/82 host CTests** across the engine. Both the default and W8=0 control passed the 20 NemoChonk host CTests. The parity executable also passed with the recorded PyTorch fixture, with a maximum absolute difference of 5.96 × 10⁻⁷. The 108 structure checks and 26 delivery tests passed.

At 100,003 positions the paired scores matched every valid FP32 byte. Both W7=191 and the default passed the selector and paged-gather controls. Four synthetic matches survived at the correct positions, stronger future matches stayed masked until visible, and the gather had zero panel or partial differences and intact canaries. This tests index selection only. Natural-language needle recall is still open. The fused routing and prepared merge also matched the separate launches byte for byte. Additional nine- and sixteen-row expert passes matched the unfused oracle, including canaries.

All 18 CPU-translated kernel suites passed. This includes 13 BF16 and nine MXFP8 checkpoint samples, DFlash 1/6/16-row state and output bit equality, the 126/144 resident/streamed vision slices and the partial scan ring. The final plugin, CPU reference and 28 GPU test executables linked. Inspection of 12,821 GPU test kernel records, including duplicates, found zero scratch and spills. The locked Rust release linked with static codecs and the source identifier from the 2,779-entry checksum manifest.

The default and eager C1 control each passed 105 synthetic network rows and matched on every reported KL, proposal and tree outcome. Median KL was 0.00151 nats for short sequences and 0.00113 with the generated 2,100-position state. Both stayed below the 0.003 limit. A separate eight-pass replay matched token IDs, branch layouts and every FP32 target logit byte over 33 synthetic rows, including one forced empty-packet exit. These measurements do not establish full-checkpoint PPL.

In a four-CPU synthetic comparison, reading and encoding 12,288 scale matrices took 2.703 / 2.825 s serially and 1.245 / 1.219 s on the readers. The 11,520 compact images and 768 raw fallbacks matched the reference. This comparison excludes HIP uploads and full checkpoint startup.

Validation uses rootless, manifest-pinned Podman with `--pull=never`, no network, no device access, read-only source and private scratch. No live weights, server or production containers were used. [Verification instructions](VERIFY_FEDORA.md) separate offline checks from later device acceptance. The build plan targets `localhost/mistral5-nano-astra:wave8` and `localhost/mistral5-nano-astra:wave8-tests`. The Wave 8 images were neither built nor deployed.
