# Astra Wave 7 handoff

27 December 2026 · `wave7-astra` · base `47e2be430226` · MS-S1 Max, Radeon 8060S gfx1151, ROCm 10.2

**Wave 7 limits full C4 to eight target rows and reduces the native prompt tiles to 120–123 VGPRs.** The offline compiler reports no scratch or spills across 913 kernels. The checkpoint remains fully native. No GPU device, live server, production checkpoint or live benchmark was used. The production images were neither built nor deployed. The verified build plan names `localhost/mistral5-nano-astra:wave7` and `localhost/mistral5-nano-astra:wave7-tests`.

## Pourquoi

The 40 CUs share about 215 GiB/s of delivered LPDDR5X bandwidth. Astra W6 paid 63.4 ms for 11.51 rows and 2.07 useful tokens per sequence per pass. It accepted 520 of 977 proposals. Opus W6 paid 55.2 ms for 8.17 rows and 1.86 useful tokens. That is 14.9% more pass time for 11.3% more yield on Astra. Astra short C4 fell from 151.9 to 148.3 tokens/s and 100K C4 from 133.7 to 126.8. The brief’s 64-expert example explains why an extra row can be expensive. The loaded model has **512 experts, top 10 and 28 routed sublayers**. No unique-expert count is inferred from that example.

The Wave 5 profile cited in the brief measured 30.5% for experts, 26.2% for GDP tiles and 13.4% for dense tiles on 16K chunks. DSA grew from 382.0 to 749.3 ms between the first chunk and position 32K. Wave 6 reached 2,997.8 tokens/s at 25.6K, 2,894.2 at 51.2K and 2,803.8 / 2,811.2 at 100K. Wave 7 targets the resources those stages actually consume.

## Comment and Transférabilité

`NEMOCHONK_WAVE7` defaults to 255. Each control below is a decimal mask for a separate rebuild of the same source. The build argument, CMake definitions and image label agree. Mask 0 selects the Wave 6 algorithms. The exact earlier checkout remains available at the base commit. Paths are relative to `crucible/engine/model/nemochonk` unless otherwise indicated.

| Change and bottleneck | Implementation and determinism guard | Control | GB10 SM121a and RTX PRO 4000 SM120a |
|---|---|---:|---|
| C4 paid for rejected rows. Opus short C1 reached 63.3 / 71.9 / 75.3 against Astra’s 62.2 / 68.2 / 73.7. | `model.h::FixedC4`, `crucible/engine/ffi/nemochonk_sampling.h::SpecStats` and `batch_forward.h::ProposeBatch` cap each full C4 slot at one draft including lookup. Truncated windows never train C2/C3 credit. C1 keeps depth five and restores the 0.8 `PlanTree2` scale. Target verification, sampling and DFlash remain independent. | 254 | Price GB10 expert and fabric bytes per accepted token. Avoid padding short RTX streams to the widest graph. |
| Dense streams issue many narrow loads per pass. | `kernels/strand.h::RawOffset` and `kernels/native_decode.h::ReadStrip` group two BF16 or four MXFP8 strips in one 128-bit lane load. Preserve prefix words, escape codes, native subnormals, ascending K and masked stores. | 253 | Interleave for aligned warp loads on both targets. Compare GB10 DRAM traffic beyond cache and RTX registers per warp. |
| Extra draft writeback, an often empty wide W1 launch and serial W2 descriptors consume decode time. | `batch_forward.h` skips only terminal feedback. `native_fused.h::NativeUpdate` absorbs `kernels/batch_decode.h::DecodeQueue` for 5–8 rows. `kernels/sparse_decode.h::Direct` visits expert-grouped W2 descriptors from both ends, one group per output line. Fence only before scratch reuse. Preserve the route permutation, quartet order and fold. | 251 | Fuse compatible CTAs on GB10, respecting collective boundaries. Reduce launch and idle-block energy on RTX. |
| Long DSA paid for a query temporary and three normalization/pack grids. | `decode_forward.h` calls `native_fused.h::IndexNormPack` once. `ops.h::NormRow` preserves the 256-thread sum, bias epsilon, BF16 rounding and original MX packing. | 251 | Use the same producer/consumer fusion on both NVIDIA targets after matching the reduction and rounding tree. |
| Duplicate GDP encoding cost boot work and resident bytes. | `weights.h::PackNativePrefill` retains one native image for 128 matrices. `kernels/strand_expand.h::RestoreGdpPanels` restores Q/K/V/gate in one grid per layer for `native_prefill_forward.h`. The short fallback in `gpu_forward.h` retains the four-chain dot. Exact head storage is unchanged. | 127 vs 119 | Reuse the saved GB10 UMA for KV or resident layers. Compare RTX panel decode with host transfers. |
| 128 FP32 accumulators per lane limited GDP and dense occupancy. | `kernels/native_tile.h::TileProduct` keeps 256 × 128 coverage and 24 KiB LDS. Sixteen waves use 64 accumulators per lane, one K16 strip of lookahead and split B scheduling. Original K order, bounded stores and fused activation groups remain. | 239 | Retile `mma.sync` separately for each register file and shared-memory layout. Check RTX power as well as GB10 cache reuse. |
| Routed W1 scales had 128-byte row spacing. | `kernels/native_activation.h::Bytes` and `kernels/native_expert_pair.h::PairFirst` write four scale bytes per route per strip. `kernels/native_expert_sparse.h::SparseSecondKernel` reads a dword every four steps. The model’s fused clamped-square activation, zero skipping and ordered BF16 pairs stay intact. | 223 | Match producer stripes to warp loads on both targets without changing checkpoint precision. |
| Scoring, repeated block scans and scattered KV reads grow with context. | `kernels/dsa_select.h::CachedIndexScores` overlaps key reads with WMMA. `WindowOffsets` scans 144 wave totals once for 16K + 2K candidates. `kernels/native_gather.h::GatherRows` shares four scales from one owner. Preserve causal masking, stable ties, FP8 conversion and softmax order. | 191 | Use warp shuffle and stable block scans. Refit windows to GB10 UMA and RTX capacity. |
| Astra’s streamed vision took 1.86 s. Opus’s resident tower took 0.87 s at 75.66 GiB. | `weights.h::VisionStream` and `vision_gpu.h::GpuEncodeVisionImage` keep 14 layers in BF16 and stream 16 with validated descriptors and event-protected reuse. Clearing GDP sharing disables the prefix too. | 127 | Size the prefix against KV on GB10. Overlap explicit PCIe transfers and use a smaller prefix on RTX. |

The old GDP row image cost at least **2,010,644,480 bytes**. The resident vision prefix adds **1,526,841,344 bytes**. These two changes save at least **483,803,136 bytes (0.451 GiB)** in model allocations and leave 1,744,961,536 layer bytes to read per uncached image. This is a layout calculation. Allocator behavior, staging, cache state and the actual peak require measurement.

## Offline evidence

The compiler and CPU simulations ran in network-disabled rootless Podman with a digest-verified shared image, read-only source, private scratch, no GPU devices and no ports. The private audit records the inventory, image and container identities, mounts, effective port checks and targeted cleanup. `VERIFY_FEDORA.md` provides the repeatable checks.

| Check | Wave 7 evidence |
|---|---|
| Structure and source | 108 structural and 25 delivery checks passed. The build plan and 2,778 checksums verified. Engine source ID `d3ea1f58a9a04c9363435af4d8e6ad792b36c35f`. |
| Host | 20/20 CTests passed with no skips at both masks 255 and 0 under the original 120-second limit. A run during CPU contention timed out in the session test. Recorded PyTorch parity had maximum absolute error 5.96046 × 10⁻⁷. |
| Compiler | 913 gfx1151 plugin and drafter kernels, 0 SGPR/VGPR/folded spills, 0 private scratch. All 81 standalone decode variants at nine widths passed loop checks. Seven native tile variants use 120–123 VGPRs against 208–212 in W6. Aligned and bounded BF16 outputs cover 32,768 elements each. |
| CPU emulation | All 18 suites passed, covering 22 weight samples, 1–16-row decode, the new GDP stack, 5–8-row paired grids, both bias branches, routed scale strips, stable 100,003-key selection, paged gather and vision residency. The mask 0 control passed the eight affected suites, including the original 270-slice streaming layout. |
| DFlash regression | After six accepts, 1/6/16-row passes matched bit for bit in output, history, matrix, drafter KV and next draft. The GDP replay had zero output and state error. |
| Synthetic network | The nine-sublayer model passed 97 checked rows. Two reordered four-slot MTP passes each requested depth three and verified exactly eight rows after the cap. Mixed acceptance, rollback, 9/16-row DFlash and both draft trees passed. Short / long median KL was 0.00151 / 0.00113 nats against the 0.003 limit. Five of six first MTP tokens matched the reference. The synthetic 4-bit draft differed at position 24, within the existing three-of-six gate. |
| Offline link | The plugin, CPU reference and all 28 GPU test programs linked. Static ELF checks found the plugin export and gfx1151 bundles. The linked plugin’s 913 entries and 12,795 test entries including duplicates had zero private scratch and zero scalar or vector spills. No device executable was run. |
| Release binary | The pinned Rust 1.91 image built the server with Cargo’s locked, offline release profile and cached codec headers and archives mounted read-only. Static inspection confirmed the source ID and no dynamic codec dependencies. No server or HTTP harness was started. |

The scratch gate rejected a forced-occupancy tile and an early sparse W2 array implementation. The selected tile shortens prefetch distance and limits live operand fragments. W2 uses explicit four-word vectors. No spill exception or reduced kernel scope was introduced.

## Live gates still open

All figures in the middle column below are **Wave 6**, from the owner’s live comparison. Wave 7 requires a separate authorized device window.

| Metric | Wave 6 | Wave 7 goal |
|---|---:|---:|
| GPU suites and exact 262K prose / code PPL change | 11/11 and −0.044% / +0.116% | 11/11, preserve both, each ≤+0.15% |
| Readiness / peak UMA / vision | 20 s / 71.61 GiB / 1.86 s | ≤19 s / ≤71.5 GiB / ≤1.5 s |
| Cold PP at 6.5K / 25.6K / 51.2K | 2,901.3 / 2,997.8 / 2,894.2 | Track / ≥3,100 / ≥3,000 |
| 100K PP C1 / C4 and needles | 2,803.8 / 2,811.2 and 4/4 | ≥2,900 each and 4/4 |
| Short C1 prose / code / low | 62.2 / 68.2 / 73.7 | ≥65 / 76 / 80 |
| Short C4 aggregate / decode-only | 148.3 / 150.8 | ≥160 / ≥165 |
| 100K generation C1 / C4 | 72.18 / 126.8 | 72–76 / 142–148 |
| C4 rows and time per pass | 11.51 and 63.4 ms | 8 full rows and ≤50–51 ms |

**The latency goal alone cannot guarantee the throughput goal.** Eight verified rows at 51 ms allow at most 156.86 tokens/s. At the Opus yield of 1.86 tokens per stream, 50 ms gives 148.8 tokens/s. Reaching 160 / 165 at that yield requires ≤46.50 / 45.09 ms before overhead. The fixed depth is the conservative option explicitly allowed by the brief. Measure full-slot yield, elapsed time, acceptance and drain separately. The biggest uncertain costs are GDP expansion, extra LDS reads in the 16-wave tile and empty W2 blocks.

See `ARCHITECTURE.md` for the data layouts, barriers, evidence and controls. The Wave 7 snapshots are `docs/waves/WAVE_7_FINAL_SUMMARY.md` and `docs/waves/WAVE_7_ARCHITECTURE.md`. The corresponding Wave 6 originals were archived byte for byte from the base commit.
