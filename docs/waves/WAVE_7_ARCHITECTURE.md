# Astra Wave 7 architecture on Strix Halo

27 December 2026 · MS-S1 Max · Radeon 8060S · gfx1151 · ROCm 10.2 · base `47e2be430226`

This is an offline design and validation record. Live rates come from the Wave 6 leaderboard. Stage timings come from the Wave 5 profile of 16,384-row chunks cited by the Wave 7 brief. No Wave 7 device time, peak allocation, PPL or device test result is inferred from assembly or simulation. Paths without a repository prefix are relative to `crucible/engine/model/nemochonk`.

## What stays native

The 16,384-row build accepts the native target. It keeps official MXFP4 expert codes and scales, MXFP8 values at the checkpoint scales, and the original BF16 bits for unscaled projections. `Weights::PackDraft` is confined to the MTP draft. The vocabulary screen can eliminate impossible winners, and the surviving target scores still use the exact head. Scoring and PPL use all 262,144 outputs. Wave 7 changes neither route width nor context capacity.

The planning brief calls its estimate the “64-expert law.” Its useful prediction is directional. More speculative rows can touch more distinct experts even when the target rejects the added draft. The actual `schema.h`, `kernels/decode.h` and checkpoint metadata specify **512 experts, top 10, 28 routed sublayers**. The projections are 768 → 4,096 → 768 with clamped squared ReLU. These facts rule out changing the gate to SiLU or imposing a 64-expert cap. Four slots and eight rows yield at most 80 routed entries per sublayer. Distinct IDs, active W2 pairs and cache misses depend on the prompt. No unique-expert counter was measured offline.

## Reproducing each comparison

`NEMOCHONK_WAVE7` is an eight-bit decimal build mask shared by host and HIP, including the translated kernels. The default is 255. `kernels/wave7.h` names the bits. `crucible/CMakeLists.txt` and `build_fedora.sh` validate the range. Docker passes it to the plugin and labels both output images. A different mask requires rebuilding the loader and kernels together. Never exchange packed buffers between builds. Mask 0 selects the Wave 6 algorithms in this source tree. The unmodified source at `47e2be430226` is the historical reference.

| Feature | Bit | Control mask against 255 | Scope |
|---|---:|---:|---|
| `budget` | 1 | 254 | C4 window and C1 tree thresholds |
| `vectors` | 2 | 253 | Sign and mantissa layout and reader |
| `dispatch` | 4 | 251 | Proposal feedback, W1, W2 and index normalization |
| `shared_gdp` | 8 | 247 | Sharing off also disables the resident vision prefix. Compare 127 with 119 to isolate GDP. |
| `tiles` | 16 | 239 | Native GDP, dense and stacked QKV products |
| `experts` | 32 | 223 | Activation scale producer and consumer |
| `attention` | 64 | 191 | Index scoring, stable selection and KV gather |
| `resident_vision` | 128 | 127 | Fully streamed tower with the shared GDP format |

Use `VERIFY_FEDORA.md` for the separate build and verification procedure. Each case below gives the bottleneck, the exact code change, the invariants and the portability constraints. GB10 SM121a has 48 SMs and a shared LPDDR5X budget of about 273 GB/s per node. The RTX PRO 4000 SM120a in the playbook has about 24 GiB of GDDR7, about 432 GB/s and a 60 W power budget. Neither supports a direct copy of an RDNA lane map, register budget or ISA intrinsic.

## 1. Scheduling MTP work

**Pourquoi.** On the 40-CU Strix Halo, target and draft share roughly 215 GiB/s of delivered UMA bandwidth. Wave 6 Astra grew to 11.51 rows and 63.4 ms per pass, with 520/977 accepted proposals and 2.07 tokens per sequence per pass. Opus measured 8.17 rows, 55.2 ms and 1.86 tokens. The extra 11.3% in yield cost 14.9% in time. Astra fell from 151.9 to 148.3 short C4 and from 133.7 to 126.8 at 100K. Opus also measured 63.3 / 71.9 / 75.3 short C1 versus Astra’s 62.2 / 68.2 / 73.7. Those comparisons motivate the settings. Other code differences prevent attributing the entire gap to thresholds.

**Comment.** Mask 254 disables the change. `model.h::FixedC4` and `crucible/engine/ffi/nemochonk_sampling.h::SpecStats::Plan` apply a one-draft maximum to four active native slots with 16 target rows. Prompt lookup also contributes at most one candidate. A slot can still use just its root. The planner marks bounded MTP work so `Record` never changes the C2/C3 history on these truncated samples. `Network::ProposeBatch` in `batch_forward.h` independently caps direct MTP requests before running draft kernels. Callers supplying explicit verification rows for replay retain their requested spans. No uncalibrated confidence estimate is used to buy a second C4 draft.

C1 still uses a depth-five tree. `PlanTree2` now uses the existing native scale 0.8 instead of 0.65 for its root, extension and alternate thresholds. Opus used 0.8 on C1 and `SlotDraftBar` on multi-stream work. Astra retains its own slot-local credit rules at C2/C3. `CRUCIBLE_TUNE_ROWS=0` is the separate legacy lead-based control. Exact selection, DFlash geometry, sample keys, prefix commit, rollback and stop limits remain independent. `test_session.cc` exercises 64 reordered C4 passes with hot and cold histories, vetoes and lookup. `native_model.cc` adds a reordered four-slot window containing accepted and rejected rows. Its `CheckC4` also restores the four slots from a snapshot with MTP history, publishes a fresh prior from four roots and requests depth three directly. Each of the next two passes must present two rows per slot and eight in total. The callback rejects every draft. Each replayed root must still match the reference and the other passes at that position.

For full C4 with one speculative token per stream, let `a` be the accepted fraction and `t` the pass time in milliseconds. Ideal decode throughput is `4000 × (1 + a) / t` before client overhead. At 1.86 tokens per stream a 50 ms pass gives 148.8 tokens/s. At the same yield, 160 and 165 require at most 46.50 and 45.09 ms. Even perfect acceptance gives only 156.86 at 51 ms. Record the actual yield alongside latency and separate arrival and drain from steady state.

**Transférabilité.** On GB10, price the expert union per rank plus any collective or cold-expert transfer. On RTX, pack valid rows before graph selection so short streams do not pay for padding, PCIe traffic or extra power. Refit the cost of a candidate on each machine.

## 2. Vector loads for native decode

**Pourquoi.** Returning to eight rows still leaves full dense weight streams to fetch per target pass. Wave 6 used separate 8-byte BF16 or 4-byte MXFP8 payload loads per lane and output. On gfx1151 the wave can fetch four aligned words per lane in one buffer instruction.

**Comment.** Mask 253 restores the old mapping. In `kernels/strand.h`, `RawOffset` interleaves two BF16 or four MXFP8 sign/mantissa strips for the same lane. Each group spans 32 lanes × 16 bytes. `kernels/native_decode.h::ReadStrip` uses `LoadB128`. `DecodeStrip` restores the original pairs before feeding each consumer. This reduces issue count for those loads without changing encoded size. The exponent stream, escape literals, subnormals, 128-word private wave ring in LDS and code table are unchanged. Each wave still owns the entire K dimension of a dot and folds at distances 16, 8, 4, 2, 1. Stores retain the real output and row masks, including the 9-row, 4-channel DSA regression. The standalone projection loop has no workgroup barrier.

**Transférabilité.** Both NVIDIA targets can interleave the same payload for aligned 16-byte warp loads and use ballots for refill. Measure GB10 with alternating buffers larger than cache, and compare RTX memory transactions and register occupancy under its power limit. The prefix code does not require a change of precision.

## 3. Fewer decode launches and shared-memory waits

**Pourquoi.** Opus’s 55.2 ms for roughly eight rows still exceeds the desired 50–51 ms. At these widths a grid can cost time even when no expert is popular enough to need its wide branch. The existing `NativeWideMx` already combines residual reads, normalization work and MX preparation. The remaining small grids and scratch handoffs provide specific opportunities.

**Comment.** Mask 251 controls the following four edits.

* `batch_forward.h::ProposeBatch` passes a null feedback pointer to `gpu::AdvanceProposal` on the last draft step. The winning token and lead are written first. Only the unused next token, position, anchor and KV cursor updates disappear. The prior target row and the single compact result fetch are preserved.
* `kernels/prefill.h::GroupRoutes<true>` already groups routed rows by expert, clears the middle of the descriptor buffer and puts spans above four at the far end. `native_fused.h::NativeUpdate` now incorporates the wide W1 range for specializations 5, 6 and 8, including seven real rows. Its extra Y extent is `ceil(slots / 32)`. `kernels/batch_decode.h::DecodeQueue` uses the original stride, permutation, X coordinate and eight-row dot. The output projection starts after both expert ranges. This eliminates the separate wide launch on eligible layers, even on an empty wide queue. Other widths keep their old split.
* `NativeShared` and `kernels/sparse_decode.h::Direct` give each physical descriptor an independent workgroup for each of three 256-output lines. Alternating the front and back indices starts popular experts early. Empty descriptors issue no weight reads. Eight rows yield 80 candidate descriptors instead of 20 workgroups scanning two queues per line. Each live group visits the original expert-grouped route list in quartets and uses the existing 128-byte column layout, cache hints, zero skipping and FP32 fold. A second barrier is needed only if the next quartet overwrites the same LDS. Each result still goes back to its original token and top-10 slot. Independent workgroups can finish in any order.
* On the long-context branch of `decode_forward.h::NativeDecodeAttention`, `gpu::IndexNormPack` combines two normalizations and query packing into one grid of `2 × m` blocks. `ops.h::NormRow` uses the original 256-thread sum tree, bias-dependent epsilon, BF16 rounding and weight FMA. Key normalization is in place. The query goes through `InputBits` and `StoreDecodeBits` directly. This removes two launches and the FP32 query temporary round trip per eligible attention layer. Routing reads independent buffers. Short-prefix attention keeps its fused path.

`test_native_fused.hip` compares both projections and their neighboring experts against the separate grids at 1, 3, 5, 6, 7, 8, 9 and 16 rows. Both bias branches are checked byte for byte. The full eight-row update uses 144 VGPRs for each mixer width. The combined W2 and shared W1 still use 169 VGPRs and 64 KiB LDS. The direct grid trades more empty blocks for shorter serial queues. This needs a device comparison at both concentrated and dispersed routing distributions.

**Transférabilité.** On GB10, retain whole CTA ownership of a line, and account for any tensor-parallel synchronization before merging queues. On RTX, saving launches and the FP32 buffer round trip may protect boost clocks. Both targets must preserve the wave reduction order or validate against a new oracle. Graph capture remains outside this implementation because the slot set, prefix length and replay buffers are dynamic.

## 4. One GDP weight image for prefill and decode

**Pourquoi.** Wave 6 booted in 20 s and peaked at 71.61 GiB. Four BF16 input projections per GDP layer had both a row-addressable Huffman image and a complete strand image. The prompt path consumed contiguous panels, so those 128 matrices did not need a second resident encoding.

**Comment.** Compare 127 against 119 with all vision layers streamed. `weights.h::Weights::PackNativePrefill` skips only the second encoding for unscaled, native, 3,072-wide GDP Q, K, V and output gate. `WeightPlan::GdpLayer` validates the surviving views. The vocabulary head, decay and beta, output projection, indexer and scaled DSA projections retain their existing formats. The exact loader is independent. A missing view or wrong shape is an error.

`kernels/strand_expand.h::RestoreGdpPanels` takes four views of 3,072 / 9,216 / 4,608 / 1,536 rows. `ExpandGdp<true>` selects the matrix uniformly per workgroup. Each of eight waves decodes four outputs. A 32 × 32 array of 16-byte vectors in LDS transposes each strip with XOR addressing. A barrier publishes it and another protects reuse. The block number is local for reading starts and global for writing 128-row panels. `native_prefill_forward.h::NativeRecurrent` restores all four in a single launch, saving three per GDP layer or 96 per full chunk. The existing `expand_huff` timer includes this restoration.

For fallback spans of up to eight rows, `gpu_forward.h::ProjectLossless` uses `RestoreGdpRow` and the existing four-chain `DenseDecode` on temporary storage. This preserves the row-Huffman projection arithmetic. `test_native_decode.hip` checks 4 independent codebooks, 7 panels, flat order, guard words and 1/3/6/8-row FP32 dots. The normal 1–32-token prompt path continues to use the Wave 6 strand dispatch. Restoring panels costs extra decode work compared with the old row reader. Measure both the restoration bucket and total PP.

**Transférabilité.** GB10 can spend recovered UMA on KV or resident layers and translate the panel layout to warp-level tiled operands. On RTX the same saving may eliminate transfers from host memory. Measure the expansion cost against the transfer cost and preserve an addressable exact head on both.

## 5. Prompt WMMA tiles

**Pourquoi.** The 16K profile assigned 26.2% to `tile_gdp` and 13.4% to `tile_dense`. Wave 6 was already at 2,997.8 tokens/s at 25.6K and 2,894.2 at 51.2K. Its 256 × 128 output rectangle held 128 FP32 accumulators per lane and used 208–212 VGPRs. The register file limited how much work could overlap a memory stall.

**Comment.** Mask 239 restores the eight-wave launch. `kernels/native_tile.h::TileProduct` now uses 16 Wave32 waves, 512 threads, the same 24 KiB LDS and the same 8 × 8 workgroup clustering. One wave owns a 32 × 64 output tile. Four wave pairs load each of the two input panels. The first eight waves also load the shared weight panel. Each lane maintains 2 × 4 fragments of eight FP32 sums, or 64 accumulators. It fetches one K16 strip ahead, publishes alternating halves of LDS, reuses two A fragments across four B fragments and splits compiler scheduling after the second B fragment. The scheduling hint adds no workgroup rendezvous. Refills use 128-bit buffer loads and LDS reads.

The dot order for every output stays K-major. Each linear lane writes four adjacent outputs. Both bounded and aligned BF16 versions issue 16 vector stores per lane, giving `512 × 16 × 4 = 32,768` outputs, the same coverage as `256 × 32 × 4` previously. The activated path keeps its half-wave MX group. Missing upper panels use a zero-length descriptor, and partial stores remain row-guarded. The smaller inherited g64 tail path is separate from this tile family. The 512-thread schedule increases LDS reads per result and requires live timing. A forced occupancy experiment caused scratch traffic and was discarded.

**Transférabilité.** Preserve the reuse rectangle and vary the warp tile independently on both Blackwell targets. Use their `mma.sync` shapes and shared-memory bank layouts. On GB10 validate reuse with working sets beyond L2. On RTX also compare power and useful work per watt. ROCm register counts do not supply a CUDA launch bound.

## 6. W1 producer and sparse W2 consumer

**Pourquoi.** Expert work took 1,603.6 ms, 30.5% of the cited 16K profile. The existing first projection already fuses the model’s clamped-square activation and group rounding. Its output uses byte codes and one scale per 32 inputs. Scales from neighboring routes used to be spaced 128 bytes apart.

**Comment.** Mask 223 controls both ends of this private format. In `kernels/native_activation.h::Bytes`, scale byte `(row, group)` moves to `((group / 4) × slots + row) × 4 + group % 4`. `kernels/native_expert_pair.h::PairFirst` positions the output of one 128-column block at the four-byte strip. Both normal and subnormal `StoreGroup` branches use the reduced pitch. The W1 activation code bytes remain unchanged.

`kernels/native_expert_sparse.h::SparseSecondKernel` reads one aligned 32-bit scale word every four steps per row, replacing two 16-bit reads. Code reads still cover two steps. The two independent four-word vectors stay in registers. A preliminary array version touched 20 bytes of private memory in each W2 variant and was rejected. The consumer keeps the same 64 KiB ping-pong weight stage, stable increasing pair order, two weights per live pair, zero masks and MXFP4 escape path. Scale bytes have the original values and the scratch footprint is unchanged. The emulated epilogue covers small, zero and normal peaks, padding sentinels, and plans of 200 and 380 routes.

**Transférabilité.** Match a producer stripe to the next kernel’s vector width on GB10 and RTX. Keep that intermediate independent of the checkpoint layout. Check that the selected CUDA code preserves any required subnormals, scale rounding and accumulation order before comparing block-scaled MMA with the sparse path.

## 7. Long-context DSA

**Pourquoi.** The attention stage in the supplied profile grew from 382.0 ms near position zero to 574.9 ms at 16K and 749.3 ms at 32K. At 100K the score windows recur and the gather walks selected, potentially paged KV rows. Wave 6 reached 2,803.8 and 2,811.2 tokens/s at 100K and retrieved all four needles. Correct tie handling is a prerequisite for comparing these rates.

**Comment.** Mask 191 restores all three original mechanisms.

1. `kernels/dsa_select.h::CachedIndexScores` still covers 16 queries by 256 keys. It now fetches the next pair of key fragments before issuing the eight independent FP16 WMMAs for the current K16 slice. The last iteration issues no successor load. The final partial key panel clamps its neighbor. Causal visibility and the order of the four head terms stay fixed.
2. `RegisterMerge` still holds a 16,384-key window plus up to 2,048 older winners in registers. `WindowOffsets` computes the lane prefix of four candidates in each of 18 stripes, publishes the 144 wave totals and runs one 256-thread exclusive scan over those totals. Each wave adds its base to the local prefix. The old scatter used up to 18 workgroup scans, each with two barriers. The new scatter uses four barriers, including the two inside the single scan. Radix cutoff passes are unchanged. Strict winners occupy the low 16 bits and ties the high 16. Even 18,432 equal keys fit, so the two counts cannot carry into each other. Inherited IDs precede new positions, the quota for ties is consumed in increasing ID order, and the final buffer selection stays unchanged. This costs 576 extra LDS bytes and increases register use from 108 to 127.
3. `kernels/native_gather.h::GatherRows` assigns the 16 low lanes of each wave to 16 selected rows. Each owner reads the four contiguous K/V scales while resolving the row. The key pair is shared with the upper half through `permlanex16` in `KeyBytes::LoadScale`. Pointers and value scales keep their double-buffered LDS slots. The pointer mask still gives a missing row a score of negative infinity. FP8 expansion, online softmax, the order of FP16 products, split numerators and the handling of zero values are unchanged. Peak LDS stays 32,192 bytes.

`test_native_select.hip` checks score bounds, causal rows, 9- and 16-query cases, 512-query panels, equal keys, nonfinite values and the 100,003-key case. `test_native_gather.hip` checks partials, panels and canaries with contiguous and paged storage. Device ordering and the full needle task remain independent gates.

**Transférabilité.** The hierarchical stable scan maps to warp shuffles and shared-memory block scans on GB10 and RTX. Keep the 16-bit bound tied to the actual window size. Warp shuffle can replace the half-wave broadcast. Size the window against the per-node GB10 memory budget and the much smaller RTX cache and VRAM budget. Preserve the visibility mask when testing asynchronous loads.

## 8. Vision, boot and allocation accounting

**Pourquoi.** Astra W6 measured 1.86 s for vision, 71.61 GiB peak UMA and 20 s boot. Opus’s fully resident tower measured 0.87 s alongside 75.66 GiB and 23 s boot. Those are different engines. Their gap motivates partial residency but does not establish a per-layer latency.

**Comment.** Mask 127 streams all layers. With both `shared_gdp` and `resident_vision` enabled, `weights.h::VisionStream::Streamed` and `WeightPlan` retain the original BF16 slices of layers 0–13 in the native 16K build. `vision_gpu.h::GpuEncodeVisionImage` uses these pointers without issuing reads or retiring pipeline events. Layers 14–29 retain the validated file descriptors, mapped attention/MLP regions, bounded positional reads and event-before-reuse protocol. The existing text scratch and synchronous fallback remain available. Exact, standalone and smaller builds retain their original residency rules. The 16K workspace remains 3,245,597,312 bytes.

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

The saved GDP encoding work can reduce startup cost. Loading the prefix adds checkpoint reads at boot. The allocation difference does not predict the high-water mark. Measure cold and warm starts, idle residency, first image, repeat image, text after image and the 100K four-stream peak separately.

**Transférabilité.** Budget the prefix against KV, other resident models and any expert cache on GB10. On RTX, use a smaller prefix or stream everything when VRAM is scarce. Double buffering across PCIe needs explicit transfer completion and safe arena lifetimes. Direct CPU mappings on UMA do not imply cheap discrete-GPU reads.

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

The Wave 6 sample extrapolation for the current strand geometry was 3,966.4 MB of fixed projections plus a 429.0 MB head screen. The new sign and mantissa permutation changes load width without changing these bytes. The following older 16-row layout estimate uses 240 GB/s, excludes expert, KV, activation and cache traffic, and is retained for the shape-based checks in `tests/check_delivery.py`. Neither estimate measures DRAM traffic or pass latency.

| Fixed traffic of a pass | Historical packs | Huffman rows | 16-row strands | Extra time over packs |
|---|---:|---:|---:|---:|
| GDP projections (1.97 G weights) | 1,151.6 MB | 2,755.0 MB | 2,650.8 MB | 6.2 ms |
| Router, routed down and up | 181.7 MB | 247.4 MB | 238.6 MB | 0.2 ms |
| DSA projections and index keys | 190.1 MB | 238.1 MB | 195.4 MB | 0.0 ms |
| Shared FFN | 484.4 MB | 726.7 MB | 613.9 MB | 0.5 ms |
| Dense FFN | 207.6 MB | 311.4 MB | 258.6 MB | 0.2 ms |
| Q4 screen of the head | 429.0 MB | 429.0 MB | 429.0 MB | 0 |
| **Sum** | **2,644.5 MB** | **4,707.6 MB** | **4,386.3 MB** | **7.3 ms** |

## Acceptance boundaries and retained paths

`tests/isa/check.py` examines the complete plugin and drafter, including cold specializations. Both masks 255 and 0 produced 913 Wave32 kernels, with zero private segments, scalar spills, vector spills, folded spills and scratch loads/stores. The unmodified Wave 6 baseline had 910 kernels. The three additions are the two GDP restoration outputs and the index normalization grid. All 81 standalone decode variants retain their loop checks. These are compiler results for ROCm 10.2. They do not measure throughput.

After linking, `tests/isa/linked.py` reads each `.hip_fatbin` section without loading it. It checks the AMDGPU metadata note count against the number of embedded gfx1151 code objects and the declared kernel array lengths against the scratch, spill and wave-size fields. This covers the 913 plugin entries and 12,795 entries across 28 GPU tests. Test programs reuse specializations, so their count includes duplicates. Missing metadata, a private segment, either kind of register spill or an unexpected wave width fails this check. The delivery tests exercise corrupted and truncated notes.

| Compiler observation | Wave 6 | Wave 7 |
|---|---:|---:|
| Native tile VGPR range, seven variants | 208–212 | 120–123 |
| Native tile LDS and wave count | 24 KiB and 8 | 24 KiB and 16 |
| Static BF16 tile stores per lane | 32 × 64 bits | 16 × 64 bits |
| `Inputs<8, false>` buffer loads, 128-bit / 64-bit instruction sites | 8 / 27 | 10 / 23 |
| `NativeUpdate<8>` VGPRs at K = 1,536 and 4,096 | 144 / 144 | 144 / 144 |
| Sparse W2 VGPRs, 32-wave / 16-wave kernels | 167 / 173 | 167 / 173 |
| Cached scorer / stable merge VGPRs | 116 / 108 | 116 / 127 |
| Gather VGPRs / LDS bytes | 213 / 32,192 | 215 / 32,192 |

Static instruction counts include branches and do not equal memory transactions. A smaller register count may improve occupancy, while more waves can increase LDS demand. Sweep the feature controls against the same cold prompts and seeds. In particular, isolate GDP restoration cost before interpreting the tile result. The full device suite, PPL, needles, live throughput, elapsed initialization, peak memory and image time remain acceptance gates.

The Wave 6 short-prompt limit, 16+4 prompt capture, per-slot GDP history and DFlash commit semantics are unchanged. Cache state still uses `native-w6` because its persisted representations and reductions are unchanged. Use empty caches for first comparisons. A bit mismatch in the 1/6/16-row DFlash test, a changed next draft or any rollback discrepancy blocks performance conclusions. See `FINAL_SUMMARY.md` for the run record and `VERIFY_FEDORA.md` for verification steps.
