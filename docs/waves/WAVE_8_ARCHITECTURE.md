# Astra Wave 8 architecture on Strix Halo

28 December 2026 · MS-S1 Max · Radeon 8060S · gfx1151 · ROCm 10.2 · base `8393bbd312c4`

Wave 8 is an offline candidate. Live figures below are historical measurements from the Wave 7 leaderboard. Emulation checks values, while assembly and linked-object inspection check the compiler output. None measures GPU latency or end-to-end accuracy. Model paths below are relative to `crucible/engine/model/nemochonk`.

## Native target and hardware limits

The default build uses 16,384-row prefill chunks and four 262,144-token slots. Target BF16 projections retain their source bits. Scaled matrices use the prescribed E4M3 values at the original power-of-two scales. Experts retain the checkpoint MXFP4 nibbles and losslessly encoded UE8M0 scales. Draft-only formats stay in the proposal path. The head screen bounds candidates, surviving target logits use the original head, and full scoring covers the 262,144-entry vocabulary. The loader rejects a lossy target trunk.

On 40 Wave32 CUs, the 8060S shares LPDDR5X-8000 with the CPU. About 215 GiB/s is a useful sustained reference. Cache hits, coalescing and overlap determine how much of a logical byte count reaches UMA. The checkpoint has **512 experts, top 10, 28 routed sublayers**, 768 → 4,096 → 768 with clamped squared ReLU. Eight rows can generate 80 routes per sublayer. Distinct expert IDs and active W2 columns depend on the prompt. Pricing a rejected row in terms of the extra expert weights it touches is more useful than assuming a fixed number of unique experts.

The W7 decode path took **49.89–50.90 ms/pass** over 7.99 rows at 100K C4. Its 135.95 aggregate and 140.32 summed generation rates used 65.22 GiB at readiness and 70.72 GiB at peak. These results motivate keeping the existing decode geometry and spending the speculative budget differently. The prompt path lost **8.5%** at 100K when the tile fell to 120 VGPRs.

## Reproducing the comparisons

`kernels/wave7.h` defines two independent compile-time masks. Set them in `build_fedora.sh` or `tests/offline_fedora.sh`. CMake passes both to host code and HIP compilation. The Dockerfile labels both images. Use separate build directories and compare one change at a time.

| Optimization | Enabled bit in `NEMOCHONK_WAVE8` | Control with that bit clear |
|---|---:|---:|
| Redistribute four draft rows | 1 | 254 |
| Request C1 proposals on demand | 2 | 253 |
| Wave-local GDP restoration | 4 | 251 |
| Gather score pitch and barrier | 8 | 247 |
| Per-wave expert epilogue | 16 | 239 |
| Pair long target index reads | 32 | 223 |
| Encode target scales on readers | 64 | 191 |
| Combine indexed packing, routing and merge conversion | 128 | 127 |

Default `NEMOCHONK_WAVE7=239` keeps bits 1, 2, 4, 8, 32, 64 and 128 by value. Default `NEMOCHONK_WAVE8=255` enables all eight changes. W8 mask 0 retains the tile correction and W7 algorithms. W7 bit value 16 has been retired for every mask. For the requested **W7** DSA control use `NEMOCHONK_WAVE7=191` with W8 held constant. It is equivalent to W7 mask 175 because the old tile bit has no effect. W8 mask 191 instead controls loading. Use W7/W8 = 0/0 for the older algorithms. The actual 120-VGPR binary comes from the archived W7 revision only.

## 1. Restore WMMA reuse on prefill

**Pourquoi.** Wave 6 → 7 cold PP was 2,901.3 → 2,677.1 at 6.5K, 2,997.8 → 2,740.5 at 25.6K, 2,894.2 → 2,659.7 at 51.2K and 2,811.2 → 2,570.9 at 100K C4. A nearly length-independent fractional loss points at work repeated per prompt row. The 16-wave tile halved the accumulators per lane and shortened the prefetch distance. Its apparent occupancy gain cost operand reuse. The leaderboard attributes this to more LDS and UMA reloads. No hardware counters were sampled in Wave 8.

**Comment.** `kernels/native_tile.h` is byte-identical to `47e2be43`. `TileProduct` again covers 256 × 128 outputs with 256 threads, eight waves, 128 FP32 accumulator values per lane, 24 KiB LDS and the W6 prefetch schedule. The seven compiled variants use 208–212 VGPRs. The aligned and bounded BF16 outputs each issue 32 vector stores per thread. `tests/isa/check.py` checks the 32 BF16 WMMA instructions, LDS, vector loads, stores and VGPR interval. No build flag can accidentally restore the smaller tile. For the historical A/B, use the W7 snapshot and its W7 mask 239 control. The compact GDP scan tail, partial DSA panel, activation row bounds and padding rules remain intact. Opus’s `CRUCIBLE_NEMO_PARTIAL_PANELS` was inspected as a reference. Astra already handles these tails at the producer.

**Transférabilité.** On GB10 SM121a, choose tensor-core tile and pipeline depth by reuse and achieved bandwidth at each prompt shape. On RTX PRO 4000 SM120a, retune at the board power limit and include partially filled tiles. Neither architecture should inherit an AMD VGPR threshold.

## 2. Restore GDP inputs without another resident image

**Pourquoi.** The full panel branch calls `RestoreGdpPanels` once per GDP layer before `TileProduct`. Each call launches 576 blocks, one per 32 channels. One layer writes 18,432 × 3,072 × 2 = 113,246,208 BF16 panel bytes. Thirty-two layers write 3,623,878,656 bytes (3.375 GiB) per full prompt chunk. That volume alone corresponds to 15.7 ms at 215 GiB/s if it crosses UMA. It excludes encoded reads, cache effects and overlap. The W6 Huffman path also wrote those panels. The difference between restorers is the relevant cost for a 10 ms regression gate. Adding all expanded panels to the W7 resident set would exceed the 0.78 GiB headroom to 71.5 GiB.

**Comment.** `NativeRecurrent` in `native_prefill_forward.h` times only the input stack with `gdp_inputs_ms`, also counted once in `trunk_pack.h::NativePrefillProfile::Total`. `CRUCIBLE_PROFILE=1` enables existing HIP event timing. Normal passes add no events or synchronization. `kernels/strand_expand.h::ExpandGdp<true>` now transposes four channels × 32 columns in each wave’s own LDS. For channel c and plane p, the slot is `p ^ (2*c)`. Four lanes store four adjacent 16-byte vectors into each 64-byte run. `kernels/panel.h::WaveSync` orders only wave-private exchanges. The table still uses a full-block barrier. Static workgroup barrier sites fall from three to one at constant 24 KiB LDS and 121 VGPRs. The non-panel destination, raw literals, grouping, and BF16 words are unchanged.

W8=251 measures the old transpose. To isolate the encoding source, compare W7=111 against W7=103 at fixed W8, with both vision prefixes disabled. Compare `gdp_inputs_ms` for equal full chunks and tails separately, then repeat unprofiled. The single transient panel remains the default. Neither the absolute HIP time nor a greater-than-10-ms difference has been established offline.

**Transférabilité.** GB10 can partition exchanges by warp and reuse one decode image within its shared LPDDR5X budget. On SM120a, test sector utilization against the saved block waits and budget temporary storage against the KV cache. Use the CUDA warp synchronization contract on either GPU.

## 3. Expert mix, normalization and panel write

**Pourquoi.** Expert processing represented 30.5% of the historical 16K prompt profile. W1 already combines the clamp, square and W2 input preparation. The W2 epilogue serialized eight tokens through one 256-thread group, with three workgroup synchronizations per full row and a final transpose barrier.

**Comment.** W8=239 restores the prior epilogue. In `kernels/native_experts.h`, `PrefillMixNormPanelKernel` calls `WaveMixPanel`. Eight waves own eight different tokens. Each lane loads three vectors of eight BF16 values per route and accumulates the ten routes in their original FMA order. A wave-private LDS union first maps through `w2::Row` and stores the rounded mix. Each physical lane then computes eight virtual lane contributions to reproduce the original 256-thread RMS tree. The three squares, shuffle distances 16/8/4/2/1, serial sum of eight wave totals, epsilon, reciprocal, BF16 rounding and learned gain retain their original order. After the last wave-local read, the same storage holds BF16 outputs. One workgroup barrier precedes the coalesced panel store. Missing rows produce zero without reading a missing token.

The compiler trades 48 → 121 VGPRs and 15,520 → 24,704 LDS bytes for vector reads and the reduction from 25 dynamic workgroup barriers to one on a complete block. The test compares exceptional values, tie rounding, signed zero, non-finite inputs, actual routes and tail canaries. Only a live expert-stage comparison can resolve the occupancy tradeoff.

**Transférabilité.** GB10 and SM120a both benefit from preserving per-token route order while reducing synchronization. Measure the extra registers and shared memory against active warps. Derive a warp-local reduction from the reference tree before changing lane ownership.

## 4. Long-prompt DSA gather and selection

**Pourquoi.** The gather processes 128 keys per block. In `ScoreRows` and `Softmax` a half-wave accesses 16 keys at a fixed head and its partner accesses the adjacent head. With 32 four-byte banks, pitch 20 repeated every eight keys. A pitch of 18 produces 16 distinct even offsets, and the adjacent head takes the odd banks.

**Comment.** W8=247 restores pitch 20 and the last barrier. `kernels/native_gather.h::GatherRows` now uses 31,168 LDS bytes in place of 32,192. The barrier following `StageWeights` releases the score array and the old pointer and scale plane. The next score writes that array and publishes to the opposite plane while slower waves still consume the previous weights. The next score barrier precedes any write to rescale, weight, peak or down. This removes one wait from each nonterminal iteration. Causal visibility, scale order, split assignment and WMMA math remain the same.

`test_native_select.hip` compares cached and full FP16 panel score words, retained and streamed windows, and selected IDs through 100,003 positions. It exercises ties, non-finite scores, short final windows and the 32K boundary. A separate deterministic case plants four E4M3 matches at IDs 16,383, 32,768, 65,535 and 98,304. Each query also matches a stronger key one token in its future. The first batch must include only the earlier match and the 2,047 earliest tied IDs. On the second batch the later match becomes legal and displaces exactly one tie. The test checks this analytic set before comparing ordered results across implementations. `test_native_gather.hip` now allocates every required 65,536-position segment and checks four paged queries at 100,003 positions, including tails and guards. These cases isolate `CachedIndexScores`, `WindowOffsets` and `GatherRows` from response generation. The W7 recall result was 2/4 with two length-capped replies. A 4/4 live needle result remains mandatory.

**Transférabilité.** Map each warp’s addresses to the actual CUDA bank and multicast rules, including partial tiles. GB10 needs a separate cache budget for long-context pages. On SM120a, preserve source residency and profile gather traffic at the PCIe boundary before increasing the score window.

## 5. Redistribute a fixed C4 budget

**Pourquoi.** W7 used almost exactly eight rows at 49.89–50.90 ms/pass but returned about 1.75 tokens per sequence per pass. Opus W7 achieved 1.86–1.92 at 8.08 rows and 54.50–55.84 ms. Its `SlotDraftBar` varies a lead threshold with a slot-local acceptance estimate. Wave 8 applies slot-local evidence before any MTP work, since a threshold after drafting cannot recover the spent compute.

**Comment.** W8=254 fixes every eligible slot at one draft. `engine/ffi/nemochonk_sampling.h::SpecStats::Recent` keeps ten binary outcomes per request and generation phase. One committed proposal contributes one hit. Each paid but uncommitted suffix row contributes a miss. A root is never a hit. Fewer than five samples, a new request or three consecutive root-only donations produce a neutral 50% rate. The next eligible turn probes again. Recording works even when reporting is disabled. Neither phase changes the C2/C3 credit balance.

1. `SpecStats::Plan` observes the existing request, stop, checkpoint, lookup and capacity bounds. At four active slots with a 16-row native pass, it exposes at most two drafts only for a rate ≥80%. A lookup can consume one row and cannot receive another. Direct requests with no history remain neutral.
2. `model.h::BalanceC4` starts every eligible slot at one draft. A free row from a shortened or AR slot goes to the hottest eligible recipient first. Otherwise a donor must have a rate strictly below 40%. Rank by descending rate then ascending stable slot ID. Take donors from the opposite end of the same ordering. A recipient can buy one extra row. With no valid pair, leave the original budget in place.
3. `batch_forward.h::Network::DecodeBatch` prices a private four-row request copy. `ProposeBatch` sorts depth two before depth one, so only a live prefix executes the second draft step. Root-only donors skip both. Verification appends only real rows, preserving the caller’s slot order. Each GDP interval, KV position, race and result offset uses its real length. A runtime assertion rejects any total above eight. `TeachBatch` uses the adjusted depths to write a donor’s missing root KV even after rejection. `CommitBatch` publishes only the accepted prefix.
4. The cap applies to native multi-slot MTP and explicit lookup batches, including direct callers. `CRUCIBLE_TUNE_ROWS=0` disables learning and lazy C1 while retaining the W7 physical C4 cap. Exact mode and DFlash keep their own geometry. C2/C3 retain the existing adaptive planner. There is no ninth-row exception.

`test_session.cc` enumerates 331,776 combinations of requested depths and boundary rates and compares reversed order. It also checks 64 rotating batches, donor probes, thresholds, phase isolation and lookup. `native_model.cc::CheckC4` verifies the next roots after reordered fixed, 3/1/3/1 and mixed lookup windows with rejected tails. A 3/1/2/2 verification pass with no lookups uses eight rows and sends only three, then one, to MTP. The 64-pass test alternates two always-accepting slots with two always-rejecting ones. Five warmup passes, 45 donation passes and 14 probe passes use 512 verification rows. Their imposed outcomes yield 218 accepted drafts versus 128 at fixed depth one. This is a deterministic stress case, with no production yield implied.

For full C4 with four draft slots, ideal summed generation is `4000 × (1 + accepted_drafts/4) / pass_ms` before arrival, drain or client cost. At 48.5 ms, yields 1.80, 1.90 and 1.95 imply 148.45, 156.70 and 160.82 tokens/s. A yield of 1.95 requires 95% of the four drafts to survive on average. Two is the absolute mean ceiling under the eight-row cap. Record the frequency and cost of second-step MTP, the accepted prefix histogram, and elapsed time as well as mean rows.

**Transférabilité.** On GB10, price the added route union and any tensor-parallel synchronization per rank. On SM120a, avoid padding a packet to the deepest request and measure cold-expert movement over PCIe. The 40/80 thresholds and the number of draft rows require new traces on both.

## 6. C1 tree generation

**Pourquoi.** W7 short C1 generated 61.7 / 67.4 / 72.2 tokens/s versus Opus at 63.3 / 71.8 / 75.2. The previous schedule evaluated the requested spine and both step-one siblings before the planner knew whether a branch could survive.

**Comment.** W8=253 restores eager scheduling. `batch_forward.h::DecodeBatch` supplies on-demand callbacks to `tree.h::PlanTree2` for a native C1 tree. The scale remains 0.8. The root can end the draft, a single continuation uses one row, and only a requested second branch launches siblings. `gpu::RankProposal` still ranks device packets with the original race, position and step. `DraftChain::next` supplies device token IDs. Step one writes the primary feedback to the first workspace row in both cases. Step two consumes that row. Fork state is cleared on success and exceptions. The existing tree mask, path promotion, anchor and rollback code consume the resulting window unchanged.

The trade is one blocking 16-byte `DraftPair` fetch per single callback or a compact chain for the pair, against one final chain fetch previously. Long confident continuations can lose time to those synchronizations. Compare actual draft rows and C1 latency for each workload. Exact and non-tree paths are unaffected.

In the nine-sublayer CPU translation, W8=255 and W8=253 each passed 105 network rows. Every reported KL value, first proposal, window width and tree result matched between schedules. All six standard MTP windows used six rows. Five first proposals agreed with the independent reference under each schedule. A proposal mismatch does not change the target verifier.

The separate `tests/emu/c1_compare.cc` replay compares every input token, parent, branch flag and all FP32 target logits in the shortened vocabulary. Eight passes had widths 6, 6, 1, 3, 3, 6, 2, 6. The two builds produced identical bytes across 33 rows. One synthetic draw deliberately filters out every candidate to force the empty-packet exit. Greedy and noisy draws cover the other widths. The test rejects each speculative suffix and checks the next root. It measures correctness only.

**Transférabilité.** GB10 can use the callback decision to select a small graph for each real batch size. SM120a should compare one compact result transfer per branch with wasted draft passes at its measured PCIe latency. Keep the keyed ranking and tree positions stable when changing the launch policy.

## 7. Reuse paged index keys across adjacent verification rows

**Pourquoi.** A `DsaIndexPage` holds 64 × 128 E4M3 bytes and 64 FP32 scales. Eight independent 100K queries over eight DSA layers request 844.8 MB of logical key and scale data. Four pairs need approximately 422.4 MB, equivalent to 1.83 ms of transport saved at 215 GiB/s if every eliminated read missed cache. A 3/1/2/2 batch has five runs and saves about 316.8 MB. These figures exclude the small differences in causal endpoints. The arithmetic work per query remains.

**Comment.** W8=223 restores one query per grid row. `batch_attention.h::IndexRuns::Group` pairs consecutive positions only within one score slice and only when pages, index segment table and logical page table pointers agree. A byte encodes the first local row and a high bit for its twin. `ScoreBatch` uses that plan from 16,384 positions when at least one pair exists. Draft shift, unpaired batches, short contexts and ordinary scalar scoring use the original specialization. The view and run descriptors travel by value in the launch. There is no persistent device allocation.

In `kernels/dsa_index.h::index_scores` a 128-thread workgroup loads one K vector with the following vector in flight. Two query banks use independent signed 64-bit dot products over the same bytes. XOR reductions 4/2/1, sign, ReLU, head-weight order and scale multiplication match the original. Each row has its own causal endpoint. The longer endpoint bounds page resolution, and a masked sibling cannot win. The same segmented pages, top-k and MQA code follow. Static allocation rises from 96 to 162 VGPRs without LDS or scratch. `test_ops.hip::CheckIndexRuns` compares every live FP32 score byte and the output guard at 100,003 positions, crossing 65,535/65,536 with four different mappings.

**Transférabilité.** On GB10, group by page identity within a rank before sharing fetches. On SM120a, use measured L2 hit rate and registers per warp to decide whether pairing beats independent queries. Preserve logical page boundaries and keep shifted draft rows separate on either machine.

## 8. Remove two launches from sparse batch attention

**Pourquoi.** The eight DSA layers were still dispatching a routing grid and a separate output preparation pass, even after W7 combined the index normalizations. Independent route work can share a grid with cache writes. The final head output is already available in a merge register.

**Comment.** W8=127 restores separate launches. In `decode_forward.h::NativeDecodeAttention` a native target batch past the top-2,048 cutoff retains `IndexNormPack` and the index query projection. `decode_rows.h::PackIndexedRoute` runs 2m blocks of 512 threads. The first m blocks invoke `PackRow<false>` in exactly nine complete waves. The other m call `RouteBlock` with the existing uniform or dynamic route plan, preserving top-10 tie order and the prepared routed input. The following dispatch is the grid-wide visibility boundary. `batch_attention.h::AttendBatch<PrepareMx>` requires a target batch with packed rows and multiple splits. `merge<PrepareMx>` applies the original BF16 and MX input conversion after the compensated division. `NativeUpdate` now consumes the prepared heads directly. This removes up to 16 launches per eligible target pass and one FP32 intermediate write/read pair per output. C1 trees, drafts, short attention and the W7 dispatch control keep their established paths.

`test_ops.hip::CheckIndexedBatch` compares the complete KV and index pages, all query bytes, selected expert IDs, weights, prepared routed inputs and final output bits against separate routing, packing and input preparation. Its first pair crosses a page boundary. Kernel launch order, scratch alias lifetimes and visibility still require the device suites.

**Transférabilité.** GB10 and SM120a can place independent CTA ranges in a shared dispatch and fold conversion into the split-attention merge. Recompute the CTA resource ceiling on each chip. Keep a kernel boundary before a consumer reads all produced pages.

## 9. Move lossless expert-scale packing off the upload thread

**Pourquoi.** W7 took 22 s to reach readiness. The 28 target sublayers have 512 experts each with two matrices of 98,304 scale bytes, or 2,818,572,288 bytes in total. A serial uploader previously permuted W2 rows and encoded both sets of scales while four readers were already processing separate chunks.

**Comment.** W8=191 restores serial packing. `loader.h::Stream` lets a reader transform its own 64 MiB staging slot after reading it. `weights.h::Weights` requests `kernels/expert_scales.h::StageMatrix` for compact target scales. The same `w2::OrderScales` and `Pack` create the exact code words, tag escapes and raw fallback values. A fitting image overwrites only its original slice. If it would grow, the raw bytes remain intact for serial encoding. The ordered future provides the handoff. The main thread alone calls HIP, allocates slabs in file order and advances the sequential MTP overlay cursor. No new reader or resident tensor is allocated. Worker temporaries are per matrix. Exact mode, non-scale tensors and MTP keep the original path.

`test_loader.cc` checks chunk reuse, mixed raw and prepared pieces, oversized output rejection, byte equality with serial W1/W2 packing, tag collisions and the all-escape fallback. A speedup depends on CPU and storage contention. Budget cold and warm starts separately.

The optional `tests/emu/staged_scales.cc` experiment streams four generated shards in the real 64 MiB staging slots. Every one of 12,288 matrices (1.125 GiB per sweep) is compared byte for byte with the serial encoder. The readers prepared 11,520 in place and left all 768 deliberately oversized cases intact. Serial, parallel, parallel and serial passes took 2.703, 1.245, 1.219 and 2.825 s in a four-CPU container. This includes file reads, ordering checks and output comparison with a warm synthetic workload. It excludes device upload, other tensor roles, cold NVMe access and model startup.

**Transférabilité.** GB10 also shares bandwidth across host and accelerator, so measure CPU saturation before increasing read-ahead. For SM120a, transfer the smaller encoded image from pinned memory and keep a completion event per staging slot if moving to asynchronous DMA.

## Retained decode and vision paths

`kernels/strand.h::RawOffset` and `kernels/native_decode.h::ReadStrip` still group 16 bytes per lane. `native_fused.h::NativeUpdate` absorbs `DecodeQueue` for 5–8 rows. `kernels/sparse_decode.h::Direct` visits W2 descriptors from both ends, grouped by the original expert and output line. `IndexNormPack` retains the 256-thread reduction tree and both BF16 boundaries. The launch sequence uses the existing stream and device workspace. There is no graph capture or new persistent device buffer.

The 16K native build keeps the 14-layer BF16 prefix in `weights.h::VisionStream`. `vision_gpu.h::GpuEncodeVisionImage` reads layers 14–29 through the two bounded mapped regions and waits for the previous consumer before reusing a region. The file descriptors stay tied to the validated shards. The synchronous fallback and scratch arena are unchanged. W7 measured 1.19 s for two colors.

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

## Validation and release boundary

The ROCm 10.2 device build emitted **916 Wave32 kernel records**, 842 in the backend and 74 in the drafter. All had zero private segment bytes, zero VGPR and SGPR spills, no folded spill, and no scratch loads or stores. The three additions over W7 are the paired index specialization and two indexed route variants. Both new route variants use 63 VGPRs. The 81 native decode specializations still pass the strand-loop barrier checks. W7/W8 = 191/0 emitted 915 records, with the paired scoring specialization absent and the same zero spill and scratch results. These are counts of emitted instructions and metadata. No conclusion about GPU timing follows from them.

`tests/isa/linked.py` independently checks the embedded AMDGPU notes against kernel array lengths and code object counts, including duplicated kernels in the test executables. The final linked plugin exported `crucible_plugin_v1`. Its 916 kernels and all 12,821 records in the 28 linked GPU tests had zero scratch and spills. The test record total includes repetitions. `tests/check_delivery.py` checks the native build, labels, tag plan, private audit recipe, traffic calculations and equality of the Wave 8 snapshots. The offline source, emulation and build procedure is in `VERIFY_FEDORA.md`, steps 1 and 2. All model execution in this wave is CPU-only inside isolated digest-verified rootless containers. The 18 translated suites included 13 BF16 and nine MXFP8 checkpoint samples, seven GDP restoration panels, the 129/255-row scan tails and 1/6/16-row DFlash state, output and next-draft bit equality. Additional expert cases at nine and sixteen rows passed the unfused reference and canary checks. There is no live server or GPU trial.

All 82 compiled host CTests passed on the default build. The 20 NemoChonk host CTests also passed on W7/W8 = 239/0. For the remaining parity registration, the same native executable consumed the saved PyTorch fixture offline. Its largest absolute difference was 5.96 × 10⁻⁷. An earlier concurrent run exceeded the 120-second limit for the session test. The complete rerun allowed 360 seconds per test without changing the assertions.

For device acceptance, require the 11 GPU suites, DFlash 1/6/16-row identity, exact full-vocabulary PPL on both sets, four correct 100K needles, four simultaneous 262K slots, peak ≤71.5 GiB, readiness ≤20 s and two-color vision ≤1.2 s. W7’s −0.044% / +0.116% PPL is the reference. Record the full C4 interval separately from ramp and drain and verify rollback after a donor switches phase. The live comparison must distinguish acceptance, additional draft latency and time spent in the target.
