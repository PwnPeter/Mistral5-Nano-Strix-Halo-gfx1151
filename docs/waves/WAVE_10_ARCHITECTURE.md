# Astra Wave 10 on Radeon 8060S

**Release candidate for NemoChonk-Nano-95B-A7B-Preview.** This is the final offline design for the MS-S1 Max, ROCm 10.2, `gfx1151`. The last hardware baseline is Astra Wave 9, commit `1397693`. Wave 10 evidence comes from CPU tests, translated HIP, synthetic tensors, compiler output and static inspection of linked code. The running GPU, serving endpoint and full checkpoint were outside this evaluation.

## Pourquoi

### What limits each phase

The CPU and 40 RDNA 3.5 compute units share 124 GiB of LPDDR5X-8000. A 256-bit interface at 8 GT/s gives 256 GB/s theoretical. The lab's sustained range of roughly 212–220 GiB/s is smaller and shared with host reads, file cache traffic and other GPU work. A 256-thread block contains eight Wave32 groups. A wave can reuse decoded weights across several verification rows. An extra row can also select additional experts, require another MTP pass or cross a register allocation threshold. Only accepted tokens repay those costs.

The checkpoint schema is the source of truth for the route geometry. `schema.h` defines a 3,072-wide trunk, 32 gated delta product (GDP) mixers, eight sparse attention (DSA) mixers, 28 routed sublayers and four dense FFNs. Each routed sublayer selects ten of 512 experts with a 768-wide latent and 4,096-wide intermediate. Eight rows mean 80 route entries per routed layer, with the number of distinct experts determined by the input. A generic 64-expert, top-six model gives the wrong traffic estimate here. The vocabulary has 262,144 entries. The production context plan is four independent 262,144-token slots.

Small decode windows reuse one lossless projection stream. Prefill at up to 16,384 rows amortizes materializing BF16 panels and uses Wave32 WMMA. The reference profile attributed 30.5% to experts and 26.2% to GDP tiles. Above 32K, selecting and gathering from a growing sparse context increasingly matters. These shares motivate the changes. A new measured profile is needed to assign a speedup.

At a fixed number of accepted tokens, moving from 136.05 to 140 aggregate tokens/s requires 2.82% less wall time. Reducing the midpoint of the W9 pass range from 51.505 to 50 ms saves 2.92% of pass time. Even at that midpoint, unchanged arrival and drain costs leave little margin. This is why the design targets both the common eight-row path and modest additional yield. As a separate prefill budget, moving from 2,991.9 to 3,030 tokens/s at 25,600 tokens requires saving about 108 ms across both chunks. These sensitivity estimates use the endpoints of the published range. The distribution of pass times is unknown.

### How the ten waves led here

The figures in this history are from the owner's Wave 1 through Wave 9 hardware leaderboards. Prompts, length limits and sampling policies varied. Use the history to choose controlled experiments.

| Wave | Observation on the MS-S1 Max | Consequence for the final engine |
|---|---|---|
| 1 | Astra's native prefill still used a lossy decode copy. Prose and code PPL rose 0.762% and 1.075%. The result was disqualified. | Keep every authoritative target tensor in its checkpoint format or a reversible encoding. Check the full vocabulary. |
| 2 | Native Astra restored −0.044% / +0.116% and a 21 s boot. Opus's Strands path reached 150.0 short C4, with a different reduction order. | Compress repeated exponents and track arithmetic order separately from weight identity. |
| 3 | Astra combined shared Strands, GPU MTP and ascending K at about 68.8 GiB. Opus reached 134.33 aggregate at 100K C4 by coordinating the long prompts. | Wave 4 began from the Opus W3 tree. Keep independent slot state, prompt coordination and numerical gates. |
| 4 · `a8b7c70` | Chained proposals and ascending K restored the PPL pair. Cross-wave synchronization cost roughly 6–9% in decode. | Assign an entire dot to one wave so ordered accumulation can stay in registers. |
| 5 · `a373d51` | Wave-local decode and partial prompt panels recovered speed. One DFlash determinism suite failed. | Rejection, replay and prompt state must match across verification widths. |
| 6 · `47e2be4` | The DFlash fix restored the device gate. At C4, 11.51 rows yielded 2.07 tokens per stream per pass but cost 63.4 ms. | Bound total verification work. Preserve the deterministic short-prompt path and shared arenas. |
| 7 · `8393bbd` | Grouped 128-bit reads and narrower passes reached 49.89–50.90 ms. A 120-VGPR prefill tile fell to 2,740.5 at 25.6K. Hybrid vision took 1.19 s. | Keep the grouped reader and 14+16 tower. Retire the 16-wave tile. |
| 8 · `392fe88` | Restoring the eight-wave tile reached 2,989.9 at 25.6K. Boot took 19 s. Eight-row redistribution held 49.95–51.13 ms but yielded 1.74. | Preserve high reuse, lazy C1 branching and staged scale packing. Price individual prefixes. |
| 9 · `1397693` | Confidence gates, a real ten-row bucket and overlapped GDP restoration reached 136.05 aggregate / 143.55 summed at 100K C4, with four needles. Time rose to 50.42–52.59 ms. | Keep the verified policy and ten-row path. Revisit the common eight-row register footprint, mapped image lifetime and boot encoder. |
| 10 | The eight-row GDP update compiles to 144 VGPRs and 6 KiB LDS. The prior build used 162 and 8 KiB. CPU encoding and cache parity are directly testable offline. | Isolate eight changes with compile-time controls. Qualify latency, throughput, recall, quality and peak memory together on hardware. |

### What transferred from Opus Wave 9

Opus measured 19 s readiness, 0.86 s for vision, 71.60 short C1 code and 67.19 at 100K C1 with a correct needle. Its inspected tree retains the full vision tower and uses a host-side `RankDraft` after fetching packets. Its ascending-K reader recovered the same −0.044% / +0.116% PPL. The reported native encodings were 9,360 MB for Opus and 6,838 MB for Astra. Those totals describe stored representations. Per-pass reads depend on routing and reuse. The measured Opus memory estimate of about 75.9 GiB exceeds this campaign's 71 GiB limit.

Astra keeps the shared GDP image and the resident prefix. The on-demand C1 planner already ranks on device. The new C1 work removes redundant routing and cache launches around long-context scoring. The separate short-C1 risk is per-row overhead, addressed by the smaller decode queue and eight-row reader. The observed Opus rates are comparison points. Neither reading its code nor comparing the two live runs identifies one cause of that gap.

## Comment

### Build selection and native invariants

The defaults are `NEMOCHONK_WAVE7=239`, `NEMOCHONK_WAVE8=255`, `NEMOCHONK_WAVE9=255` and `NEMOCHONK_WAVE10=255`. Each mask is a validated decimal byte. CMake, HIP, the CPU translation, container labels and the build plan carry the same values. Flags live in `kernels/wave7.h`. Paths here are relative to `crucible/engine/model/nemochonk` unless qualified. To compare algorithms, keep the first three values fixed and set W10=0. Use the original W9 digest for binary rollback. Rebuilding the control still compiles new test code and may retain unused device specializations.

| W10 bit | Enabled operation | W10 value that disables only this operation |
|---:|---|---:|
| 1 | Adjust the relative lead threshold on productive C4 lanes | 254 |
| 2 | Use the smaller exponent ring at width eight | 253 |
| 4 | Retain decode route IDs and ranks locally | 251 |
| 8 | Fuse single-stream indexed attention and pair long index scans | 247 |
| 16 | Read the next panel strip earlier in GDP restoration | 239 |
| 32 | Gather and share W2 activation scales within each half-wave | 223 |
| 64 | Reuse a single coherent vision mapping across images | 191 |
| 128 | Group CPU prefix writes and accelerate native MXFP8 conversion | 127 |

The target consumes native BF16, MXFP8 and routed MXFP4 with original scales. The default in `trunk_pack.h` is native. The HIP loader in `weights.h` rejects a replacement trunk directory and any non-native mode for normal inference. The exact reference uses its original tensors. Strands encode the actual values losslessly. No Q4, Q5, Q6, Q8 or MXFP6 replacement target is introduced. The existing coarse vocabulary screen bounds candidates using a separate auxiliary table. Surviving scores are evaluated against the native head. Unsafe bounds and requests for complete logits retain full evaluation. A proposed MTP or optional DFlash token is provisional until the target verifies it. Exact mode and the full-vocabulary quality oracle remain independent of the speculative policy.

### 1. C4 verification and accounting

`crucible/engine/ffi/nemochonk_sampling.h` keeps separate thinking and answer histories per request. Each history has a ten-draft binary window and a smoothed accepted share `a` initialized to 0.75. An observation with drafts contributes one eighth of its accepted fraction. The mandatory root is excluded. Fewer than five outcomes or a probe gives a neutral recent rate of 50. A recent rate below 35 suppresses a draft. After three donations the lane can probe once. A failed probe consumes that opportunity. Opening a request resets the histories.

For a budgeted lane, `c4.h::C4LaneBar` starts with `b = 0.8 × clamp(1 + 2 × (0.75 − a), 0.6, 1.3)`. Invalid shares fall back to 0.75. For valid `a > 0.70` the discount factor is `min(clamp((rate − 60) / 30, 0, 1), 5 × (a − 0.70))`. The adjusted bar is `b × (1 − factor / 8)`. A cold, probing or unbudgeted lane gets no discount. The 12.5% maximum is an engineering choice to test under real load.

`C4Round::Select` uses the gap between the winning and runner-up block maxima, including position-keyed sampling noise when applicable. Two vocabulary entries can occupy the same block, so this gap is a proxy. The zero-based step `j` needs a lead of at least `(2 + j) × bar`. Every lead in the prefix must clear 1.734602 for a second draft and 2.197225 for a third. Those floors correspond to 85% and 90% in a two-choice race. They do not calibrate actual target acceptance. Continuation also requires `3 × bar`. Invalid IDs, negative leads and NaNs are rejected. A sole eligible token can have infinite lead.

Each step ranks eligible prefixes by their weakest lead, then stable slot ID. Four mandatory roots and at most one lookup per slot leave space for up to six additional rows in all. `batch_forward.h::ProposeC4` retains each accepted prefix's compact source index across ragged MTP grids. `TeachBatch` repairs accepted suffix KV using the proper predecessors. The scheduler never inserts filler. C2/C3 credit, exact mode and DFlash have separate rules.

`C4Budget` stores fifths of a row. At credit `c` the limit is `8 + floor((c + 4) / 5)`. After committing `R` verified rows, set `c′ = min(6, c + 4 − 5 × (R − 8))`. The limit ensures nonnegative credit. Summing from zero proves `5 × ΣR ≤ 44n` for every prefix of `n` full passes. The cap allows a burst of ten. Leaving four streams resets credit. The target mean of 8.0–8.5 depends on the workload. The hard bound is 8.8. The saturated test reaches exactly 8,800 rows in 1,000 passes and the randomized test checks 20,000 permutations and charges.

`batch_pass.h` passes 1,048 bytes for draft staging and 1,864 bytes for target staging by value, replacing a blocking 16,216-byte full-map upload for these passes. One wave per target slot reconstructs the live positions, races and cache rows, including 64-token page crossings. Stream ordering makes the maps visible before use. `PassScope` clears transient pointers and hides incomplete logits on exceptions.

### 2. Strands and the eight-row register budget

`kernels/strand.h` groups four outputs per stream, or eight at K=768. Each wave advances in 256-column steps. Each lane owns eight adjacent weights. Native sign and mantissa strips stay directly addressable. The two exponents of a pair share a canonical prefix of up to ten bits. An escape preserves the literal pair. One start offset per wave and cooperative refills avoid an index per lane. A strand finishes on a 128-byte boundary. `RawOffset` and `ReadStrip` arrange two BF16 or four MXFP8 strips in a 128-bit lane vector.

The W9 eight-row update combined two costs. Its four-word exponent refill used a larger LDS ring and its next-strip prefetch extended the lifetime of the literals. `kernels/native_decode.h::kLookAhead` now reserves that combination for the ten-row bucket. Width eight uses two-word exponent refills and consumes literals in the current iteration. This leaves the aligned 128-bit sign/mantissa loads intact. Eight-row GDP update LDS falls from 8,192 to 6,144 bytes, and `Inputs<8,false>` from 12,288 to 8,192 bytes. More refill instructions are the tradeoff. Their effect on elapsed time needs device timing.

The 9–10 bucket still shares W1 and the GDP or DSA output projection in `native_fused.h::NativeUpdate`. The wide W1 queue works in groups of eight with a second trip for longer descriptors. `NativeShared` runs the bidirectional `Direct` W2 traversal beside shared W1, reusing 64 KiB of LDS. `Coarse<10>` avoids rounding these head rows to sixteen. Actual row counts mask every tail. A wave owns each dot through ascending K, including escape literals, without a workgroup barrier in the projection loop.

### 3. Routing before the fused update

`kernels/prefill.h::GroupKernel<true,16>` has one 512-thread block and at most 320 slots, including padding. The first barrier publishes cleared counts. A live thread keeps its expert ID and atomic rank across the second barrier. A prefix of the descriptor array holds groups of up to four entries. Wide groups grow down from the other end. Each valid expert and the padding bucket gets a single range. A third barrier publishes the ranges and the two queue lengths.

For these widths `TileBound<16>(slots) == slots`. Threads clear only the unused gap and write `perm[start[expert] + rank] = slot`. The ordinal buffer remains part of the interface for larger prompts. The decode path leaves it untouched. Within-group arrival order may change, but original slot indices control output placement. Negative and out-of-range IDs map to the padding bucket. The existing final projection zeros those entries. `test_native_fused.hip` checks shrinking and expanding the same dirty queues, complete permutations, invalid IDs, the five-entry wide boundary and untouched ordinal sentinels. Both the control and candidate retain the three barriers.

### 4. Indexed attention in a single stream

`batch_forward.h` keeps W8's lazy `PlanTree2` for C1. `RankProposal` ranks the keyed or greedy packet on device. The planner requests a sibling only when warranted. Feedback always follows the spine. `fork_` records the valid ancestors for each target row. DFlash wide verification follows its own path.

At contexts through 2,048, each query can see all eligible keys. The existing `PackRoute` packs the key, value and index key while an independent block routes the same token. Beyond 2,048, `decode_forward.h::NativeDecodeAttention` now also combines the single-stream native indexed path when W7 and W8 dispatch are active, prefill and wide DFlash verification are inactive and the window fits eight rows. The C4 path still reads the per-slot map.

* `IndexNormPack` retains the two original normalization reductions and rounding points. `PackIndexedRoute` receives `CacheRows` by value. For C1, only the position varies across rows. The ragged path instead dereferences each device descriptor. One grid substitutes for separate routing, KV packing and index packing.
* `decode_rows.h::AttendIndexed` passes the common paging and segment pointers in a `DsaBatch`. At two or more rows and context ≥16,384, `IndexPairs` encodes the first row and a twin bit for each pair. A block reads a 64-key page. It shares the decoded key, keeps independent signed dot products and limits each score to its query's visible prefix. An odd tail runs alone. A one-row or shorter-context scan uses the original index kernel.
* `MaskSiblings` runs before top-2,048 selection. The complete bounded score window fits the existing scratch even at the schema context limit. `mqa<DsaKvRow,false>` keeps 64 splits and the same compensated reduction. `merge<PrepareMx>` prepares the output projection input in the merge. This removes a third separate launch per eligible DSA layer, up to 24 per full target pass. It does not change the order of the attention sum.

`test_ops.hip` compares the separate and fused paths at position 2,048 with one row, 16,383 with three and 99,995 with eight. The latter two include sibling masks. It checks KV and index pages, packed queries, selected IDs, prepared outputs, routed IDs, weights and down projections. It also retains the ragged batch comparisons. Crossing a page while two branches have different visibility is a correctness case, even when both branches use the same physical page.

### 5. Prompt tiling and overlapped GDP restoration

`kernels/native_tile.h::TileProduct` keeps its 256 × 128 output, 256 threads, eight waves, 128 accumulators per lane and 24 KiB of LDS. The seven compiled variants use 208–212 VGPRs. The BF16 output path makes 32 vector stores per lane for both aligned and bounded destinations. The partial-panel behavior referred to in the brief as `CRUCIBLE_NEMO_PARTIAL_PANELS` is selected by shape in this tree. For a partial final tile the descriptor bounds reads and stores are predicated. No new environment variable is required. `WaveMixPanel` remains the expert mix and normalization path.

The 128 unscaled K=3,072 GDP input matrices use a single Strands image across prefill and decode. Each eligible chunk materializes `18,432 × 3,072 × 2 × 32 = 3,623,878,656` bytes, or 3.375 GiB, regardless of partial final prompt length. A 25.6K request pays for two such chunks. The tile arena has a 72 MiB FFN front and a disjoint 108 MiB GDP tail. Storing all 32 expanded stacks would consume more than the remaining memory budget.

`forward.h::Target` and `native_prefill_forward.h::PrefillFfn` can overlap up to 31 of 32 stacks with the preceding dense or expert FFN. A nonblocking stream waits on previous users of the tail. Stream zero joins before the next reader, which consumes the pointer once via `std::exchange`. Shape checks on Q, K, V and gate apply to both schedules. Small prompts, profiling, an explicit overlap schedule and boundaries that can yield to another pass stay serial. Exceptional exits drain both streams before workspace reuse.

Within `kernels/strand_expand.h::ExpandGdp<true>` the fixed-offset next strip can issue before the current variable-length exponent decode. The current strip is retained locally. A final-iteration guard prevents crossing the strand. The transpose, values and panel destination remain identical. Compare W10=239 for load order and W9=247 for serialized stack production. Profiling itself serializes this work, so use unprofiled elapsed time to test overlap.

### 6. Expert scales and long-prompt DSA

The W9 sparse W2 path packs four 32-column activation groups in a strip and consumes 64-bit activation loads. In `kernels/native_expert_sparse.h::SparseSecondKernel`, a wave covers eight rows. Each 16-lane half needs the same four scale words. The new gather reads row `2 × (lane & 3) + lane / 16` and uses four DPP `row_share` operations to distribute those words within the half-wave. Inactive rows clamp to row zero of the live group and the original masks exclude their results. An entirely empty wave skips the load. The schedule keeps the activation bytes, native expert scales, sparse mask and accumulation order.

At long contexts, windowed scoring and selection keep sparse state within the existing buffers. `kernels/native_gather.h::GatherRows` retains pitch 18, 31,168 bytes of LDS and four barrier sites. Lower half-waves vote on tiny positive scales below 2⁻⁶⁴. They rescale by 2⁶⁴ and publish the inverse compensation through the two pending factors in the peak array's padding. Head zero copies the factor into the protected current plane before accumulation. This avoids overwriting a value still in use by a slower wave. The 100,003-position test covers paged tails and the tests check zero, tiny and exact-threshold scales.

### 7. Vision lifetime and memory

`weights.h::VisionStream` keeps 14 layers resident and streams 16 from open shard descriptors. `vision_gpu.h::LayerPipeline` lazily maps one coherent layer of 109,060,096 bytes, about 104 MiB. The attention and MLP regions are disjoint and each has a completion event. Reading the next attention region waits for its own previous consumer while the preceding MLP can still run. `Prime` starts a host-only read of the first streamed layer while stream zero consumes the resident prefix. The future joins before that layer is used.

The workspace lends the mapping to one image at a time. A blocking output fetch completes all prior stream-zero consumers. Only then does `Fetched` clear the busy flags and return ownership to the workspace. On failure the reader joins before the local owner drains stream zero and frees the allocation. If mapping fails, blocking staging and the existing borrowed layer buffer are still available. Text-only startup allocates no mapping. Wave 9 used up to two temporary slots totaling 218,120,192 bytes and freed them after each image.

One retained slot adds about 0.102 GiB after first use. Adding it to the W9 text high-water mark of 70.77 GiB gives a planning estimate of 70.87 GiB. Allocation rounding, page cache, events and simultaneous requests can change that figure. Measure the first image, repeated images and four-stream text after vision against **71.0 GiB**. A short cold image can also lose some look-ahead relative to two slots. Compare W10=191. The 16K layout still aliases the long expert output, packed streams and layer scratch in disjoint phases.

#### Resident allocation arithmetic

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

#### Historical allocation reference

The original Wave 6 gross reduction against the 16K Opus seed is preserved below for reproducibility. This historical comparison used a fully streamed tower. Do not add its gross figure a second time to the Wave 7 difference.

| Allocation removed in the historical comparison | Bytes |
|---|---:|
| Long FP32 residual streams | 301,989,888 |
| Separate dense activation input | 301,989,888 |
| Thirty vision transformer layers, including norms | 3,271,802,880 |
| Dedicated vision workspace | 704,692,224 |
| **Gross reduction** | **4,580,474,880 (4.266 GiB)** |

#### Decode traffic reference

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

### 8. Boot encoding without a new weight format

The W8 scale loader still stages the native routed-expert scales in parallel. `weights.h` bounds concurrent encoding and releases raw BF16 capacity as soon as the reversible representation is ready. Wave 10 changes the CPU computation that produces Strands. It adds no disk cache and requires no converted checkpoint.

In `kernels/strand.h::detail::Encode` the decoder requests a refill before each group of at most three pairs. A code is at most ten bits. Concatenating the group adds at most 30 bits to at most 31 pending bits, so a 64-bit accumulator suffices and at most one word can close. The encoder writes a provisional low word into the lane's own reserved location. A later append overwrites it if it stayed open. A shift by zero or 32 advances the accumulator without a data-dependent close branch. Three lane masks collect escapes on the first lookup. Iterating set bits in increasing lane order for each pair preserves the original literal order. The final partial group, word padding, canonical LUT and offsets stay identical. Equal encoded bytes are required across encoder versions and thread counts.

`RoundMx8` handles the common case of normal BF16 inputs and validated powers of two at group size 32. For biased scale exponent `e` from 7 to 246, the minimum normal E4 value times the scale and the saturated value `448 × scale` both fit the normal BF16 exponent range. Removing four mantissa bits uses `(mag + 7 + ((mag >> 4) & 1)) & ~15`, giving nearest-even ties. The result is saturated and the sign restored. Small magnitudes, exceptional values, unusual exponents and invalid scales retain the original scalar conversion and normal validation. A host test compares all 65,536 BF16 patterns at each of 254 normal scale exponents, or 16,646,144 input pairs.

The CPU-only `tests/emu/strand_load.cc` timing alternates the order of six measurements of each encoder and checks the full packed result every time. The synthetic 9,216 × 3,072 BF16 case took a median 109.44 ms with the control and 84.84 ms grouped. The 4,096 × 3,072 MXFP8 case took 85.34 and 50.94 ms. These are single-thread observations on a shared host. Input generation, disk, model startup, device upload, kernel initialization and service readiness are outside the timer. The 19 s boot goal must be tested separately.

## Transférabilité

| Design decision | GB10 SM121a | RTX PRO 4000 SFF SM120a |
|---|---|---|
| Keep native values and ordered reductions | On 128 GiB UMA, align vector strips for a 32-thread warp and implement prefix counts with CUDA ballots. Verify per-rank reduction order at TP1 and again after collectives. | Recompute the working set for 24 GiB GDDR7. The full native checkpoint exceeds VRAM. Keep exact host-backed weights or shard across devices. A coarse bound never authorizes a lossy substitute. |
| Price speculative rows | Share compact window maps across ranks. Fit the lead policy against actual expert unions, RoCE transfer and collective waits. Prebuild graph shapes for frequent widths. | Count PCIe misses, cache pressure and the 60 W power limit in cost per accepted token. Keep phase resets and prefix accounting. Refit the thresholds and bucket widths. |
| Prefill and DSA | Retile for native CUDA tensor-core instructions and shared-memory banks. Test per-rank restore alongside communication. Preserve causal visibility and independent pair scores. | Prefer bounded panels with predictable occupancy and keep space for KV. Compare smaller and larger tiles under sustained clocks. Mask tail lanes explicitly in shuffles. |
| Boot and vision | Measure concurrent CPU file reads against UMA demand. Preserve per-region completion and limit network-shard readers to the actual storage bandwidth. | Use pinned staging and asynchronous DMA into a separately budgeted device buffer. Fence both host reuse and device consumption. Recompute the resident prefix after sizing the expert cache. |
| Qualification | Time GPU work with events and end-to-end service separately. Recheck native cubins, local memory and spill counters on every rank. | Repeat full logits, replay, needles, cold and steady power tests. Use native SM120a builds and avoid assuming AMD register counts imply CUDA occupancy. |

The portable pieces are the byte stream, native value checks, causal masks, stable IDs, credit proof and completion ownership. The AMD DPP selectors, 64 KiB LDS arrangement, 208-register tile, 16K chunk and 14-layer prefix are hardware-specific choices. The two other platforms need their own budgets and timings.

## Offline evidence and production handoff

### What the compiler established

The archived W9 source produced 931 kernels. W10=255 and W10=0 each produced 932 on ROCm 10.2. The compiler retains the new C1 paired index scan even with W10 disabled. With masks 239/0/0/0 the ragged paired scan drops out and the C1 specialization remains, giving 931 kernels. All three builds had zero private scratch, zero scalar or vector spills and no folded spill or scratch instructions. All 90 standalone decode variants at ten row counts passed the projection-loop barrier check. The table compares offline assembly from the same toolchain. Static instruction sites include setup and loop bodies. They do not measure executed memory transactions or elapsed time.

| Kernel | W9 VGPRs → W10 | W9 LDS bytes → W10 | What the assembly shows |
|---|---:|---:|---|
| `NativeUpdate<8,1536>` | 162 → 144 | 8,192 → 6,144 | Shorter literal lifetime and two-word exponent refill |
| `NativeUpdate<8,4096>` | 144 → 144 | 8,192 → 6,144 | Same reduced ring in the DSA output |
| `Inputs<8,false>` | 120 → 112 | 12,288 → 8,192 | Ten b128 and 23 b64 buffer-load sites |
| `NativeUpdate<10,1536/4096>` | 144 → 144 | 8,192 → 8,192 | Both retain the deeper reader and BF16 dots |
| `GroupKernel<true,16>` | 9 → 12 | 4,116 → 4,116 | Global b32 loads 3 → 1 and stores 2 → 1, three barriers |
| C1 `IndexPairs` | new → 158 | new → 0 | Two b128 key-load sites, signed 64-bit index arithmetic |
| `ExpandGdp<true>` | 121 → 121 | 24,576 → 24,576 | One table barrier |
| `SparseSecondKernel<16/32>` | 177 → 174 | 65,536 → 65,536 | b32 buffer loads 20 → 14, eight b64 sites retained, eight DPP shares |
| `GatherRows<false>` | 217 → 217 | 31,168 → 31,168 | 32 FP16 WMMA instructions, four barrier sites |

The link build produced the native plugin, CPU reference and 28 gfx1151 test programs. `tests/isa/linked.py` inspected the AMDGPU MessagePack notes in the ELF bundles. All 932 plugin kernels and 12,985 test records including duplicates declared Wave32, zero private scratch and zero scalar and vector spills. The check also required the exported plugin ABI, both paired index symbols, the 31,168-byte gather and the distinct eight- and ten-row LDS layouts. None of the linked GPU programs was loaded.

### What the CPU established

All 84 CTests passed with the bundled parity record and no skips. The W10=0 control passed all 22 NemoChonk CTests. All 108 source checks passed. The scheduler and encoder also passed AddressSanitizer, UndefinedBehaviorSanitizer and checked standard-library assertions. The 18 translated HIP suites include native decode and fused grids, scale and expert parity, sparse attention, GDP replay and the image arena. The 1/6/16-row DFlash tests matched KV, next draft, output, history and matrix bits after six accepted tokens. The full-capacity DSA comparison reached 1,048,576 positions in FP8 and BF16. The generated scale loader compared 12,288 matrices on every sweep, with 11,520 prepared in each parallel run. Both W10=255 and W10=0 passed the vision arena and fused-grid tests. The two long expert plans checked 200 and 380 routes with canaries. Separate 9-, 16- and 31-row expert passes also matched bit for bit with canaries intact.

The generated short-network fixture checks proposal, rollback and target behavior independently of timing. The C1 test runs eight greedy and position-keyed windows including an empty packet, a root-only fallback and four wide windows. W10=255 and W10=0 matched on proposal IDs, branch parents, branch flags and all 33 full target rows. The C4 test rotates the slots, forces different rollback lengths and checks the next roots. W10=255 and W10=1 matched all proposal inputs and 35 full target rows at widths 4, 10, 8, 9 and 4. Both C4 arms use the new policy so the comparison isolates execution. Forced acceptance gives no throughput or yield estimate.

The synthetic network checked 105 rows in each of W10=255 and W10=0. All 86 printed KL values, six proposal widths, first draft IDs and replay results agreed between builds. The output also matched the archived W9 run after excluding the timing line. Median KL divergence against the scalar reference was 0.00151 nats for short context and 0.00113 for long context. Maxima were 0.0219 and 0.00137 nats, within the 0.003 median and 0.05 per-row limits. At synthetic position 24 the provisional draft chose 6,290 while the scalar reference proposed 8,810. This also occurred in the archived W9 run. The verified window's KL was 0.00148 nats. Proposal differences are handled by target verification. The full-checkpoint, full-vocabulary PPL gate remains separate.

### Release procedure

The HIP compiler comes from the existing Wave 9 test image with ROCm 10.2. The locked Rust build uses the pinned Rust image and read-only cached codec headers and archives. The source is mounted read-only and all products go to private writable scratch. Each job verifies the full manifest digest and local image ID, uses `--pull=never` and `--network=none`, maps no GPU devices and publishes no ports. The inventory, dependency review, mount directions and modes, actual `podman port` result, cleanup by container ID and remaining space stay in the private audit. No test image was created or published.

The planned tags are `localhost/mistral5-nano-astra:wave10` and `localhost/mistral5-nano-astra:wave10-tests`. `build_fedora.sh --plan --tests` validates the source and prints both build commands. A tag is for discovery. Resolve a newly built image to its full verified manifest digest and record the immutable local ID before a separate trial. Preserve the prior production and rollback digests. The build identifier is derived from the `crucible/` entries of `SHA256SUMS`. The locked offline Rust release build completed against cached static codecs. Static inspection confirmed the embedded engine source ID `e8174cbc3e90254449821bb81f5ce567f48b366f` without executing the program. The archive has a separate `docs/waves/SHA256SUMS`.

Use `VERIFY_FEDORA.md` for the reproducible offline checks and the separate device acceptance checklist. In an authorized idle window, require four 262,144-token slots, the native path, MTP-5, `--network=none`, loopback-only allowed hosts, `--thinking-loop-guard on` and `--end-of-turn-guard on`. Keep model mounts read-only. Validate the 11 device suites including 1/6/16-row DFlash replay, the exact 262,144-vocabulary PPL pair, first and repeated vision, post-vision memory, cold prompts, rollback and all five retrieval outcomes before promotion. Measure per-width cost and yield separately from whole-request time. The Wave 9 deployment remains the rollback point until all gates pass.
