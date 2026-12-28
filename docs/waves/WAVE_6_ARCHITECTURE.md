# Astra Wave 6 on Strix Halo

Wave 6 builds on Astra Wave 5, commit `a373d51`. It targets the 40-CU gfx1151 in the MS-S1 Max with ROCm 10.2. The default 16,384-row build uses MTP-5, prompt lookup and a native target. `--dflash` selects the separate optional drafter. All engine paths below are relative to `crucible/engine/model/nemochonk`.

## Native weights and verification

The fast loader requires `native` and rejects a lossy target overlay before allocation. The independent exact path keeps its original checkpoint representations. `Weights::PackDraft` accepts only `mtp_linear` and `mtp_layers.*`. No target projection or part of the output head can enter it. All 512 routed experts and the model's normal routing policy remain available. No additional pruning threshold is applied.

Each dense target matrix retains two access patterns. Prompt passes read the existing native MXFP8 or losslessly coded BF16 WMMA tiles. Decode reads lossless strands containing the original BF16 bits or native MXFP8 values at the official scale. There is no conversion from strands into prefill panels. The vocabulary head keeps row-addressable lossless Huffman storage. The inherited screen uses auxiliary codes and conservative error bounds to rule out impossible winners. Only exact head scores enter target selection. Full logit requests and the PPL comparison use all 262,144 rows.

## One wave per strand

`kernels/strand.h` encodes a complete dot product along K in each stream. A wave handles four output channels, or eight at K = 768 to amortize stream alignment. Each lane reads eight adjacent columns per 256-column step. The sign and mantissa data, exponent codes, escape literals and subnormal handling preserve the native values. The last stream repeats a real row to fill unused weight positions. Only real channels have destinations.

In `kernels/native_decode.h`, each wave owns its 128-word ring and FP32 accumulators for up to 16 inputs. Lanes issue BF16 dot pairs in increasing K order and reduce the final sums with the fixed 16, 8, 4, 2, 1 lane tree. The decoder refills before each group of at most three codes. Their maximum combined length is 30 bits. It walks the low 32 bits for the dependent table lookups and shifts the 64-bit reservoir once by the combined length. Literal insertion and pair order are unchanged. A single workgroup fence publishes the lookup table before the reduction. Dense W1 also synchronizes its 32-channel activation group after the dots. Dense W2 covers K = 12,288 with 256 threads in one dispatch. The K = 768 projection processes groups of four inputs when register pressure is high.

Widths 9–12 use a 12-row specialization. The store requires both `r < rows` and `first + c < w.n`. At N = 4, only the first wave can produce output and it has exactly four channels. The unit test checks the raw sentinel bits of every padded column and unused row for both single-row and batched launches, including N = 3, 4, 5 and rows = 9. It also checks a separate ascending-K calculation, a double-precision error bound and one-row equivalence. The ISA check follows branches to reject any workgroup barrier on a loop in a standalone strand projection.

## Prompt passes

For eligible 1–32-token spans, `Network::Prefill` validates the whole span first, commits chunks of up to 16 tokens in order and keeps all requested logits in the last chunk. Each commit preserves MTP teacher forcing. At 33 rows the default switches to the tiled schedule, including MXFP8 projections. Wave 5 profiling put 50–64-row Strand tails at 187–198 ms. Timing the new threshold still requires hardware. Exact mode, embedding overrides, branch or verification work, explicit decode profiling modes, layer pauses and route diagnostics retain their existing schedules. The native cache identity is `native-w6`.

### DFlash determinism

The Wave 5 model test made its initial 20-token snapshot with Strands. After attaching DFlash it rebuilt slot 0 through the tiled prompt path, while slot 1 received the original snapshot. That changed the arithmetic before the 16-row verification even began. The nine-row window happened to use the restored slot.

The same prompt planner now serves both cases. The capture scope covers the whole prompt. Each chunk writes taps at its absolute offset within that prompt, so the common 16+4 split fills rows 0–15 then 16–19. The drafter commits the contiguous capture once. The native loader accepts mixer inputs and the final hidden output as taps. These rows already retain their unprepared values. The model test compares the reconstructed target snapshot and full prompt logits before checking all six text positions of each window.

The CPU emulator checks capture against the CPU drafter and compares the six accepted GDP outputs, matrix and history byte for byte across six single steps, one six-row pass and one 16-row pass with ten rejected rows. A second check copies the original prompt to a fresh slot for each width and commits exactly six captures. It compares all valid drafter keys and values and the raw bits of the next draft block.

### Larger prompts

For long passes, the residual kernels write raw and MX-prepared BF16 panels directly, including the last incomplete 128-row panel. Only live rows touch the three streams or updates. The final workgroup zeroes the unused positions in its panel. A pair of DSA panels uses a rounded-up row stride, so padding cannot overwrite the next input. Held mixer updates can still be combined with the next update. These changes avoid repacking a whole pass for a short tail. First-layer and fallback inputs can still require packing.

The GDP projection uses compact BF16 output even with an incomplete scan tile. The four-unit scan ring processes the complete 128-row panels and loads adjacent BF16 gate values together. The same stream then runs one whole-head grid on up to 127 remaining rows. Only real tokens advance the filter history and matrix. The resulting 1,536-wide head panel feeds the output projection directly. The ring retains the existing QuickSilu exception for inputs between −88.73 and −87.33, where it can return zero for magnitudes below 2⁻¹¹⁹. The device test checks the remaining finite inputs.

The 256 × 128 product alternates two 16-column stages in 24 KiB of LDS. It prefetches the next input and weight strips while the current stage supplies WMMA operands. Aligned grids avoid row guards and use a simplified 8 × 8 cluster mapping where both dimensions permit it. Linear destinations assign four adjacent columns to a lane. The weight plane maps column c to `c ^ ((c >> 3) & 3)`, keeping stride-four reads distributed across LDS banks. Each wave preserves the ascending-K WMMA order. The BF16 epilogue issues 32 aligned 64-bit stores per lane instead of 128 halfword stores. FP32 destinations use 128-bit stores. Dense W1 retains its half-wave activation groups, writes each complete 256-row tile directly into W2 input and dispatches only the remainder to the 128-row path.

With `CRUCIBLE_PROFILE=1`, a pass reports its row count, position, wall time, rate, twelve stage totals in milliseconds, the residual time and a `strands` flag. The wide stage includes residual and panel work. A short strand pass bypasses the tile timers. The profiler leaves an existing benchmark collector in charge and inserts no events when disabled. Its synchronization changes overlap, so use a separate unprofiled run for throughput.

## Adaptive MTP and accepted rows

A native C2–C4 request starts with two draft tokens. Four such requests use 12 target rows. Each request carries a signed score clamped to [−5, 5]. Scores at or above 3 permit three drafts, and scores at or below −3 permit one. Two or more accepted drafts earn two points. Rejection at the first draft costs two. One accepted draft earns one point on a one-draft attempt, is neutral on a two-draft attempt, and costs one point on a three-draft attempt. A full C4 pass uses at most 4 × (1 + 3) = 16 rows.

The scheduler applies this rule after request, context, checkpoint and batch caps. It learns from the committed prefix in request order, including when metrics are off. New requests start with a clean history. Lookup, AR, exact and DFlash work retain their own policies. The MTP grid sorts live slots by decreasing depth and each next step consumes a shorter prefix. `AdvanceProposal` records each winner and advances its feedback, KV position and source. The draft returns up to 12 decisions in one transfer. Adaptive slots use valid proposals already paid for without a second logit-lead filter.

At the Wave 5 long-context pass time of 55.5 ms, four fully active slots need 2.29–2.57 committed tokens per slot per pass to sustain 165–185 tokens/s. If pass latency rises to 60 ms, the requirement becomes 2.48–2.78. Count the root once per slot, exclude every rejected row and measure over the same interval. A full grid alone cannot establish a speedup.

C1 still drafts up to five tokens with a paired second step and a single read of the ranked choices. The native tree planner uses a 0.65 confidence scale. `CRUCIBLE_TUNE_ROWS=0` restores the previous 0.8 scale and batch lead policy for an ablation. The host still draws target tokens with the original policy, verifies the tree and teacher-forces only the accepted path. Per-block maxima let the packet gather skip a block strictly outside the score margin. Equal cutoffs are retained. The final batch publication copies the last accepted hidden row and prior of each slot in one grid, with its destinations carried by value to survive teacher reuse of metadata.

## Expert and index kernels

For the first routed projection, paired tiles with 129–256 live routes split at a 16-row WMMA boundary. Their live group counts differ by at most one. Two half-waves now fetch adjoining eight-byte halves of each MXFP4 block. The independent input mapping, scale escape path, register operands and fused clamped-square activation match the checkpoint architecture. The next native weight block is decoded into registers before waiting to reuse the current LDS tile. The WMMA arithmetic is unchanged. The two W1 fragments now produce adjacent columns. A lane writes both activation codes as a halfword. Two consecutive 32-channel groups share one 64-byte strip per route, with the corresponding pairs interleaved into aligned words. W2 reads one word of codes and one halfword of scales for two steps, then consumes the low and high halves in order. This halves activation and scale load instructions in that loop while preserving the number of encoded bytes. The actual geometry is 512 experts with ten routes per token, 768 latent channels and 4,096 intermediate channels.

At 163,840 route slots, the paired W1 grid needs at most 894 pair positions. An expert with p pairs consumes at least 256p − 127 slots, and a discount is possible for at most 513 buckets including padding. The planner still retains a separate 128-row tail for any expert that needs one. A host test constructs the exact maximum. Sparse W2 transposes 12 KiB of native scale codes into the remaining LDS once per workgroup. Each group uses 64 KiB in total, so the cost of this cache and the effect on occupancy need hardware timing.

W1 groups up to 16 routes of an expert around a single weight read. The sparse W2 queue handles four routes at a time. When the same workgroup has another group for that expert, ordinary cacheable loads allow those lines to be reused. Single-use groups retain the streaming hint. The one-to-four-row grids compile without the new cache decision. The exact fallback splits a 32-route group into two 16-route iterations to stay within the register budget.

The DSA gather enumerates causal IDs directly when all visible keys fit the top-k budget. A pass crossing 32,768 positions can switch from the resident selector to the streaming selector at that boundary, with independent packed-key buffers. The last gather iteration skips the successor reads and publication fence. Page translation and the softmax order are unchanged.

The FP16 index scorer stages 16 queries once for eight waves and 256 keys. Each wave scores two key tiles. It preserves the four signed head weights and FP32 accumulation order. For a standard 16,384-key window the register merge holds 64 new scores and eight prior winners per thread. It runs the radix cut over that set without rereading the score window. Earlier IDs enter first and win ties. A backwards parity calculation puts the last result in ID buffer zero. Other widths and top-k values retain the general merge. No full-context prompt score matrix is allocated.

For long decode the index kernel prefetches the next 16-key slice while working on its current four integer dots. It guards the shifted draft row at a page edge. The multi-workgroup selector now covers up to 16 queries. At 100K it uses five splits per query for 12 rows and four for 16 rows. The existing scratch budget and fallback are unchanged.

## Memory and image latency

The following byte counts compare allocations with the 16K Opus seed when vision is enabled. They exclude the small new proposal records, host descriptors and allocator rounding.

| Allocation removed or reused | Bytes |
|---|---:|
| Long FP32 residual streams, replaced by the existing BF16 prompt streams | 301,989,888 |
| Separate dense activation input, now rounded in place with routed W2 setting the scratch size | 301,989,888 |
| Thirty vision transformer layers, including norms | 3,271,802,880 |
| Dedicated vision workspace | 704,692,224 |
| **Gross reduction** | **4,580,474,880 (4.266 GiB)** |

Every image executes all 30 layers with their original BF16 values. The loader validates every shard and keeps read-only descriptors. During image encoding a single temporary coherent mapping holds 109,060,096 bytes. Its attention and FFN regions have independent retirement events. The CPU fills one while stream zero consumes the other, using up to four concurrent positional reads for large matrices. The same region can be overwritten only after its event completes. The destructor waits for pending consumers even on exceptions. A successful mapping removes the per-tensor host-to-device copies. An image-cache miss still reads 3,271,802,880 bytes of checkpoint data. Keep the mounted checkpoint immutable while the engine is running.

If mapping is unavailable, the original synchronous path uses a host tensor up to 24 MiB and the text `x` scratch for one layer. The mapped path releases its temporary buffer after image encoding and adds no persistent tower allocation. In either case `gpu.expert_out` and `packed_streams` hold separate activation and phase arenas. The parked prompt state and persistent per-slot banks occupy separate storage. Standalone, exact and smaller builds retain the resident tower. The table describes gross allocation changes against the seed, excluding transient buffers and allocator overhead.

The checkpoint reader also limits read-ahead to four 64 MiB buffers, releases completed BF16 source vectors, moves single-worker entropy streams and bounds the queue of concurrent matrix encoders. These are transient changes and are excluded from the table.

## Decode traffic model

For the new streams, `tests/weights_test.hip` measures words plus start offsets on the supplied checkpoint samples. Applying the measured rates of each matching tensor from layers 1, 7 and 12 to the dense matrix shapes in the checkpoint headers gives approximately 3,966.4 MB per pass. GDP accounts for 2,657.9 MB, routers and their projections 240.0 MB, DSA 195.4 MB, shared FFN 615.6 MB and dense FFN 257.4 MB. Adding the same 429.0 MB head screen gives **4,395.4 MB**. This extrapolation excludes lookup tables, cache effects, routed experts, KV and activation traffic. Only device counters can establish actual DRAM traffic.

This historical estimate for the prior 16-row layout uses checkpoint shapes and sample bit rates. It excludes routed expert and KV reads. The packed baseline is for comparison only. The last column assumes 240 GB/s. The current stream geometry changes alignment and padding, so this table cannot predict measured throughput or traffic.

| Fixed traffic of a pass | Historical packs | Huffman rows | 16-row strands | Extra time over packs |
|---|---:|---:|---:|---:|
| GDP projections (1.97 G weights) | 1,151.6 MB | 2,755.0 MB | 2,650.8 MB | 6.2 ms |
| Router, routed down and up | 181.7 MB | 247.4 MB | 238.6 MB | 0.2 ms |
| DSA projections and index keys | 190.1 MB | 238.1 MB | 195.4 MB | 0.0 ms |
| Shared FFN | 484.4 MB | 726.7 MB | 613.9 MB | 0.5 ms |
| Dense FFN | 207.6 MB | 311.4 MB | 258.6 MB | 0.2 ms |
| Q4 screen of the head | 429.0 MB | 429.0 MB | 429.0 MB | 0 |
| **Sum** | **2,644.5 MB** | **4,707.6 MB** | **4,386.3 MB** | **7.3 ms** |

`tests/check_delivery.py` checks the traffic estimates against the supplied checkpoint headers. For the actual validation scope and the outstanding live gates see `FINAL_SUMMARY.md` and `VERIFY_FEDORA.md`.
