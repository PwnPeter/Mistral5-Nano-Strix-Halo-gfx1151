# Architecture — Mistral 5 Nano 95B on AMD Strix Halo (`gfx1151`, v1.3.0)

**Target:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` · **Optional Drafter:** `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` · **Silicon:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 128 GiB LPDDR5X-8000 UMA) · **Runtime:** ROCm 10.2 · **Weights:** 100% Native (`BF16` + `MXFP8` + `MXFP4`) · **Vision:** Pixtral active (all 30 encoder layers)

## 1. Weight Representation & Zero-Loss Packing

- **100% Native Target Fidelity:** Every target tensor retains the exact official `BF16`, `MXFP8`, and routed `MXFP4` checkpoint values and scales (`66.4 GiB` base before KV cache for MTP; `69.4 GiB` with optional DFlash-2 drafter). Replacement lossy quantizations for target weights are rejected at load time.
- **Ascending-K `128-bit` Grouped Strands:** Reversible lossless exponent/mantissa encoding preserves exact `BF16` and `MXFP8` weights (`11.16734` prose / `2.62936` code exact 262,144-vocab GPU PPL, `top-5` `99.93%` prose / `100.00%` code, `code median KL 0.00033`) while lowering decode bandwidth and pass latency.
- **4-Slot Async Boot Streaming & Loader Hygiene:** Fill-free pinned staging (`NoFillPinnedBuffer`), 4-slot `hipEvent_t` pipelined transfers with rolling `256 MiB` lookahead, async scale/Huffman/Strand/MXFP8 uploads, and dual `malloc_trim(0)` complete lossless encoding in `2.1–3.6 s` warm (`8.6 s` cold page cache).

## 2. `gfx1151` Kernel Optimizations (v1.3.0)

All **965 compiled kernels** in `libcrucible_nemochonk.so` (`863` plugin + `102` drafter) compile cleanly with **`0` VGPR spills, `0` SGPR spills, `0` private scratch bytes, and no dynamic stack**.

| Subsystem | Optimization | Verified Effect |
|---|---|---|
| **Long-Context 100K Decode** (`dsa_index.h`, `dsa_select.h`, `dsa.h`, `gpu_forward.h`) | Exact E4M3FN→FP16 dual-issue `v_dual_dot2acc_f32_f16` index scoring (`55–63` VGPRs, 2× lower LDS + paired MTP `DraftPairs`), 2-sweep 40-CU coarse+compact top-k selection (`29 / 35` VGPRs, halving DRAM sweeps `4 → 2`), and `readfirstlane`-hoisted 32-split decode MQA (`97 → 92` VGPRs, clearing the 96-VGPR occupancy cliff) | **`76.1 tok/s`** 100K C1 on MTP (`+8.1%` vs v1.2.0, **`+29.0%` vs Stock Q4**) and **`147.4 tok/s`** 100K C4 on DFlash-2 (`151.2` stream sum, **`+15.1%` vs Stock Q4**) |
| **Lossless DFlash-2 & `[THINK]` Hybrid Arbiter** (`dflash2_gpu.h`, `dflash2_kernels.hip`, `draft_q2_screen.h`, `draft_attn_split.h`, `draft_bf16_ops.h`, `nemochonk_phase.h`) | Optional linear (`--dflash`) & tree (`--dflash-tree`) block-diffusion drafting with 2-bit Lloyd-Max draft screen + 32-row exact native rescore (`-201 MiB` UMA, `88/90` VGPRs), L4 `16→8` query truncation, fused `Q4BlockSwiGLU`, BF16 proposer activations, 40-CU Split-K (`kAttnSplits=5`), `[THINK]` ↔ MTP handoff with deferred lateral taps, EWMA arbiter, and multi-user `BudgetC4` gating | **`157.0 tok/s`** C4 decode peak (`156.4` med), **`147.4 tok/s`** 100K C4, **`143.8 tok/s`** 100K C4 (`4/4` needles on Tree), **`4/4 EXACT_512`** bit-identical SHA-256 parity vs AR across MTP, DFlash-2, and Tree |
| **Cold Native Prefill** (`native_prefill.h`, `native_tile.h`, `native_route.h`, `native_wide.h`) | Causal block skip for invisible `16 × 256` index blocks, elimination of 128-row partial-panel fallbacks (`Wide` at `rows >= 1024`), BF16 MoE down-routing (`RouteRows<true>` `66` VGPRs), side-stream weight expansion overlap, and `RegisterMerge` zero-survivor early exit | **`3,008 tok/s`** med (**`3,025`** peak) at `25.6K`, **`2,909`** at `6.5K`, **`2,874`** at `51.2K`, **`2,780`** at `100K C1`, **`2,776`** at `100K C4` |
| **Persistent 6-Worker Pixtral Reader Pool** (`vision_gpu.h`, `weights.h`, `loader.h`) | Persistent mutex-guarded 6-worker reader pool with `2 × 12 MiB` striped reads for `24 MiB` FFN matrices feeding dual credit-protected mapped slots (`14` resident + `16` streamed layers = all 30 encoder layers) | **`1.24 s`** warm (`1.29 s` Tree / `2.74 s` cold page cache) 2-color PNG vision smoke with zero extra permanent device VRAM |

## 3. Verification Gates (Live Silicon & Offline)

- **Real-Silicon GPU Unit Tests:** `GPU_UNIT_TEST_FAILURES=0` across all **12** GPU suites (`nemochonk_native_decode_gpu`, `nemochonk_native_fused_gpu`, `nemochonk_native_head_gpu`, `nemochonk_native_wide_gpu`, `nemochonk_native_experts_gpu`, `nemochonk_native_select_gpu`, `nemochonk_native_prefill_gpu`, `nemochonk_routed_grouped_moe_gpu`, `nemochonk_sparse_w2_gpu`, `nemochonk_batch_decode_gpu`, `nemochonk_dflash2_gpu`, `nemochonk_native_model_gpu` `105 rows`). Zero skipped tests.
- **Exact 262,144-Vocab GPU Perplexity Gate (`nemochonk_kld_long_gpu`):** **PASS** — prose `11.16734` vs `11.11926` oracle (`top-1 94.48%`, `top-5 99.93%`, `median KL 0.00572`); code `2.62936` vs `2.62367` oracle (`top-1 97.61%`, `top-5 100.00%`, `median KL 0.00033`).
- **Bit-Identical 512-Token Greedy Parity (`EXACT_512` vs AR):** **`4/4 PASS`** (exact SHA-256 match on prose, code, JSON, math) for **MTP**, **DFlash-2**, and **DFlash-2 Tree**.
- **ISA & ELF Metadata Audit:** Verified directly on live `libcrucible_nemochonk.so` (`a1ebd7e77a09ceac80dedb5ee665dde6572dd3a7`): **`965` kernels (`863` + `102`), `0` VGPR spills, `0` SGPR spills, `0` private scratch, `0` dynamic stack**.
- **Offline Checks:** `108/108` repository invariant checks, `22/22` host CTests (including recorded PyTorch parity), `2,385/2,385` offline Rust server/chat tests, and emulated HIP parity suites — all with `0` skipped tests.
