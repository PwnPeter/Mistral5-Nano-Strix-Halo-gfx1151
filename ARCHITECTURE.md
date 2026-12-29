# Architecture — Mistral 5 Nano 95B on AMD Strix Halo (`gfx1151`, v1.1.0)

**Target:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` · **Silicon:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, Wave32, 128 GiB LPDDR5X-8000 UMA) · **Runtime:** ROCm 10.2 · **Weights:** 100% Native (`BF16` + `MXFP8` + `MXFP4`) · **Vision:** Pixtral active (all 30 encoder layers)

## 1. Weight Representation & Zero-Loss Packing

- **100% Native Target Fidelity:** Every target tensor retains the exact official `BF16`, `MXFP8`, and routed `MXFP4` checkpoint values and scales. Replacement lossy quantizations for target weights are rejected at load time.
- **Ascending-K `128-bit` Grouped Strands:** Reversible lossless exponent/mantissa encoding preserves exact `BF16` and `MXFP8` weights (`11.13486` prose / `2.62746` code exact 262,144-vocab PPL, bit-identical to reference) while lowering decode bandwidth and pass latency.
- **Complete-Group MXFP8 Encoding (`3.1 s` for `6,838 MB`):** Fused 32-value group rounding and symbol counting initialize upload buffers directly from checked shard reads, slashing cold lossless encode time from `~6–7 s` down to `3.1 s` (`21 s` total cold boot).

## 2. `gfx1151` Wave32 Kernel Optimizations (v1.1.0)

All **934 Wave32 kernels** in `libcrucible_nemochonk.so` compile cleanly with **`0` VGPR spills, `0` SGPR spills, and `0` private scratch bytes**.

| Subsystem | Optimization | Verified Effect |
|---|---|---|
| **Routed Up-Projection Decode** (`native_decode.h`) | Split 8-column routed up-projection into two register-bounded halves while preserving exact code stream & per-output dot order | Cuts VGPRs across widths 6–16 (`169 → 116` at width 6, `157 → 144` at width 8, `174 → 165` at width 10, `225 → 214` at width 16) with `0` spills |
| **Exact Long-Context DSA Selection** (`dsa_select.h`, `native_select.h`) | Vectorized 4-score/lane split histogram scan (`40 → 10` stripes per 10K split) resolved by single-workgroup scan; stable tie-preserving ranking | **`73.78 tok/s` at `100K C1`** (`+11.8%` vs v1.0.0, `needle=True`) and `139.36 agg / 145.96 sum` at `100K C4` (`4/4` needles) |
| **High-Reuse Prefill Panels** (`native_prefill.h`, `dsa_index.h`) | `256×128` prefill tile (`208–212` VGPRs), emission-phase barriers reduced `32/64 → 4` on 16K/32K panels, shared grouped causal bounds (`69` VGPRs on index scorers), shared `2,440 MB` 16K workspace | Sustains **`2,965.3 tok/s`** cold PP at `25.6K`, **`2,874.4`** at `51.2K`, **`2,770.4`** at `100K C1` on `256 GB/s` UMA |
| **Fused Routing & Bounded C4 Speculation** (`c4.h`, `batch_forward.h`) | Confidence-gated `C4Budget` (`5 × total_rows <= 44 × passes`) with fused teacher input & paired MoE expansion | **`154.00 agg / 156.68 decode tok/s`** Short C4 (`+4.1%` vs Stock Q4) without over-drafting |
| **Hybrid 14+16 Pixtral Vision** (`vision_gpu.h`, `loader.h`) | 14 resident + 16 streamed encoder layers with dual-slot priming and pre-map `madvise` read-ahead on validated slices | **`1.17 s`** 2-color PNG smoke with all 30 Pixtral layers active and zero extra permanent device VRAM |

## 3. Verification Gates

- **Host CTests:** `84/84` PASS (`0` skipped), covering NemoChonk loaders, Strands, C4 scheduling, and recorded PyTorch parity.
- **Translated HIP & Synthetic Parity:** `18/18` suites PASS including `1,048,576`-position indexing, paged `100,003`-position attention, 9-row tails, and rollback.
- **ISA & Linked Metadata:** `0` spills / `0` scratch across all `934` Wave32 entries (`860` backend + `74` drafter) and `13,003` linked test kernel records.
- **Real-Silicon Live Checks:** `0` GPU test failures, bit-identical 262,144-vocab PPL (`11.13486` prose / `2.62746` code), `1/1` (`100K C1`) and `4/4` (`100K C4`) needle retrieval, Pixtral vision smoke (`1.17 s`), and strict tool calling (`1.93 s`).
