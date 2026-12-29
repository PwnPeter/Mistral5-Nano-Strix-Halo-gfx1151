# Architecture — Mistral 5 Nano 95B on AMD Strix Halo (`gfx1151`, v1.2.0)

**Target:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` · **Silicon:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, Wave32, 128 GiB LPDDR5X-8000 UMA) · **Runtime:** ROCm 10.2 · **Weights:** 100% Native (`BF16` + `MXFP8` + `MXFP4`) · **Vision:** Pixtral active (all 30 encoder layers)

## 1. Weight Representation & Zero-Loss Packing

- **100% Native Target Fidelity:** Every target tensor retains the exact official `BF16`, `MXFP8`, and routed `MXFP4` checkpoint values and scales. Replacement lossy quantizations for target weights are rejected at load time.
- **Ascending-K `128-bit` Grouped Strands:** Reversible lossless exponent/mantissa encoding preserves exact `BF16` and `MXFP8` weights (`11.13486` prose / `2.62746` code exact 262,144-vocab PPL, bit-identical to reference) while lowering decode bandwidth and pass latency.
- **Complete-Group MXFP8 Encoding & Loader Hygiene (`3.2 s` encode / `+5.2 GiB` free RAM):** Single-branch complete-group MXFP8 encoding, overwrite-only BF16/FP32 scale staging, and a post-load `malloc_trim(0)` release staging buffers cleanly, retaining **`45.9 GiB`** free UMA RAM after boot and **`40.4 GiB`** free after `4 × 100K` (`+5.2 GiB` vs v1.1).

## 2. `gfx1151` Wave32 Kernel Optimizations (v1.2.0)

All **934 Wave32 kernels** in `libcrucible_nemochonk.so` compile cleanly with **`0` VGPR spills, `0` SGPR spills, `0` private scratch bytes, and no dynamic stack**.

| Subsystem | Optimization | Verified Effect |
|---|---|---|
| **Causal Prefill Index Scoring** (`dsa_index.h`, `native_prefill.h`) | Early exit for fully invisible `16 × 256` causal blocks (skipping 512 Wave32 WMMA instructions) while retaining 4 query tiles, 116 VGPRs, and `16,640 B` LDS; grouped index-weight LDS cut to `8–16 KiB` (`69` VGPRs) | New all-time native prompt records across all 5 lengths: **`3,012.8 tok/s`** (`3,032.6` peak) at `25.6K`, **`2,925.7`** at `6.5K`, **`2,905.2`** at `51.2K`, **`2,806.3`** at `100K C1`, **`2,813.7`** at `100K C4` |
| **Exact Long-Context DSA Selection** (`dsa_select.h`, `native_select.h`) | 4-copy striped histograms (`257`-word pitch, 4× lower same-address atomic contention) + up to 8-wavefront parallel disjoint winner copies with stable tie-preserving fallback | **`142.09 tok/s` agg (`149.20` stream sum, `4/4` needles)** at `100K C4` (`+2.0%` vs v1.1) and **`70.42 tok/s` (`needle=True`)** at `100K C1` (`+19.4%` vs Stock Q4) |
| **Routed Up-Projection & Exact Head Readout** (`native_decode.h`, `head_screen.h`) | Register-bounded split 8-column routed up-projection (`116–214` VGPRs across widths `6–16`) + ballot-gated empty-group bypass avoiding `4 KiB` LUT reads in exact vocabulary readout | **`65.34`** prose / **`70.75`** code / **`75.68`** (`82.0` peak) low-effort C1; **`154.26 agg / 156.95 decode tok/s`** Short C4 (`0` spills) |
| **Parallel Pixtral Reader Pool** (`vision_gpu.h`, `weights.h`) | 1 producer + 3 helper threads stream 112 reads across 32 phases into dual credit-protected mapped slots (`2 × 109 MB` lazy mappings) covering all 30 encoder layers | **`1.55 s`** 2-color PNG smoke with all 30 Pixtral layers active and zero extra permanent device VRAM |

## 3. Verification Gates

- **Host CTests & Static Checks:** `84/84` CTests (`0` skipped, including all 22 NemoChonk cases and recorded PyTorch parity) + `108` repository invariant checks + `2,387` offline Rust server tests (`0` ignored).
- **Translated HIP & Synthetic Parity:** `18/18` suites PASS including `1,048,576`-position indexing, paged `100,003`-position attention, `513`-query ragged causal blocks, `C1` (`2,162,893` exact bytes) & `C4` (`2,293,980` exact bytes) cross-mask parity, and rollback.
- **ISA & Linked Metadata:** `0` spills / `0` scratch across all `934` Wave32 entries (`860` backend + `74` drafter) and `13,003` linked test kernel records across 28 test executables.
- **Real-Silicon Live Checks:** `0` GPU test failures, bit-identical 262,144-vocab PPL (`11.13486` prose / `2.62746` code), `1/1` (`100K C1`) and `4/4` (`100K C4`) needle retrieval, Pixtral vision smoke (`1.55 s`), and strict tool calling (`1.91 s`).
