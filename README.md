<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native · Hybrid · Vision">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — keeping <strong>100% native weights</strong>, Pixtral vision active (<strong>0.83 s</strong> Tree · <strong>0.87 s</strong> Hybrid · <strong>0.19 s</strong> warm), 4 × 262K context, <strong>38.6 GiB free RAM</strong> after 4 × 100K stress, and <strong>0 spills across 1,028 kernels</strong>. Features a <strong>zero-latency hybrid speculative stack (MTP ↔ DFlash-2 + CPU CopySuffix + live PromptViews)</strong> with <strong>0% switch tax</strong>, <strong>2,811 tok/s 100K PP</strong> (<strong>3,012 peak @ 25.6K</strong>), <strong>82.9 tok/s code</strong> (<strong>106.2 greedy JSON</strong> · <strong>193.6 CopySuffix edit</strong> · <strong>132.3 PromptViews</strong> · <strong>95.2 XGrammar JSON</strong>), <strong>168.2 tok/s C4</strong>, <strong>81.9 tok/s at 100K C1</strong>, <strong>72.6 tok/s sampled <code>top_p=0.95</code></strong>, and <strong>12/12 bit-exact 512-token parity</strong> vs autoregressive decode.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-speculation-mtp--dflash-2--copysuffix">Hybrid Speculation</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start-podman--docker">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Nano 95B on AMD Strix Halo gfx1151 — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Single-User Decode on AMD Strix Halo gfx1151 (256 GB/s UMA)" width="100%">
</p>

---

## Hardware & Precision Disclosure

> **Every benchmark below was measured on a compact mini-PC with stock BIOS power/thermal limits and no software clock cap:**
> - **Hardware:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs / 20 WGPs, 124 GiB usable LPDDR5X-8000 UMA, **256 GB/s**), `power_dpm_force_performance_level = auto`, rootless Podman. Higher-PPT desktop boards can achieve even higher prefill throughput.
> - **Runtime & fidelity:** ROCm 10.2, 4 × 262K context, **100% native** BF16 + MXFP8 + MXFP4 target weights (66.4 GiB base MTP / 69.4 GiB with DFlash-2; **38.6 GiB** free RAM after 4 × 100K stress), **Pixtral vision active** (0.83 s Tree / 0.87 s Hybrid / 1.32 s MTP cold; 0.67–0.72 s warm / 0.19 s no-think), exact 262K-vocab GPU PPL gate **PASS** (prose top-5 99.93%, code top-5 100.00%, code median KL 0.000333), **12/12 bit-exact 512-token parity** vs AR across MTP, DFlash-2 Linear, and DFlash-2 Tree, **15/15 bit-exact sampled parity** (`top_p`/`top_k`/`min_p`), **24/24** runnable GPU suites + **42/42** CTest host tests + **1,707/1,707** Rust unit tests + **108/108** static invariants passing, and **0 VGPR/SGPR spills & 0 scratch across 1,028 kernels**.

---

## Zero-Latency Hybrid Speculation (MTP ↔ DFlash-2 + CopySuffix)

A **zero-tax runtime arbiter** combines bounded CPU **CopySuffix** (`0.54 µs` median on 100K prompts) and live **PromptViews** with built-in **MTP-5** and optional **DFlash-2 / Spare-Row / Tree-DFlash2** (`--dflash`), staging hidden taps asynchronously with **0% switch tax** and **100% bit-identical output**:

| Regime | Active Drafter | Measured Throughput | Why It Wins |
| :--- | :--- | ---: | :--- |
| Code Editing & Refactoring | CPU CopySuffix + live PromptViews | **193.6 tok/s** (179.1 @ 12K · 132.3 numbered) | 0.54 µs bounded host copy + zero-alloc `OutputTail` prompt-view drafting |
| Structured JSON & Math | DFlash-2 / Spare-Row + XGrammar DFA | **106.2 JSON** · **95.2 schema** · **93.9 math** | Free spare-row 2nd-choice branches + cached XGrammar DFA masks |
| Reasoning `[THINK]` & Prose | Native MTP-5 | **71.1 tok/s** (73.4 peak) | Lower UMA traffic per step during free-form reasoning |
| Long Context (24K – 262K) | Automatic MTP Handoff | **81.9 tok/s** @ 100K C1 | Avoids wide-verify DSA 100K bandwidth penalty with 0% switch tax |
| Multi-User (4 Concurrent) | Batched MTP + 16/20-WGP ExpertQueue | **168.2 C4** · **159.8 sum @ 100K C4** | Saturates all 4 streams with 0-LDS-wait DPP/permlanex16 reductions |

---

## Benchmarks

### Same-Machine Comparison: This Engine (100% Native) vs Upstream Crucible Lossy Q4

| Task | This Engine (MTP) | This Engine (DFlash-2 Hybrid) | Upstream Crucible (Q4) |
| :--- | ---: | ---: | ---: |
| Prompt 25.6K | **2,978 tok/s** | 2,975 tok/s | 2,880 tok/s |
| Prompt 100K | **2,811 tok/s** | 2,772 tok/s | 2,680 tok/s |
| Decode (1 user) | **71.1 tok/s** | 69.4 tok/s | 61.5 tok/s |
| Decode Code | **82.9 tok/s** | 80.2 tok/s | 69.5 tok/s |
| Code Edit (CopySuffix) | **193.6 tok/s** | 191.7 tok/s | — |
| Greedy Code / JSON / Math | 105.1 / **106.2** / **93.9 tok/s** | **105.4** / 105.9 / 93.8 tok/s | — |
| Structured JSON (XGrammar) | **95.2 tok/s** | 94.4 tok/s | — |
| Sampled `top_p=0.95` (T=0.6) | **72.6 tok/s** | 72.5 tok/s | — |
| 100K Context (1 user) | **81.9 tok/s** | 81.9 tok/s | 59.0 tok/s |
| Decode (4 users) | **168.1 tok/s** | 168.0 tok/s | 148.0 tok/s |
| 100K Context (4 users) | 151.8 tok/s | **152.3 tok/s** | 128.0 tok/s |
| Vision (Pixtral 30L) | 1.32 s | **0.83 s** | — |
| Boot (warm cache) | **26 s** | 29 s | — |
| Exact 512-tok vs AR | **4/4 exact** | **8/8 exact** | — |

<sub>*Measured on the exact `v1.6.0` build at 4 × 262K with Pixtral vision active. Peaks: MTP hits 3,012 tok/s at 25.6K PP (51.2K: 2,868 · 4 × 100K agg: 2,814), 73.4 prose peak, 84.4 low-effort code peak, 168.2 tok/s C4 decode peak (165.4 wall agg), 4/4 100K C4 needles, 193.6 CopySuffix edit (179.1 @ 12.3K range · 132.3 numbered PromptViews), and 38.6 GiB free RAM post-4×100K; DFlash-2 Hybrid (Linear / Tree) hits 3,003 peak PP @ 25.6K, 168.0 / 168.2 C4 peak (165.1 / 165.2 wall agg), 159.8 / 158.6 4-stream 100K sum (4/4 needles on Tree), 0.87 s Linear / **0.83 s** Tree cold vision (0.67–0.71 s warm · 0.19 s no-think), 29 s warm boot (40–41 s cold NVMe after 4×100K cache eviction), and 4/4 exact 512-tok parity each (12/12 total vs AR). Sampled parity (seed=42, 15/15 bit-exact SHA-256 across all modes and vs v1.5.0): `top_p=0.95` T=1.0 hits 62.9 tok/s, T=0.6 hits 72.6 tok/s, `top_k=40 + top_p=0.95` hits 69.5 tok/s, pure `top_k=40` hits 61.3 tok/s. Plain AR reference: 40.8–42.2 tok/s.*</sub>

### Same-GPU Community Stacks (AMD Strix Halo `gfx1151 · 256 GB/s`)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (MTP)** | **100% Native** | **2,978 tok/s** | **82.9 tok/s** | **168.1 tok/s** |
| **This Engine (DFlash-2 Hybrid)** | **100% Native** | **2,975 tok/s** | **80.2 tok/s** | **168.0 tok/s** |
| [libosmos v0.39.2](https://github.com/mrsirg97-rgb/libosmos) | 100% Native | 1,921 tok/s | 63.8 tok/s | 136.9 tok/s |
| [llama.cpp Vulkan](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) | 100% Native | — | 22.2 tok/s | — |
| Upstream Crucible (Q4) | Quant Q4 | 2,880 tok/s | 69.5 tok/s | 148.0 tok/s |
| [Strata v0.2.44](https://github.com/Niko1221/Strata) | Quant FITQ2 | — | 42.8 tok/s | — |
| [Gufo v0.46.0](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) | Quant Q4_K_XL | 2,679 tok/s | 77.3 tok/s | 201.9 tok/s |
| [SuperRoc v0.26.6](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) | Quant FP4 | 2,639 tok/s | 91.9 tok/s | — |
| [Upstream Crucible v0.63.0](https://github.com/jaedync/crucible-strix-halo) | Quant EXL3 | 3,472 tok/s | 91.6 tok/s | 159.1 tok/s |
| [Strigid v0.8.0](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-31-strigid-v080-gfx1151-benchmark-results.md) | Quant IQ4_NL | 2,835 tok/s | 141.3 tok/s | 194.6 tok/s |

<sub>*Verified 2027-01-01 on AMD Strix Halo `gfx1151` (256 GB/s UMA). Versus external native `libosmos v0.39.2` (lossless BF16, 140W), this engine is **+55.0% faster in prompt**, **+29.9% faster in 1-user code decode** (and **+52.9% faster in prose**: 71.1 vs 46.5 tok/s, up to **193.6 tok/s** on CopySuffix code edits), and **+22.8% faster in 4-user decode** (168.1 vs 136.9 tok/s) — while beating quantized `Crucible v0.63.0 (EXL3)` in **4-user decode** (168.1 vs 159.1 tok/s), quantized `Gufo v0.46.0 (Q4_K_XL)` in **1-user decode** (82.9 vs 77.3 tok/s) and prompt, and quantized `Strigid v0.8.0 (IQ4_NL)` in **cold prompt** (2,978 / 2,811 @ 100K vs 2,835 / 2,657 @ 100K). On 256 GB/s UMA, lossy 4-bit trunks read fewer dense weight bytes per token and remain faster for pure single-stream decode when quantization is acceptable. Strata source: [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon).*</sub>

---

## Key Optimizations

- **Zero-LDS-Wait `gfx1151` DPP & `permlanex16` Reductions:** Replaces `__shfl_xor` cross-lane reductions with native RDNA3.5 `row_xmask` DPP and `permlanex16` across DSA, MoE router, draft shortlist, Pixtral vision (`PixtralWmmaKernel` 228 → 222 VGPR, `VisionPatchEmbed` 23 → 18 VGPR), and DFlash-2 (`TopKMerge` 21 → 16 VGPR, `LinearWalk` 45 → 40 VGPR), lifting C4 to **168.2 tok/s**, math **+1.6%**, and Pixtral vision to **0.83 s** (0.87 s Hybrid / 0.19 s warm).
- **Bounded CPU `CopySuffix` (`0.54 µs`) + Live `PromptViews` Fix:** Adds a per-request isolated, 0-sync-guarded suffix drafter (`K <= 7`, `0.54 µs` median on 100K adversarial prompts) and fixes live `PromptViews` on non-paused requests via zero-alloc `LookupIndex::OutputTail` — reaching **193.6 tok/s** on code edits (**179.1 tok/s** at 12.3K range) and **132.3 tok/s** on line-numbered code blocks.
- **Zero-Extra-DRAM Spare-Row DFlash-2 Packing (`0` Scratch):** Packs high-reach 2nd-choice lateral candidates (using a register-only `uint32_t` bitmask) into idle rows of native `DecodeWidth<R>` buckets (`M = 7→8, 9→10, 11→12, 13..15→16`) and extends best-first trees inside padded buckets with `12/12` `EXACT_512` parity.
- **XGrammar DFA Cache, Zen 5 AVX-512 Draft Quant & Rust SIMD:** Integrates upstream XGrammar DFA/parser reuse and configuration mask caching (**95.2 tok/s** strict JSON schema), flat CSR KV pool shrinking + Zen 5 AVX-512 draft head quantization, 16-byte SIMD JSON scanning, zero-alloc schema checks, and fast PIL PNG/GIF unpack.
- **2-Stage 1,536-Dim MTP Shortlist, Non-Temporal `LoadOnce` & RaBitQ `ScreenBoundKernel`:** Retains all prior lossless optimizations — 1,536-dim sign shortlist, `slc+dlc` non-temporal decode streaming, 2 MiB KFD huge-page guard, certified 0-ULP RaBitQ `top_p` / `top_k` sampling (**72.6 tok/s**), `16/20-WGP` CU-masked `ExpertQueue`, and **0 spills / 0 scratch across 1,028 kernels** ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start (Podman & Docker)

Requires AMD Strix Halo (`gfx1151`, 96–128 GiB UMA), ROCm 10.2 (`/dev/kfd`, `/dev/dri`), **Podman** (rootless) or **Docker**, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included). For DFlash-2 Hybrid mode, also download [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (1.84 GB).

```bash
# 1. Build the OCI container image (works with both Podman and Docker; add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.6.0 BUILD_JOBS=4 ./build_fedora.sh
# Docker alternative:
CONTAINER_ENGINE=docker TAG=mistral5-nano-gfx1151:v1.6.0 BUILD_JOBS=4 ./build_fedora.sh

# 2A. Rootless Podman — Default MTP mode (168.1 C4, 82.9 code, 193.6 edit, 66.4 GiB)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.6.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2B. Docker — Default MTP mode (add -v /path/to/dflash2:/dflash:ro and --dflash /dflash for Hybrid)
docker run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro mistral5-nano-gfx1151:v1.6.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2C. Zero-Latency DFlash-2 Hybrid (Podman or Docker: 168.2 C4 peak, 0.87 s Linear / 0.83 s Tree vision)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro -v /path/to/dflash2:/dflash:ro localhost/mistral5-nano-gfx1151:v1.6.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --dflash /dflash --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, all GPU kernel test suites, `EXACT_512` parity verification, and the exact 262K-vocab PPL gate.

---

## License & Attribution

- **Engine Upstream & MIT Adaptations:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0, Copyright 2026 jaedync), with MIT-licensed adaptations from [**strigid-ai/strigid**](https://github.com/strigid-ai/strigid) and [**gufo-org/gufo**](https://github.com/gufo-org/gufo). Full third-party notices and exact upstream commits are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model & Drafter Weights:** Not included — download official target weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional DFlash-2 drafter weights from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter**, upstream (`jaedync/crucible-strix-halo`), and MIT contributors (`strigid-ai/strigid`, `gufo-org/gufo`) under Apache-2.0 Section 4(c)–(d).
