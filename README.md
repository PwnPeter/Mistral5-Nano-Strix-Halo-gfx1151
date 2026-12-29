<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native Weights</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native 128 GiB UMA" width="716">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong><code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code></strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — running <strong>100% native weights</strong> with Pixtral vision active (<code>1.17 s</code>), <code>4 × 262K</code> context, and <code>0</code> spills across <code>934</code> Wave32 kernels, crushing external native stacks and beating stock lossy Q4 on every metric.
</p>

<p align="center">
  <a href="#real-silicon-benchmarks">Benchmarks</a> ·
  <a href="#whats-new-in-v110">What's New in v1.1.0</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Nano 95B on AMD Strix Halo gfx1151 — v1.1.0 Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="AMD Strix Halo gfx1151: 100% Native Engine v1.1.0 vs Community Stacks (2026-12-29)" width="100%">
</p>

---

## Hardware & Thermal Envelope Disclosure

> **Every benchmark below was measured on a compact mini-PC chassis with stock BIOS power/thermal limits and no software GPU clock cap:**
> - **Power/Clock profile:** `power_dpm_force_performance_level = auto`, stock mini-PC PPT envelope (`mclk 1,000 MHz`, `fclk 2,000 MHz`), unprivileged rootless Podman.
> - **Hardware & Runtime:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, `124 GiB` usable LPDDR5X-8000 UMA, `256 GB/s` bus), ROCm `10.2`, `4 × 262,144`-tok context, **Pixtral vision active (`1.17 s`)**, **100% native** `BF16` + `MXFP8` + `MXFP4` weights (zero lossy Q4/EXL3 trunk), bit-identical 262,144-vocab PPL (`11.13486` prose / `2.62746` code), `0` GPU test failures, `0` spills / `0` private scratch across `934` Wave32 kernels.

---

## Real-Silicon Benchmarks

All `This Engine (v1.1.0)` figures below were measured live on the exact `v1.1.0` commit on isolated `gfx1151` silicon.

### Same-Hardware Head-to-Head (AMD Strix Halo gfx1151, 4 × 262K ctx, Pixtral vision)

| Metric | Stock Crucible (Lossy Q4) | This Engine v1.1.0 (100% Native) | Delta |
| :--- | ---: | ---: | ---: |
| Cold Prefill (6.5K) | 2,580.0 tok/s | **2,897.8 tok/s** | **+12.3%** |
| Cold Prefill (25.6K) | 2,880.0 tok/s | **2,965.3 tok/s** | **+3.0%** |
| Cold Prefill (51.2K) | 2,830.0 tok/s | **2,874.4 tok/s** | **+1.6%** |
| Cold Prefill (100K C1) | 2,680.0 tok/s | **2,770.4 tok/s** | **+3.4%** |
| Cold Prefill (100K C4) | 2,690.0 tok/s | **2,777.0 tok/s** | **+3.2%** |
| Decode C1 (Short Prose) | 61.5 tok/s | **65.3 tok/s** | **+6.1%** |
| Decode C1 (Short Code) | 69.5 tok/s | **70.7 tok/s** | **+1.8%** |
| Decode C1 (100K, needle) | 59.0 tok/s | **73.8 tok/s** | **+25.1%** |
| Decode C4 (Short) | 148.0 tok/s | **154.0 tok/s** | **+4.1%** |
| Decode C4 (100K, 4/4) | 128.0 tok/s | **139.4 tok/s** | **+8.9%** |
| Startup & Vision | 25 s boot | **21 s boot · 1.17 s vision** | **3.1 s encode** |
| Fidelity & Kernels | Lossy Q4 | **100% Native · 0 spills / 934** | **Exact 262K PPL** |

<sub>*Short C1 low-effort decode: **75.6 tok/s** (81.9 peak). Short C4 decode-only: **156.7 tok/s**. 100K C4 summed stream rate: **146.0 tok/s** (4/4 needles). Tools smoke: **1.93 s**.*<br>
*Exact 262K PPL: **11.13486** prose / **2.62746** code (bit-identical to reference). `v1.1.0` jumps **+11.8%** at 100K C1 vs `v1.0.0` (73.8 vs 66.0).*</sub>

### AMD Strix Halo Community Stacks (`Native` vs `Quantized`, verified 2026-12-29)

| Stack | Precision | Cold PP | C1 Decode | Notes & Source |
| :--- | :--- | ---: | ---: | :--- |
| **This Engine v1.1.0** | **Native** BF16+MXFP8/4 | **2,965** | **73.8** | 154.0 C4 · 1.17 s vision · 0 spills |
| libosmos v0.39.0 | **Native** BF16+MXFP4 | 1,921 | 57.6 | [repo](https://github.com/mrsirg97-rgb/libosmos) · 115.0 C4 · 62.3 code |
| llama.cpp Vulkan | **Native** BF16+MXFP4 | — | 22.2 | [Pondhouse](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) · 20.2 AR · PR #35025 |
| Stock Crucible | Quant Lossy Q4 | 2,880 | 61.5–69.5 | Same rig · 59.0 @ 100K · 148.0 C4 |
| Strata v0.2.44 | Quant Ultra/[FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon) | — | 41.8–42.8 | [Strata](https://github.com/Niko1221/Strata) · [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) |
| Gufo v0.45.0 Loom | Quant UD-Q4_K_XL | 2,679 | 68.4–77.3 | [docs](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) · 201.9 C4 · 282.1 C8 |
| SuperRoc v0.27.2 | Quant ROCmFP4 | 2,639 | 79.5–91.9 | [docs](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) · 65K ctx · Pixtral |
| Crucible v0.63.0 | Quant EXL3 full-k54 | 3,472 | 84.9–91.6 | [repo](https://github.com/jaedync/crucible-strix-halo) · 159.1 C4 · 205.9 C8 |
| Strigid v0.7.1 | Quant IQ4_NL | 2,839 | 94.9–121.3 | [report](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md) · 184.5 C4 · 220.8 C8 |

<sub>*All rates in tok/s (verified 2026-12-29). Prefill depths: This Engine 25.6K (2,770 @ 100K), libosmos 4K (1,664 @ 128K), Strigid 8K (2,654 @ 100K), Crucible 16K, Gufo/SuperRoc 32K.*<br>
*This Engine v1.1.0 is **+54.4% faster in prefill**, **+28.1% faster in C1 decode**, and **+33.9% faster in C4** than external native `libosmos v0.39.0`. `vLLM` ROCm / `Halogen`: unsupported on RDNA 3.5 / Mistral 5.*</sub>

---

## What's New in v1.1.0

- **Register-Bounded Routed Up-Projection Decode:** Splits the 8-column routed up-projection into two halves with identical dot order, cutting VGPR pressure across widths 6–16 (`169 → 116` at width 6, `225 → 214` at width 16) with **`0` spills / `0` scratch across `934` Wave32 kernels**.
- **Parallel Exact Long-Context DSA Selection (`73.78 tok/s` at `100K C1`):** Vectorized 4-score/lane split histogram scan (`40 → 10` stripes per 10K split) with single-workgroup resolution and stable tie ordering jumps `100K C1` **`+11.8%` vs v1.0.0** (`+25.1%` vs Stock Q4, `needle=True`).
- **Low-Barrier Prefill Panels & Grouped Causal Bounds:** Cuts emission barriers (`32/64 → 4`) on 16K/32K prefill panels and shares grouped causal bounds across ragged index scorers (`69` VGPRs), sustaining `2,965.3` (`25.6K`) and `2,770.4` (`100K`) cold prefill.
- **Fast Complete-Group Lossless MXFP8 Packing (`3.1 s` Encode / `21 s` Boot):** Fused 32-value group rounding and symbol counting write upload buffers directly from checked shard reads while keeping bit-identical 262,144-vocab PPL (`11.13486` prose / `2.62746` code).
- **Dual-Slot Pre-Advised Hybrid Pixtral Vision (`1.17 s`):** Primes streamed vision slices with `madvise` before mapping across the 14-resident + 16-streamed encoder layout with all 30 layers active ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start

Requires AMD Strix Halo (`gfx1151`, `96–128 GiB` UMA), ROCm `10.2` (`/dev/kfd`, `/dev/dri`), rootless Podman, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included).

```bash
# 1. Verify SHA256SUMS and build the v1.1.0 container image (add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.1.0 BUILD_JOBS=4 ./build_fedora.sh

# 2. Serve 100% native weights with 4×262K context and Pixtral vision
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.1.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, GPU kernel tests, and the exact 262,144-vocab PPL check.

---

## License & Attribution

- **Engine Upstream:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (`Crucible v0.58.0`, Copyright 2026 jaedync). Third-party attributions are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model Weights:** Not included — download official weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and upstream (`jaedync/crucible-strix-halo`) under Apache-2.0 Section 4(c)–(d).
