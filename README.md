<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — keeping <strong>100% native weights</strong>, Pixtral vision active (1.17 s), 4 × 262K context, and zero spills across 934 kernels while outperforming every external native stack and beating stock lossy Q4 across the board.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Nano 95B on AMD Strix Halo gfx1151 — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Single-User Decode on AMD Strix Halo gfx1151 (256 GB/s UMA)" width="100%">
</p>

---

## Hardware & Thermal Disclosure

> **Every benchmark below was measured on a compact mini-PC with stock BIOS power/thermal limits and no software clock cap:**
> - **Hardware:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 124 GiB usable LPDDR5X-8000 UMA, **256 GB/s**), `power_dpm_force_performance_level = auto`, rootless Podman.
> - **Runtime & fidelity:** ROCm 10.2, 4 × 262K context, **100% native** BF16 + MXFP8 + MXFP4 weights (no lossy Q4/EXL3 trunk), **Pixtral vision active (1.17 s)**, exact 262K-vocab PPL (11.13486 prose / 2.62746 code), zero spills across 934 kernels.

---

## Benchmarks

### Same-Machine Comparison (AMD Strix Halo `gfx1151` · 4 × 262K Context)

| Task | This Engine (Native) | Stock Crucible (Q4) | vs Stock |
| :--- | ---: | ---: | ---: |
| Prompt 6.5K | **2,898 tok/s** | 2,580 tok/s | **+12.3%** |
| Prompt 25K | **2,965 tok/s** | 2,880 tok/s | **+3.0%** |
| Prompt 51K | **2,874 tok/s** | 2,830 tok/s | **+1.6%** |
| Prompt 100K | **2,770 tok/s** | 2,680 tok/s | **+3.4%** |
| Decode (1 user) | **65.3 tok/s** | 61.5 tok/s | **+6.1%** |
| Decode Code | **70.7 tok/s** | 69.5 tok/s | **+1.8%** |
| 100K Context (1 user) | **73.8 tok/s** | 59.0 tok/s | **+25.1%** |
| Decode (4 users) | **154.0 tok/s** | 148.0 tok/s | **+4.1%** |
| 100K Context (4 users) | **139.4 tok/s** | 128.0 tok/s | **+8.9%** |
| Vision | **1.17 s** | — | Active |
| Cold Boot | **21 s** | 25 s | **-16%** |

<sub>*Low-effort single-user decode reaches 75.6 tok/s (81.9 peak). 100K 4-user needle recall: 4/4 PASS. MXFP8 lossless encode: 3.1 s · zero spills across 934 Wave32 kernels.*</sub>

### Same-GPU Community Stacks (AMD Strix Halo `gfx1151 · 256 GB/s`)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine** | **100% Native** | **2,965 tok/s** | **73.8 tok/s** | **154.0 tok/s** |
| [libosmos v0.39.0](https://github.com/mrsirg97-rgb/libosmos) | 100% Native | 1,921 tok/s | 57.6 tok/s | 115.0 tok/s |
| [llama.cpp Vulkan](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) | 100% Native | — | 22.2 tok/s | — |
| Stock Crucible | Quant Q4 | 2,880 tok/s | 69.5 tok/s | 148.0 tok/s |
| [Strata v0.2.44](https://github.com/Niko1221/Strata) | Quant FITQ2 | — | 42.8 tok/s | — |
| [Gufo v0.45.0](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) | Quant Q4_K_XL | 2,679 tok/s | 77.3 tok/s | 201.9 tok/s |
| [SuperRoc v0.27.2](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) | Quant FP4 | 2,639 tok/s | 91.9 tok/s | — |
| [Crucible v0.63.0](https://github.com/jaedync/crucible-strix-halo) | Quant EXL3 | 3,472 tok/s | 91.6 tok/s | 159.1 tok/s |
| [Strigid v0.7.1](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md) | Quant IQ4_NL | 2,839 tok/s | 121.3 tok/s | 184.5 tok/s |

<sub>*Verified 2026-12-29 on AMD Strix Halo `gfx1151` (256 GB/s UMA). Compared to external native `libosmos v0.39.0`, this engine is **+54% faster in prompt**, **+28% faster in 1-user decode**, and **+34% faster in 4-user decode**. Strata benchmark source: [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon). `vLLM` ROCm / `Halogen`: unsupported on RDNA 3.5 / Mistral 5.*</sub>

---

## Key Optimizations

- **Register-Bounded Routed Up-Projection Decode:** Splits the 8-column routed up-projection into two exact halves, cutting VGPR pressure (169 → 116 at width 6) with zero spills and zero private scratch across all 934 Wave32 kernels.
- **Parallel Exact Long-Context DSA Selection:** Vectorized split histogram scan with single-workgroup resolution drives 100K single-user decode to **73.8 tok/s** (+25.1% over stock Q4, needle recall PASS).
- **Low-Barrier Prefill Panels & Grouped Causal Bounds:** Reduces emission barriers (32/64 → 4) on 16K/32K prefill panels, sustaining 2,965 tok/s (25K) and 2,770 tok/s (100K) cold prompt speed.
- **Fast Lossless MXFP8 Packing (3.1 s Encode / 21 s Boot):** Fused 32-value group rounding writes upload buffers directly with bit-identical 262K-vocab perplexity.
- **Hybrid Pre-Advised Pixtral Vision (1.17 s):** Primes streamed vision slices with `madvise` across the 14-resident + 16-streamed encoder layout with all 30 layers active ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start

Requires AMD Strix Halo (`gfx1151`, 96–128 GiB UMA), ROCm 10.2 (`/dev/kfd`, `/dev/dri`), rootless Podman, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included).

```bash
# 1. Verify SHA256SUMS and build the container image (add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.1.1 BUILD_JOBS=4 ./build_fedora.sh

# 2. Serve 100% native weights with 4×262K context and Pixtral vision
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.1.1 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, GPU kernel tests, and the exact 262K-vocab PPL check.

---

## License & Attribution

- **Engine Upstream:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (`Crucible v0.58.0`, Copyright 2026 jaedync). Third-party attributions are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model Weights:** Not included — download official weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and upstream (`jaedync/crucible-strix-halo`) under Apache-2.0 Section 4(c)–(d).
