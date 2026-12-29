<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — keeping <strong>100% native weights</strong>, Pixtral vision active (1.55 s), 4 × 262K context, and zero spills across 934 kernels while surpassing <strong>3,013 tok/s</strong> cold prompt speed (3,033 peak) and <strong>2,806 tok/s</strong> at 100K native.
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
> - **Runtime & fidelity:** ROCm 10.2, 4 × 262K context, **100% native** BF16 + MXFP8 + MXFP4 weights (no lossy Q4/EXL3 trunk), **Pixtral vision active (1.55 s)**, exact 262K-vocab PPL (11.13486 prose / 2.62746 code), zero spills across 934 kernels, **40.4 GiB free RAM** after 4 × 100K (+5.2 GiB vs v1.1).

---

## Benchmarks

### Same-Machine Comparison (AMD Strix Halo `gfx1151` · 4 × 262K Context)

| Task | This Engine (Native) | Stock Crucible (Q4) | vs Stock |
| :--- | ---: | ---: | ---: |
| Prompt 6.5K | **2,926 tok/s** | 2,580 tok/s | **+13.4%** |
| Prompt 25.6K | **3,013 tok/s** | 2,880 tok/s | **+4.6%** |
| Prompt 51.2K | **2,905 tok/s** | 2,830 tok/s | **+2.7%** |
| Prompt 100K | **2,806 tok/s** | 2,680 tok/s | **+4.7%** |
| Prompt 100K (4 users) | **2,814 tok/s** | — | Native record |
| Decode (1 user) | **65.3 tok/s** | 61.5 tok/s | **+6.2%** |
| Decode Code | **70.8 tok/s** | 69.5 tok/s | **+1.8%** |
| 100K Context (1 user) | **70.4 tok/s** | 59.0 tok/s | **+19.4%** |
| Decode (4 users) | **154.3 tok/s** | 148.0 tok/s | **+4.2%** |
| 100K Context (4 users) | **142.1 tok/s** | 128.0 tok/s | **+11.0%** |
| Vision | **1.55 s** | — | Active |
| Cold Boot | **27 s** | 25 s | 3.2 s encode |

<sub>*Prompt 25.6K peaks at 3,033 tok/s (6.5K: 2,930 · 51.2K: 2,924). Low-effort single-user decode reaches 75.7 tok/s (82.0 peak); 4-user 100K stream sum is 149.2 tok/s with 4/4 needles PASS (100K C1 needle PASS). Strict tools smoke: 1.91 s · free RAM: 45.9 GiB after boot / 40.4 GiB after 4×100K (+5.2 GiB vs v1.1) · zero spills across 934 Wave32 kernels.*</sub>

### Same-GPU Community Stacks (AMD Strix Halo `gfx1151 · 256 GB/s`)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine** | **100% Native** | **3,013 tok/s** | **70.8 tok/s** | **154.3 tok/s** |
| [libosmos v0.39.0](https://github.com/mrsirg97-rgb/libosmos) | 100% Native | 1,921 tok/s | 57.6 tok/s | 115.0 tok/s |
| [llama.cpp Vulkan](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) | 100% Native | — | 22.2 tok/s | — |
| Stock Crucible | Quant Q4 | 2,880 tok/s | 69.5 tok/s | 148.0 tok/s |
| [Strata v0.2.44](https://github.com/Niko1221/Strata) | Quant FITQ2 | — | 42.8 tok/s | — |
| [Gufo v0.45.0](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) | Quant Q4_K_XL | 2,679 tok/s | 77.3 tok/s | 201.9 tok/s |
| [SuperRoc v0.27.2](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) | Quant FP4 | 2,639 tok/s | 91.9 tok/s | — |
| [Crucible v0.63.0](https://github.com/jaedync/crucible-strix-halo) | Quant EXL3 | 3,472 tok/s | 91.6 tok/s | 159.1 tok/s |
| [Strigid v0.7.1](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md) | Quant IQ4_NL | 2,839 tok/s | 121.3 tok/s | 184.5 tok/s |

<sub>*Verified 2026-12-29 on AMD Strix Halo `gfx1151` (256 GB/s UMA). Compared to external native `libosmos v0.39.0`, this engine is **+56.8% faster in prompt**, **+22.9% faster in 1-user decode** (+13.6% on coding), and **+34.2% faster in 4-user decode** — while outperforming quantized `Strigid v0.7.1`, `Gufo v0.45.0`, and `SuperRoc v0.27.2` in cold prompt speed. Strata benchmark source: [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon). `vLLM` ROCm / `Halogen`: unsupported on RDNA 3.5 / Mistral 5.*</sub>

---

## Key Optimizations

- **Causal Block Skip in Prefill Index Scoring:** Skips fully invisible 16 × 256 causal blocks before issuing 512 Wave32 WMMA instructions, pushing cold native prompt throughput to **3,013 tok/s** (3,033 peak) at 25.6K, **2,806 tok/s** at 100K (1 user), and **2,814 tok/s** at 100K (4 users).
- **Striped Exact Histograms & Parallel Winner Merge:** Four padded histogram copies (257-word pitch) and 8-wavefront parallel disjoint winner copies drive 4-user 100K decode to **142.1 tok/s** (149.2 stream sum, 4/4 needles) and **70.4 tok/s** single-user 100K.
- **Compact Index Storage & Empty-Group Head Bypass:** Cuts grouped index-weight LDS to 8–16 KiB (69 VGPRs) and skips 4 KiB vocabulary lookup tables on empty groups via ballot gating, keeping zero spills across all 934 Wave32 kernels.
- **Loader Memory Hygiene (+5.2 GiB Free RAM):** Fill-free overwrite scale staging, single-branch complete-group MXFP8 encoding (3.2 s), and post-load heap trimming retain **45.9 GiB** free after boot and **40.4 GiB** free after 4 × 100K.
- **Parallel Pixtral Reader Pool (1.55 s Vision):** Producer + 3-helper reader pool feeds dual mapped slots across all 30 active encoder layers with zero extra permanent device VRAM ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start

Requires AMD Strix Halo (`gfx1151`, 96–128 GiB UMA), ROCm 10.2 (`/dev/kfd`, `/dev/dri`), rootless Podman, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included).

```bash
# 1. Verify SHA256SUMS and build the container image (add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.2.0 BUILD_JOBS=4 ./build_fedora.sh

# 2. Serve 100% native weights with 4×262K context and Pixtral vision
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.2.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, GPU kernel tests, and the exact 262K-vocab PPL check.

---

## License & Attribution

- **Engine Upstream:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (`Crucible v0.58.0`, Copyright 2026 jaedync). Third-party attributions are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model Weights:** Not included — download official weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and upstream (`jaedync/crucible-strix-halo`) under Apache-2.0 Section 4(c)–(d).
