<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native Weights</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native 128 GiB UMA" width="716">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong><code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code></strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — running <strong>100% native weights</strong> with Pixtral vision active and <code>4 × 262K</code> context, beating stock lossy Q4 on every metric with <strong>4.2 GiB less RAM</strong>.
</p>

<p align="center">
  <a href="#real-silicon-benchmarks">Benchmarks</a> ·
  <a href="#whats-optimized">What's Optimized</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Nano 95B on AMD Strix Halo gfx1151 — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="AMD Strix Halo gfx1151: 100% Native Engine vs Community Stacks" width="100%">
</p>

---

## Hardware & Thermal Envelope Disclosure

> **Every benchmark below was measured on a compact mini-PC chassis with stock BIOS power/thermal limits and no software GPU clock cap:**
> - **Power/Clock profile:** `power_dpm_force_performance_level = auto`, stock mini-PC PPT envelope (`mclk 1,000 MHz`, `fclk 2,000 MHz`), unprivileged rootless Podman.
> - **Hardware & Runtime:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, `124 GiB` usable LPDDR5X-8000 UMA, `256 GB/s` bus), ROCm `10.2`, `4 × 262,144`-tok context, **Pixtral vision active**, **100% native** `BF16` + `MXFP8` + `MXFP4` weights (zero lossy Q4/EXL3 trunk).

---

## Real-Silicon Benchmarks

### Same-Hardware Head-to-Head (AMD Strix Halo gfx1151, 4 × 262K ctx, Pixtral vision)

| Metric | Stock Crucible (Lossy Q4) | This Engine (100% Native) | Delta |
| :--- | ---: | ---: | ---: |
| Cold Prefill (25.6K) | 2,880 tok/s | **2,999–3,018 tok/s** | **+4.1–4.8%** |
| Cold Prefill (100K) | 2,680 tok/s | **2,792 tok/s** | **+4.2%** |
| Decode C1 (Short) | 61.5–69.5 tok/s | **65.2–75.5 tok/s** | **+6.0–8.6%** |
| Decode C1 (100K) | 59.0 tok/s | **66.0 tok/s** *(75.7 alt)* | **+11.9–28.3%** |
| Decode C4 (Short) | 148.0 tok/s | **152.4–155.1 tok/s** | **+3.0–4.8%** |
| Decode C4 (100K, 4/4) | 128.0 tok/s | **138.0–144.9 tok/s** | **+7.8–13.2%** |
| Peak UMA Memory | ~75.0 GiB | **70.8 GiB** *(76.0 alt)* | **-4.2 GiB** |
| Fidelity & Kernels | Lossy Q4 | **100% Native · 0 spills / 932** | **Exact 262K PPL** |

*6.5K cold prefill: **2,916 tok/s** (stock range 2,580–2,880). Exact 262K PPL delta: **-0.044%** prose / **+0.116%** code.*<br>
*alt = resident-vision config (76.0 GiB): 17 s boot, 0.86 s vision, **75.7 tok/s** 100K C1, **144.9 tok/s** 100K C4 sum.*

### AMD Strix Halo Community Stacks (`Native` vs `Quantized`)

| Stack | Precision | Cold PP | C1 Decode | Notes & Source |
| :--- | :--- | ---: | ---: | :--- |
| **This Engine** | **Native** BF16+MXFP8/4 | **2,999–3,018** | **65.2–75.7** | 155.1 C4 · 70.8 GiB · Vision |
| llama.cpp Vulkan | **Native** BF16+MXFP4 | — | 20.2–22.2 | [Pondhouse](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) · **3.3× slower** |
| Stock Crucible | Quant Lossy Q4 | 2,580–2,880 | 61.5–69.5 | Same rig · 148.0 C4 |
| Strata Ultra | Quant Ultra/[FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon) | — | 41.8–42.8 | [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) · 65–68 GB |
| Gufo Loom | Quant UD-Q4_K_XL | 2,679 (32K) | 43.8–77.3 | [docs](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) · 201.9 C4 · 282.1 C8 |
| Strigid v0.7.0 | Quant IQ4_NL | 2,726 (32K) | 73.1–158.5 | [repo](https://github.com/strigid-ai/strigid) · 198.6 C4 · 214.4 C8 |
| SuperRoc v0.26.6 | Quant ROCmFP4 | 2,639 (32K) | 79.5–91.9 | [docs](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) · 98.6 C8 · 49.7 GiB |
| Crucible v0.62.0 | Quant EXL3 4–6b | 3,472 (16K) | 84.9–91.6 | [repo](https://github.com/jaedync/crucible-strix-halo) · 159.1 C4 · 205.9 C8 |

*All rates in tok/s (verified 2026-12-28). Gufo Loom reaches 2,966 tok/s at 0K and 67.6 tok/s at 131K. `vLLM` ROCm / `Halogen`: unsupported on RDNA 3.5 / Mistral 5.*<br>
*Also: Gufo Loom 58.7 GiB peak; Strigid 2,645 prefill at 100K; SuperRoc at 65K ctx; llama.cpp Vulkan is PR #35025.*

---

## What's Optimized

- **100% Native Ascending-K `128-bit` Grouped Strands:** Reversible lossless exponent/mantissa encoding preserves exact `BF16` and `MXFP8` weights (`-0.044%` prose / `+0.116%` code exact 262K PPL) while cutting decode latency `~5.0 ms/pass`, with compact `6,838 MB` GDP encoding and `144` VGPR / `6 KiB` LDS updates.
- **High-Reuse `256×128` Prefill Tile (`208–212` VGPRs):** Sustains **`3,018 tok/s`** cold prefill (`2,792` @ `100K`) on `256 GB/s` LPDDR5X-8000 UMA — outpacing quantized Gufo, Strigid, SuperRoc, and Stock Crucible Q4 at `25–100K`.
- **Fused Routing, Attention & Paired Index Scans:** Cuts 16–24 kernel launches per pass and halves `100K` index-key sweeps; half-SIMD DPP scale sharing cuts sparse MoE down-projection VGPRs (`177 → 174`) and buffer-load sites (`20 → 14`) with **`0` spills across `932` kernels**.
- **Confidence-Gated Bounded C4 Speculation (`C4Budget`):** Accounts in fifths of a row (`5 × total_rows <= 44 × passes`), locking into the optimal `7.6–8.5 rows/pass` band (`~50.7 ms/pass`) instead of over-drafting.
- **Hybrid 14-Resident + 16-Streamed Pixtral Vision:** Holds peak `4 × 262K` UMA footprint to **`70.78 GiB`** (`-4.2 GiB` vs lossy Q4, `53.65 GiB` free) while priming the first streamed layer during the resident prefix ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start

Requires AMD Strix Halo (`gfx1151`, `96–128 GiB` UMA), ROCm `10.2` (`/dev/kfd`, `/dev/dri`), rootless Podman, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included).

```bash
# 1. Verify SHA256SUMS and build the container image (add --tests for the GPU test + PPL image)
TAG=localhost/mistral5-nano-gfx1151:latest BUILD_JOBS=4 ./build_fedora.sh

# 2. Serve 100% native weights with 4×262K context and Pixtral vision
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:latest \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` isolation, the `11/11` GPU kernel test suite, and the exact 262,144-vocab PPL check.

---

## License & Attribution

- **Engine Upstream:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (`Crucible v0.58.0`, Copyright 2026 jaedync). Third-party attributions are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model Weights:** Not included — download official weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and upstream (`jaedync/crucible-strix-halo`) under Apache-2.0 Section 4(c)–(d).
