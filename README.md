<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native Weights</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native 128 GiB UMA" width="676">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong><code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code></strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — running <strong>100% native weights</strong> with Pixtral vision active and <code>4 × 262K</code> context, beating stock lossy Q4 on every metric with <strong>-4.2 GiB less RAM</strong>.
</p>

<p align="center">
  <a href="#real-silicon-benchmarks">Benchmarks</a> ·
  <a href="#whats-optimized">What's Optimized</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#upstream--license">License</a>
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

Measured live on **AMD Strix Halo `gfx1151` (`124 GiB` UMA, ROCm `10.2`, `4 × 262K` ctx, Pixtral vision)** vs verified Strix Halo community stacks on 2026-12-28 (rates in **tok/s**):

| Stack / Engine & Source | Weight Fidelity | Cold PP (`tok/s`) | Decode `C1` (`tok/s`) | Concurrency (`tok/s`) | Memory / Quality Notes |
|---|---|---:|---:|---:|---|
| **This Engine (Hybrid Vision)** | **`[100% NATIVE]`** | **`2,916` (`6.5K`) · `2,999–3,018` (`25.6K`) · `2,792` (`100K`)** | **`65.2–75.5`** (`66.0` @ `100K` · **`75.7`** resident alt) | **`152.4–155.1` C4** · **`138.0–144.9` @ `100K` (`4/4`)** | **`70.8 GiB` peak (`-4.2 GiB` vs Q4) · `-0.044% / +0.116%` 262K PPL · `0` spills / `932` kernels · Pixtral vision** |
| **`llama.cpp` Vulkan** ([Pondhouse](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark), PR `#35025`) | **`[100% NATIVE]`** (BF16+MXFP4) | — | `20.2` plain · `22.2` MTP2 | — | **Our native engine is `3.3×` faster** |
| **Stock Crucible** (Same hardware) | **`[QUANTIZED]`** (Lossy Q4) | `2,580–2,880` (`2,680` @ `100K`) | `61.5–69.5` (`59.0` @ `100K`) | `148.0` C4 (`128.0` @ `100K`) | `~75.0 GiB` · **Beaten on 100% of metrics at native precision** |
| **`Strata` Ultra** ([zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon)) | **`[QUANTIZED]`** (Ultra / FITQ2) | — | `41.8–42.8` | — | `65–68 GB` RAM (`1M` ctx) |
| **`Gufo` Loom** ([gufo-org/gufo](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md)) | **`[QUANTIZED]`** (`UD-Q4_K_XL`) | `2,966` (`0K`) · `2,679` (`32K`) | `43.8` AR · `68.4–77.3` MTP (`67.6` @ `131K`) | `201.9` C4 · `282.1` C8 | `58.7 GiB` peak; beaten on `25–32K` & `100K` PP by our native build |
| **`Strigid v0.7.0`** ([strigid-ai/strigid](https://github.com/strigid-ai/strigid)) | **`[QUANTIZED]`** (`IQ4_NL` dense) | `2,708–2,726` (`2,645` @ `100K`) | `73.1` AR · `101.8–158.5` MTP | `198.6` C4 · `214.4` C8 | Gufo fork (`IQ4_NL` lossy); beaten on `25–32K` & `100K` PP by our native build |
| **`SuperRoc v0.26.6`** ([kingjones30/superroc](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md)) | **`[QUANTIZED]`** (`ROCmFP4`) | `2,639` (`16K–32K`) | `79.5–91.9` | `82.7–98.6` C8 | `49.7 GiB` quantized (`65K` ctx) |
| **`Crucible v0.62.0`** ([jaedync/crucible-strix-halo](https://github.com/jaedync/crucible-strix-halo)) | **`[QUANTIZED]`** (`EXL3` 4–6b) | `3,472` (`16K`) | `84.9–91.6` | `159.1` C4 · `205.9` C8 | Lossy `EXL3` trunk (`< 55 GiB` idle) |

*Resident-vision alternate config (`100%` native, `76.0 GiB`): `17 s` boot, `0.86 s` vision, **`75.7 tok/s`** `100K` C1 (`True`), **`144.9`** `100K` C4 sum. `vLLM` ROCm / `Halogen`: unsupported on RDNA 3.5 / Mistral 5.*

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

## Upstream & License

- **Engine:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (`Crucible v0.58.0`, Copyright 2026 jaedync). Third-party attributions are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model Weights:** Not included — download official weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
- **License:** **Apache License 2.0** ([`LICENSE`](LICENSE)).
