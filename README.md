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
  <img src="assets/vs_stacks.svg" alt="Measured Throughput: This Engine (100% Native) vs Stock Crucible (Lossy Q4)" width="100%">
</p>

---

## Hardware & Thermal Envelope Disclosure

> **Every benchmark below was measured on a compact mini-PC chassis with stock BIOS power/thermal limits and no software GPU clock cap:**
> - **Power/Clock profile:** `power_dpm_force_performance_level = auto`, stock mini-PC PPT envelope (`mclk 1,000 MHz`, `fclk 2,000 MHz`), unprivileged rootless Podman.
> - **Hardware & Runtime:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, `124 GiB` usable LPDDR5X-8000 UMA, `256 GB/s` bus), ROCm `10.2`, `4 × 262,144`-tok context, **Pixtral vision active**, **100% native** `BF16` + `MXFP8` + `MXFP4` weights (zero lossy Q4/EXL3 trunk).

---

## Real-Silicon Benchmarks

Measured live on **AMD Strix Halo `gfx1151` (`124 GiB` UMA, ROCm `10.2`, `4 × 262K` ctx, Pixtral vision)** on 2026-12-28 (rates in **tok/s**):

| Stack / Engine | Weight Fidelity | Cold PP (`6.5K` / `25.6K` / `51.2K`) | Decode `C1` (`Prose` / `Code`) | Decode `C4` (`Short`) | `100K` `C1` / `C4` TG | Peak UMA / Quality |
|---|---|---:|---:|---:|---:|---|
| **This Engine (Hybrid Vision)** | **`[100% NATIVE]`** | **`2,916` / `2,999–3,018` / `2,890`** | **`65.2–66.3` / `70.6`** | **`152.4` (`155.1` dec)** | **`66.0` / `138.0 agg` (`4/4` needles)** | **`70.8 GiB` (`-4.2 GiB` vs Q4) · `-0.044% / +0.116%` 262K PPL · `0` spills (`932` kernels)** |
| **This Engine (Resident-Vision Alt)** | **`[100% NATIVE]`** | `2,817` / `2,993` / `2,881` | `63.5` / **`71.7–73.3`** | `149.7` (`153.4` dec) | **`75.7` (`True`) / `144.9 sum`** | `76.0 GiB` · `17 s` boot · `0.86 s` vision · `11/11` GPU tests PASS |
| **Stock Crucible (Lossy Q4)** | **`[QUANTIZED Q4]`** | `2,580` / `2,880` / `2,830` | `61.5` / `69.5` | `148.0` | `59.0` / `128.0` | `~75.0 GiB` · **Beaten on 100% of metrics at native precision** |
| `jaedync/crucible-strix-halo v0.62` | **`[QUANTIZED EXL3]`** | `3,472` (`16K`) | `84.9–91.6` | `205.9` (`C8`) | — | Lossy 4–6 bit EXL3 trunk (not native weights) |
| `llama.cpp` (ROCm / Vulkan) | `[NATIVE / QUANT]` | `~600–900` | `~20–22` | `~35–45` | — | **3×–4× slower** than this native engine |
| `vLLM` ROCm / `Halogen` | `[100% NATIVE]` | Unsupported | — | — | — | RDNA 3.5 FlashAttention hangs / no Mistral 5 support |

*`100K` prefill: **`2,792 tok/s`** C1 (`+4.2%` vs Q4) and **`2,790 tok/s`** C4 (`+3.7%` vs Q4). Generative scoring PASS (`0.9949 / 0.0247` in `0.37 s`); hybrid vision `1.19–1.68 s`; `53.65 GiB` UMA free at peak.*

---

## What's Optimized

- **100% Native Ascending-K `128-bit` Grouped Strands:** Reversible lossless exponent/mantissa encoding preserves exact `BF16` and `MXFP8` weights (`-0.044%` prose / `+0.116%` code exact 262K PPL) while cutting decode latency `~5.0 ms/pass`, with compact `6,838 MB` GDP encoding and `144` VGPR / `6 KiB` LDS updates.
- **High-Reuse `256×128` Prefill Tile (`208–212` VGPRs):** Sustains **`3,018 tok/s`** cold prefill on `256 GB/s` LPDDR5X-8000 UMA and fuses partial prompt panels cleanly.
- **Fused Routing, Attention & Paired Index Scans:** Cuts 16–24 kernel launches per pass and halves `100K` index-key sweeps; half-SIMD DPP scale sharing cuts sparse MoE down-projection VGPRs (`177 → 174`) and buffer-load sites (`20 → 14`) with **`0` spills across `932` kernels**.
- **Confidence-Gated Bounded C4 Speculation (`C4Budget`):** Accounts in fifths of a row (`5 × total_rows <= 44 × passes`), locking into the optimal `7.6–8.5 rows/pass` band (`~50.7 ms/pass`) instead of over-drafting.
- **Hybrid 14-Resident + 16-Streamed Pixtral Vision:** Holds peak `4 × 262K` UMA footprint to **`70.78 GiB`** (`-4.2 GiB` vs lossy Q4) while priming the first streamed layer during the resident prefix ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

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
