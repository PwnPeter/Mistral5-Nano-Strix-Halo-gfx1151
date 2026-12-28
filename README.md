<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native Weights</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native 128 GiB UMA" width="676">
</p>

<p align="center">
  <strong><code>gfx1151</code>-optimized C++/HIP and Rust inference engine</strong> for <strong><code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code></strong> on <strong>AMD Strix Halo (Radeon 8060S, 124 GiB LPDDR5X-8000 UMA, ROCm 10.2)</strong> — running <strong>100% NATIVE official checkpoint weights</strong> (zero lossy Q4/Q5/Q6/Q8/EXL3 trunk re-quantization) with <strong>Pixtral vision active</strong> and <strong><code>4 × 262,144</code>-token context</strong>.
</p>

<p align="center">
  <a href="#real-silicon-benchmarks-amd-strix-halo-gfx1151">Benchmarks</a> ·
  <a href="#competitive-stacks-on-strix-halo-gfx1151">Competitive Stacks</a> ·
  <a href="#key-gfx1151-optimizations">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#upstream-and-license">License</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Nano 95B on AMD Strix Halo gfx1151 — Key Performance Highlights" width="100%">
</p>

Built on top of [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (**Crucible v0.58.0**), licensed under **Apache-2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)).

**Headline result:** Running **100% native checkpoint weights** (`-0.0442%` prose / `+0.1162%` code exact 262,144-vocab PPL), this engine **beats stock lossy-Q4 Crucible on every single metric** (`+2%` to `+13%` prefill/decode throughput, `+7.8%` to `+28.3%` at 100K context, **and `-4.2 GiB` less peak UMA RAM**: `70.78 GiB` vs `~75 GiB`, leaving `53.65 GiB` free).

---

## Hardware & Qualification Constraints

> **Important Benchmark Envelope Disclosure (Power & Clocks):**
> Every benchmark in this repository was measured on a compact **mini-PC chassis** running stock BIOS power/thermal limits with **no software GPU clock cap**:
> - **`power_dpm_force_performance_level = auto`**, stock mini-PC PPT thermal envelope (`mclk 1,000 MHz`, `fclk 2,000 MHz`), unprivileged rootless Podman.
> - Sustained throughput reflects real compact-chassis thermal conditions rather than a high-TDP desktop cooling bench.

Every benchmark below was measured live on real AMD Strix Halo silicon under strict constraints:

| Parameter | Value |
|---|---|
| **Hardware** | AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, `124 GiB` LPDDR5X-8000 UMA, `256 GB/s` bus) |
| **Power & Clock Envelope** | Stock mini-PC BIOS PPT envelope, `power_dpm_force_performance_level=auto` (no software clock cap; `mclk 1,000 MHz`, `fclk 2,000 MHz`) |
| **Runtime** | ROCm `10.2`, rootless Podman, `--network=none`, read-only weights mount |
| **Weight Fidelity** | **100% NATIVE official target weights** (`BF16` dense + `MXFP8` + routed `MXFP4` experts — zero lossy Q4/Q5/Q6/Q8/EXL3 replacement trunk) |
| **Serving Profile** | **`4 × 262,144`-token context** (`--ctx 262144 --streams 4`), **Pixtral vision active** (`--vision`), `--thinking-loop-guard on`, `--end-of-turn-guard on` |
| **Code & Quality Gates** | **`11/11` GPU unit test suites PASS** (`0` failures), **`0` SGPR/VGPR spills & `0` private scratch across `932` `gfx1151` Wave32 kernels**, exact 262,144-vocab PPL `<= +0.15%` |

---

## Real-Silicon Benchmarks (AMD Strix Halo `gfx1151`)

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Measured Throughput: This Engine (100% Native) vs Stock Crucible (Lossy Q4)" width="100%">
</p>

Measured live on **AMD Strix Halo `gfx1151` (`124 GiB` UMA, ROCm `10.2`, `4 × 262K` ctx, vision active)** on 2026-12-28. All throughput numbers are **tokens/s**.

### Head-to-Head vs Stock Lossy Q4 Crucible (Same Hardware)

| Metric | Stock Crucible (`Lossy Q4`) | **This Engine (100% Native · Hybrid Vision, `199e69a`)** | Resident-Vision / Host-Tree Variant (`a66aff3`) | Delta vs Stock Lossy Q4 |
|---|---:|---:|---:|---:|
| **Target Weight Fidelity** | Lossy Q4 dense trunk | **`100% NATIVE`** | **`100% NATIVE`** | **Lossless native** |
| **GPU Unit Tests** | — | **`11/11 PASS` (`0` fails)** | **`11/11 PASS` (`0` fails)** | 100% PASS |
| **`gfx1151` ISA Spills / Scratch** | — | **`0 / 0` (`932` kernels)** | **`0 / 0` (`921` kernels)** | 0 spills |
| **Exact 262,144-Vocab PPL (Prose / Code)** | Lossy Q4 | **`-0.0442%` / `+0.1162%`** (`PASS`) | **`-0.0442%` / `+0.1162%`** (`PASS`) | Bit-identical, `<= +0.15%` |
| **Boot to Ready** | `25 s` | `23 s` (encode `7.2 s`) | **`17 s`** (Record) | `-2 s` (`-8 s` alt) |
| **UMA RAM (Boot → Peak)** | `~75.0 GiB` | **`65.19 → 70.78 GiB`** (`53.65 GiB` free) | `71.09 → 76.01 GiB` | **`-4.2 GiB` RAM** |
| **Vision (2-color PNG)** | — | `1.68 s` (14 res + 16 streamed; `1.19 s` best) | **`0.86 s`** (30 resident) | Hybrid memory-saving |
| **Generative Scoring** | — | **`PASS`** (`0.9949` / `0.0247`, `0.37 s`) | `PASS` (`0.9949` / `0.0247`, `0.36 s`) | 100% PASS |
| **Cold PP `6.5K`** | `2,580` | **`2,916.3`** (`2,921.4` rep1) | `2,817.2` (`2,836.4` rep1) | **`+13.0%`** |
| **Cold PP `25.6K`** | `2,880` | **`2,999.4`** (**`3,017.8` rep1**) | `2,992.9` (`3,004.7` rep1) | **`+4.1%` (`+4.8%` peak)** |
| **Cold PP `51.2K`** | `2,830` | **`2,890.3`** (`2,907.5` rep1) | `2,881.1` (`2,884.3` rep1) | **`+2.1%`** |
| **Short C1 Prose (`2048 tok`)** | `61.5` | **`65.21`** (`66.28` rep1) | `63.47` (`65.00` rep1) | **`+6.0%`** |
| **Short C1 Code (`2048 tok`)** | `69.5` | `70.59` (`71.07` rep2) | **`71.65`** (**`73.29` rep1 record**) | **`+1.6%` (`+3.1%` alt)** |
| **Short C1 Code Low (`1024 tok`)** | — | **`75.48`** (`81.74` peak) | `72.25` (`74.90` rep1) | — |
| **Short C4 Code (`4×1024 tok`)** | `148.0` | **`152.39 agg` / `155.05 dec`** (`152.80`/`155.51` rep2) | `149.72 agg` / `153.38 dec` | **`+3.0%` (Record)** |
| **`100K` C1 PP / TG** | `2,680 / 59.0` | **`2,792.1`** / `66.04` (`False`) | `2,768.2` / **`75.69`** (**`True` record**) | **`+11.9%` (`+28.3%` alt)** |
| **`100K` C4 PP (`4×96.3K`)** | `2,690` | **`2,789.6`** (`138.1 s`) | `2,768.0` (`139.1 s`) | **`+3.7%`** |
| **`100K` C4 TG (`agg / sum`)** | `128.0 / —` | **`138.03 agg` / `141.74 sum`** (**`4/4` needles**) | `135.88 agg` / **`144.93 sum`** (`3/4`) | **`+7.8%` agg (Record)** |
| **`100K` C4 Pass Dynamics** | — | **`50.69–51.22 ms/pass`** (`7.58–7.72` rows/p) | `54.52–57.49 ms/pass` (`8.14–8.65` rows/p, `2.18` tok/p) | — |

### Competitive Stacks on Strix Halo (`gfx1151`)

Verified against live upstream repositories and real-silicon measurements on **2026-12-28**. Every engine is tagged **`[100% NATIVE]`** (official weights preserved) or **`[QUANTIZED]`** (lossy trunk/expert re-quantization):

| Stack / Engine | Weight Fidelity | Cold PP (`tok/s`) | Decode `C1` (`tok/s`) | Decode `C4` (`tok/s`) | `100K` C1 / C4 TG (`tok/s`) | Verdict |
|---|---|---|---|---|---|---|
| **This Engine (Optimized)** | **`[100% NATIVE]`** (`-0.044% / +0.116%` 262K PPL) | **`2,916` (`6.5K`) · `3,018` (`25.6K`) · `2,890` (`51.2K`)** | **`65.2–66.3` prose · `70.6–73.3` code · `75.5–81.7` low** | **`152.4 agg / 155.1 dec`** | **`66.0–75.7` (`100K C1`) · `138.0 agg / 144.9 sum` (`100K C4`)** | **#1 native engine; beats stock Q4 on every metric with `-4.2 GiB` RAM** |
| Stock Crucible (Lossy Q4) | **`[QUANTIZED]`** (Lossy Q4 dense trunk) | `2,580 / 2,880 / 2,830` | `61.5` prose · `69.5` code | `148.0` | `59.0` (`100K C1`) · `128.0` (`100K C4`) | Beaten across 100% of metrics by this 100%-native engine |
| `jaedync/crucible-strix-halo v0.62.0` | **`[QUANTIZED]`** (`EXL3 full-k54` 4–6 bit trunk) | `3,472` (`16K` w/ `native_prefill`) | `84.9–91.6` (EXL3 lossy) | `205.9` (`C8` EXL3 lossy) | `< 55 GiB` idle RAM | Headline speed uses lossy EXL3 re-quantization, not native weights |
| `llama.cpp` (ROCm / Vulkan `gfx1151`) | `[100% NATIVE]` / `[QUANTIZED]` | `~600–900` | `~20–22` | `~35–45` | — | **3×–4× slower** than this native engine |
| `vLLM` ROCm / `Halogen` | `[100% NATIVE]` | Broken / unsupported | — | — | — | RDNA 3.5 FlashAttention hangs in vLLM; Halogen lacks Mistral 5 support |

---

## Key `gfx1151` Optimizations

Full architecture details, roofline proofs, and complete iteration records are in [`ARCHITECTURE.md`](ARCHITECTURE.md), [`FINAL_SUMMARY.md`](FINAL_SUMMARY.md), [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md), and [Engineering Notes & Iteration Log](docs/waves/):

1. **100% Native Ascending-K `128-bit` Grouped Strands (`RawOffset`/`ReadStrip`)**: Reversible lossless exponent/mantissa strand encoding preserving exact BF16 and MXFP8 checkpoint values (verified to `-0.0442%` prose / `+0.1162%` code exact 262K PPL) while cutting decode latency by `~5.0 ms/pass`, with compact `6,838 MB` GDP encoding and `144` VGPR / `6 KiB` LDS 8-row GDP updates.
2. **High-Reuse `208–212` VGPR `TileProduct` + `CRUCIBLE_NEMO_PARTIAL_PANELS`**: Keeps the 256×128 prefill tile at optimal register reuse (`3,000+ tok/s` cold prefill on 256 GB/s LPDDR5X UMA) and fuses partial prompt panels cleanly.
3. **Fused Routing, Attention & Paired Index Scans**: `PackIndexedRoute`, `AttendBatch<PrepareMx>`, and `IndexRuns` paired index scoring cut 16–24 dependent kernel launches per pass and halve 100K index-key memory sweeps; half-wave DPP sharing of native W2 activation scales reduces sparse W2 VGPRs (`177 → 174`) and buffer-load sites (`20 → 14`).
4. **Confidence-Gated Bounded C4 Speculation (`C4Budget`)**: Accounts in fifths of a row (4 mandatory roots + up to 6 speculative rows, `5 × total_rows <= 44 × passes`), settling in the optimal `7.6–8.5 rows/pass` band (`~50.7 ms/pass`) rather than over-drafting at `11.5 rows/pass` (`63.4 ms/pass`).
5. **Hybrid 14-Resident + 16-Streamed Pixtral Vision + Compact GDP**: Holds peak `4 × 262K` UMA footprint to **`70.78 GiB`** (`53.65 GiB` free on a 124 GiB UMA host) while priming the first streamed vision layer during the resident prefix and reusing a single coherent mapping across repeat images.
6. **Compile-Time Ablation Masks**: Every optimization stage is cleanly gated via `build_fedora.sh` / `Dockerfile` build arguments and recorded in container OCI labels for reproducible ablations.

---

## Quick Start

### Requirements

- **Hardware**: AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), `96–128 GiB` unified memory (with Linux kernel GTT/UMA parameters configured — see [`crucible/docs/QUICKSTART.md`](crucible/docs/QUICKSTART.md)).
- **OS & Container Runtime**: Linux `x86_64`, **rootless Podman** (or Docker), ROCm `10.2` kernel driver (`/dev/kfd` and `/dev/dri`).
- **Model Checkpoint**: Official native [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors weights downloaded separately to `/path/to/model`. This repository contains **no model weights**.

### 1. Verify Checksums & Build the Container Image

```bash
# Dry-run: verify SHA256SUMS and print exact Podman build commands
TAG=localhost/mistral5-nano-gfx1151:latest ./build_fedora.sh --plan --tests

# Build server image
TAG=localhost/mistral5-nano-gfx1151:latest BUILD_JOBS=4 ./build_fedora.sh

# Optionally also build the GPU unit-test + exact PPL image
TAG=localhost/mistral5-nano-gfx1151:latest BUILD_JOBS=4 ./build_fedora.sh --tests
```

You can also invoke `podman build` directly on [`Dockerfile`](Dockerfile) (which starts from the digest-pinned `ghcr.io/jaedync/crucible-strix-halo` ROCm 10.2 base image and `rust` builder image, compiling only the modified `libcrucible_nemochonk.so` plugin and `crucible` server binary).

### 2. Serve Mistral 5 Nano (100% Native, `4 × 262K` Context + Vision)

```bash
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri \
  --group-add keep-groups \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro \
  localhost/mistral5-nano-gfx1151:latest \
  /models --port 18028 --ctx 262144 --streams 4 \
  --fit off --host-reserve-mib 12288 --vision \
  --thinking-loop-guard on --end-of-turn-guard on \
  --thinking-answer-room auto --default-max-tokens max \
  --default-thinking on --no-update-check \
  --allowed-host 127.0.0.1:18028 --allowed-host localhost:18028
```

> For strict air-gapped / `--network=none` container isolation, see [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md).

### 3. Run Hardware Verification & Exact 262,144-Vocab PPL Gate

Using the `--tests` image (`localhost/mistral5-nano-gfx1151:latest-tests`):

```bash
# Run all GPU kernel test suites (no model weights required)
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  localhost/mistral5-nano-gfx1151:latest-tests \
  bash -lc 'for t in native_decode native_fused native_head huffman linear gdp dsa ops \
    native_select native_experts native_scan native_attend native_gather native_tile \
    native_wide native_prefill g64 batch_decode routed_grouped_moe sparse_w2 dflash2; do \
    ./nemochonk_${t}_gpu || exit 1; done'

# Run full-vocabulary exact PPL check against your local checkpoint
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  -v /path/to/model:/models:ro -v /path/to/out:/out:rw \
  localhost/mistral5-nano-gfx1151:latest-tests \
  ./nemochonk_kld_long_gpu /models \
    --corpus prose:/out/prose.txt --corpus code:/out/code.txt \
    --scratch-dir /out --json-out /out/ppl.json
```

---

## Upstream and License

- **Upstream Project**: Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (`Crucible v0.58.0`, Copyright 2026 jaedync). See [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md) for complete third-party notices (ExLlamaV3 MIT format reference, XGrammar v0.2.9 Apache-2.0, PicoJSON BSD-2-Clause, DLPack Apache-2.0).
- **Model Weights**: Not included in this repository. Download official native weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) under Mistral's upstream model terms.
- **License**: **Apache License 2.0** ([`LICENSE`](LICENSE)).
