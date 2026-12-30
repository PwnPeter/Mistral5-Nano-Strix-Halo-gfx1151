<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — keeping <strong>100% native weights</strong>, Pixtral vision active (1.24 s), 4 × 262K context, and zero spills across 965 kernels with both <strong>built-in MTP</strong> (<strong>76.1 tok/s at 100K</strong>, 3,025 peak PP) and <strong>optional DFlash-2 / Tree-DFlash2</strong> (<strong>157.0 tok/s C4</strong>, <strong>147.4 tok/s at 100K C4</strong>) — all with <strong>4/4 bit-exact 512-token parity</strong> against autoregressive decode.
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

## Hardware & Precision Disclosure

> **Every benchmark below was measured on a compact mini-PC with stock BIOS power/thermal limits and no software clock cap:**
> - **Hardware:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 124 GiB usable LPDDR5X-8000 UMA, **256 GB/s**), `power_dpm_force_performance_level = auto`, rootless Podman. Higher-PPT desktop boards can achieve even higher prefill throughput.
> - **Runtime & fidelity:** ROCm 10.2, 4 × 262K context, **100% native** BF16 + MXFP8 + MXFP4 target weights (66.4 GiB base MTP / 69.4 GiB with DFlash-2), **Pixtral vision active** (1.24 s warm / 2.74 s cold), exact 262K-vocab GPU PPL gate **PASS** (prose top-5 99.93%, code top-5 100.00%, median KL 0.00033), **4/4 bit-exact 512-token parity** vs AR across MTP, DFlash-2, and DFlash-2 Tree, **0 GPU test failures** (12 suites), and **0 spills across 965 kernels**.

---

## Benchmarks

### Same-Machine Comparison: MTP vs DFlash-2 (100% Native) vs Stock Lossy Q4

| Task | MTP (Native) | DFlash-2 (Native) | Stock Q4 |
| :--- | ---: | ---: | ---: |
| Prompt 25.6K | **3,008 tok/s** | 2,938 tok/s | 2,880 tok/s |
| Prompt 100K | **2,780 tok/s** | 2,763 tok/s | 2,680 tok/s |
| Decode (1 user) | **65.3 tok/s** | 64.0 tok/s | 61.5 tok/s |
| Decode Code | **75.0 tok/s** | 72.9 tok/s | 69.5 tok/s |
| 100K Context (1 user) | **76.1 tok/s** | 66.5 tok/s | 59.0 tok/s |
| Decode (4 users) | 155.3 tok/s | **156.4 tok/s** | 148.0 tok/s |
| 100K Context (4 users) | 141.7 tok/s | **147.4 tok/s** | 128.0 tok/s |
| Vision (Pixtral 30L) | 2.74 s | **1.24 s** | — |
| Exact 512-tok vs AR | **4/4 exact** | **4/4 exact** | — |

<sub>*Measured on the exact same commit (`v1.3.0`) at 4 × 262K with Pixtral vision active. Peaks: MTP hits 3,025 tok/s at 25.6K PP (6.5K: 2,909 · 51.2K: 2,874), 76.9 tok/s low-effort code (69.5 sustained 2K thinking), 81.9 tok/s greedy math, and 155.8 tok/s C4 decode; DFlash-2 hits 157.0 tok/s C4 decode peak (154.3 wall agg), 151.2 tok/s 4-stream 100K sum, 74.8 code / 77.7 math, and 34 s cold boot (3.6 s encode). **DFlash-2 Tree** (`--dflash-tree`): 2,946 PP, 63.4 prose / 71.9 code / 78.9 math, 155.0 peak C4, 64.7 tok/s 100K C1, **143.8 tok/s 100K C4 (4/4 needles)**, 1.29 s vision, 4/4 exact 512-tok parity. Needle note: 100K C1 passes 1/1 on all 3 modes; on 100K C4, DFlash-2 Tree passes 4/4 while MTP and DFlash-2 pass 3/4 because 1 stream hit the benchmark's 1,024-token cap after 792 thinking tokens (forced answer-room close). Plain AR reference: 41.0 tok/s (exact SHA-256 match).*</sub>

### Same-GPU Community Stacks (AMD Strix Halo `gfx1151 · 256 GB/s`)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (MTP)** | **100% Native** | **3,008 tok/s** | **75.0 tok/s** | **155.3 tok/s** |
| **This Engine (DFlash-2)** | **100% Native** | **2,938 tok/s** | **72.9 tok/s** | **156.4 tok/s** |
| [libosmos v0.39.0](https://github.com/mrsirg97-rgb/libosmos) | 100% Native | 1,921 tok/s | 57.6 tok/s | 115.0 tok/s |
| [llama.cpp Vulkan](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) | 100% Native | — | 22.2 tok/s | — |
| Stock Crucible | Quant Q4 | 2,880 tok/s | 69.5 tok/s | 148.0 tok/s |
| [Strata v0.2.44](https://github.com/Niko1221/Strata) | Quant FITQ2 | — | 42.8 tok/s | — |
| [Gufo v0.45.0](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) | Quant Q4_K_XL | 2,679 tok/s | 77.3 tok/s | 201.9 tok/s |
| [SuperRoc v0.27.2](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) | Quant FP4 | 2,639 tok/s | 91.9 tok/s | — |
| [Crucible v0.63.0](https://github.com/jaedync/crucible-strix-halo) | Quant EXL3 | 3,472 tok/s | 91.6 tok/s | 159.1 tok/s |
| [Strigid v0.7.1](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-28-strigid-v071-gfx1151-benchmark-results.md) | Quant IQ4_NL | 2,839 tok/s | 121.3 tok/s | 184.5 tok/s |

<sub>*Verified 2026-12-30 on AMD Strix Halo `gfx1151` (256 GB/s UMA). Versus external native `libosmos v0.39.0`, this engine is **+56.6% faster in prompt** (+57.5% peak), **+30.2% faster in 1-user code decode**, and **+36.0% faster in 4-user decode** — while beating quantized `Stock Q4`, `Strigid v0.7.1`, `Gufo v0.45.0`, and `SuperRoc v0.27.2` in cold prompt speed. On 256 GB/s UMA, lossy 4-bit trunks read fewer dense weight bytes per token and remain faster for pure single-stream decode when quantization is acceptable. Strata source: [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon).*</sub>

---

## Key Optimizations

- **Long-Context 100K Decode (`76.1 tok/s` C1 · `147.4 tok/s` C4):** Exact FP16 dual-issue `v_dual_dot2acc_f32_f16` index scoring (55–63 VGPRs, 2× lower LDS), 2-sweep 40-CU coarse+compact top-k selection (halving DRAM passes 4 → 2), and `readfirstlane`-hoisted 32-split decode MQA dropping from 97 → 92 VGPRs to clear the 96-VGPR occupancy cliff.
- **Lossless DFlash-2 + `[THINK]` Hybrid Arbiter:** Integrates optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) linear & tree drafting with a 2-bit Lloyd-Max draft screen + exact 32-row native rescore (`-201 MiB` UMA), 40-CU Split-K drafter, fused SwiGLU, automatic `[THINK]` ↔ MTP handoff, and multi-user concurrency gating — **4/4 bit-exact 512-token parity** vs AR.
- **Cold Native Prefill (`3,008 tok/s` med · `3,025` peak):** Causal block skip in sparse index scoring, elimination of 128-row partial-panel fallbacks, BF16 MoE down-routing, and side-stream weight expansion overlap across GDP, DSA, and MoE layers.
- **Zero Spills Across 965 Kernels:** All 965 compiled kernels (863 plugin + 102 drafter) maintain **0 VGPR spills, 0 SGPR spills, and 0 private scratch bytes**.
- **Persistent 6-Worker Pixtral Reader Pool (`1.24 s` Vision):** Striped 12 MiB FFN reads across dual mapped slots serve all 30 encoder layers with zero extra permanent device VRAM ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start

Requires AMD Strix Halo (`gfx1151`, 96–128 GiB UMA), ROCm 10.2 (`/dev/kfd`, `/dev/dri`), rootless Podman, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included). For DFlash-2 mode, also download [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (1.84 GB).

```bash
# 1. Verify SHA256SUMS and build the container image (add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.3.0 BUILD_JOBS=4 ./build_fedora.sh

# 2A. Default MTP mode — best 1-user 100K (76.1 tok/s), peak PP (3,025 tok/s), zero extra weights (66.4 GiB)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.3.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2B. DFlash-2 Hybrid mode — best 4-user decode (157.0 tok/s peak / 147.4 at 100K C4, add --dflash-tree for tree mode)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro -v /path/to/dflash2:/dflash:ro localhost/mistral5-nano-gfx1151:v1.3.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --dflash /dflash --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, all 12 GPU kernel test suites, `EXACT_512` parity verification, and the exact 262K-vocab PPL gate.

---

## License & Attribution

- **Engine Upstream:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (`Crucible v0.58.0`, Copyright 2026 jaedync). Third-party attributions are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model & Drafter Weights:** Not included — download official target weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional DFlash-2 drafter weights from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and upstream (`jaedync/crucible-strix-halo`) under Apache-2.0 Section 4(c)–(d).
