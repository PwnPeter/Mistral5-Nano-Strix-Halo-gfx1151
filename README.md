<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native · Hybrid · Vision">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — keeping <strong>100% native weights</strong>, Pixtral vision active (0.86 s), 4 × 262K context, <strong>38.6 GiB free RAM</strong> after 4 × 100K stress, and zero spills across 1,028 kernels. Features a <strong>zero-latency hybrid speculative arbiter (MTP ↔ DFlash-2)</strong> with <strong>0% switch tax</strong>, <strong>2,806 tok/s 100K PP</strong>, <strong>82.9 tok/s code</strong> (<strong>106.0 greedy JSON</strong>), <strong>167.3 tok/s C4</strong>, <strong>82.0 tok/s at 100K C1</strong>, <strong>156.9 tok/s at 100K C4</strong>, <strong>+23.4% faster sampled <code>top_p</code></strong>, <strong>12/12 bit-exact 512-token parity</strong> vs autoregressive decode, and <strong>4/4 100K C4 needles</strong>.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-speculation-mtp--dflash-2">Hybrid MTP ↔ DFlash-2</a> ·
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
> - **Hardware:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs / 20 WGPs, 124 GiB usable LPDDR5X-8000 UMA, **256 GB/s**), `power_dpm_force_performance_level = auto`, rootless Podman. Higher-PPT desktop boards can achieve even higher prefill throughput.
> - **Runtime & fidelity:** ROCm 10.2, 4 × 262K context, **100% native** BF16 + MXFP8 + MXFP4 target weights (66.4 GiB base MTP / 69.4 GiB with DFlash-2; **38.6 GiB** free RAM after 4 × 100K stress), **Pixtral vision active** (0.86 s Tree / 1.42 s MTP / 2.02 s DFlash-2), exact 262K-vocab GPU PPL gate **PASS** (prose top-5 99.93%, code top-5 100.00%, median KL 0.00033), **12/12 bit-exact 512-token parity** vs AR across MTP, DFlash-2, and DFlash-2 Tree, **4/4 100K C4 needle recall** across all 3 modes, **24/24** runnable GPU suites passing, and **0 spills across 1,028 kernels**.

---

## Zero-Latency Hybrid Speculation (MTP ↔ DFlash-2)

When launched with optional DFlash-2 weights (`--dflash`), a **zero-tax runtime arbiter** switches seamlessly between the built-in **MTP-5** drafter and **DFlash-2 / Tree-DFlash2** block diffusion while staging pending hidden taps asynchronously — delivering the best drafter per workload with **0% switch overhead** and **100% bit-identical output**:

| Regime | Active Drafter | Measured Throughput | Why It Wins |
| :--- | :--- | ---: | :--- |
| Reasoning `[THINK]` & Prose | Native MTP-5 | 70.8 tok/s (73.1 peak) | Lower UMA traffic per step during free-form reasoning |
| Code & Structured JSON | DFlash-2 / Tree + PromptViews | 105.6 / 106.0 tok/s | Parallel block acceptance + lossless prompt-copy drafts |
| Long Context (24K – 262K) | Automatic MTP Handoff | 82.0 tok/s @ 100K C1 | Eliminates wide-verify DSA 100K bandwidth penalty (+11% vs DFlash-2 alone) |
| Multi-User (4 Concurrent) | Native Batched MTP + ExpertQueue | 167.3 C4 · 156.9 @ 100K C4 | Keeps all 4 streams saturated with 4/4 needle recall |

---

## Benchmarks

### Same-Machine Comparison: This Engine (100% Native) vs Upstream Crucible Lossy Q4

| Task | This Engine (MTP) | This Engine (DFlash-2 Hybrid) | Upstream Crucible (Q4) |
| :--- | ---: | ---: | ---: |
| Prompt 25.6K | **2,998 tok/s** | 2,928 tok/s | 2,880 tok/s |
| Prompt 100K | **2,806 tok/s** | 2,772 tok/s | 2,680 tok/s |
| Decode (1 user) | **70.8 tok/s** | 69.2 tok/s | 61.5 tok/s |
| Decode Code | **82.9 tok/s** | 80.2 tok/s | 69.5 tok/s |
| Greedy Code / JSON | 104.5 / **106.0 tok/s** | **105.6** / 105.6 tok/s | — |
| Sampled `top_p=0.95` (T=0.6) | **72.5 tok/s** | 72.3 tok/s | — |
| 100K Context (1 user) | **82.0 tok/s** | 81.9 tok/s | 59.0 tok/s |
| Decode (4 users) | **166.6 tok/s** | 166.4 tok/s | 148.0 tok/s |
| 100K Context (4 users) | 152.5 tok/s | **156.9 tok/s** | 128.0 tok/s |
| Vision (Pixtral 30L) | **1.42 s** | 2.02 s | — |
| Boot | **26 s** | 39 s | — |
| Exact 512-tok vs AR | **4/4 exact** | **4/4 exact** | — |

<sub>*Measured on the exact same commit (`v1.5.0`) at 4 × 262K with Pixtral vision active. Peaks: MTP hits 3,020 tok/s at 25.6K PP (51.2K: 2,895 · 4 × 100K agg: 2,816), 84.5 tok/s low-effort code (78.7 sustained 2K thinking, 73.1 prose peak), 167.3 tok/s C4 decode peak (164.5 wall agg), and 161.5 tok/s 4-stream 100K sum (4/4 needles); DFlash-2 Hybrid hits 167.2 tok/s C4 peak (164.4 wall agg), 161.0 tok/s 4-stream 100K sum (4/4 needles), and 3.1 s lossless encode. **DFlash-2 Tree** (`--dflash-tree`): 2,892 peak PP, 68.5 prose / 79.1 code / 104.6 greedy code / 105.8 greedy JSON / 92.2 greedy math, 167.0 peak C4 (166.3 med), 82.0 fixed-prompt 100K C1 (76.0 dynamic), 153.1 100K C4 (4/4 needles), **0.86 s vision**, 27 s boot, 4/4 exact 512-tok parity. Sampled parity (seed=42, bit-exact SHA-256 vs previous release): `top_p=0.95` T=1.0 hits 62.9 tok/s (+16.7%), T=0.6 hits 72.5 tok/s (+23.4%), `top_k=40 + top_p=0.95` hits 69.5 tok/s (+16.5%), pure `top_k=40` hits 61.2 tok/s (+1.2%). Plain AR reference: 40.8–42.2 tok/s.*</sub>

### Same-GPU Community Stacks (AMD Strix Halo `gfx1151 · 256 GB/s`)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (MTP)** | **100% Native** | **2,998 tok/s** | **82.9 tok/s** | **166.6 tok/s** |
| **This Engine (DFlash-2 Hybrid)** | **100% Native** | **2,928 tok/s** | **80.2 tok/s** | **166.4 tok/s** |
| [libosmos v0.39.0](https://github.com/mrsirg97-rgb/libosmos) | 100% Native | 1,921 tok/s | 57.6 tok/s | 115.0 tok/s |
| [llama.cpp Vulkan](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) | 100% Native | — | 22.2 tok/s | — |
| Upstream Crucible (Q4) | Quant Q4 | 2,880 tok/s | 69.5 tok/s | 148.0 tok/s |
| [Strata v0.2.44](https://github.com/Niko1221/Strata) | Quant FITQ2 | — | 42.8 tok/s | — |
| [Gufo v0.46.0](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) | Quant Q4_K_XL | 2,679 tok/s | 77.3 tok/s | 201.9 tok/s |
| [SuperRoc v0.26.6](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) | Quant FP4 | 2,639 tok/s | 91.9 tok/s | — |
| [Upstream Crucible v0.63.0](https://github.com/jaedync/crucible-strix-halo) | Quant EXL3 | 3,472 tok/s | 91.6 tok/s | 159.1 tok/s |
| [Strigid v0.8.0](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-31-strigid-v080-gfx1151-benchmark-results.md) | Quant IQ4_NL | 2,835 tok/s | 141.3 tok/s | 194.6 tok/s |

<sub>*Verified 2026-12-31 on AMD Strix Halo `gfx1151` (256 GB/s UMA). Versus external native `libosmos v0.39.0`, this engine is **+56.1% faster in prompt**, **+43.9% faster in 1-user code decode** (and up to **105.6 / 106.0 tok/s** greedy code / JSON), and **+44.9% faster in 4-user decode** — while beating quantized `Crucible v0.63.0 (EXL3)` in **4-user decode** (166.6 vs 159.1 tok/s), quantized `Gufo v0.46.0 (Q4_K_XL)` in **1-user decode** (82.9 vs 77.3 tok/s) and prompt, and quantized `Strigid v0.8.0 (IQ4_NL)` in **cold prompt** (2,998 / 2,806 @ 100K vs 2,835 / 2,657 @ 100K). On 256 GB/s UMA, lossy 4-bit trunks read fewer dense weight bytes per token and remain faster for pure single-stream decode when quantization is acceptable. Strata source: [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon).*</sub>

---

## Key Optimizations

- **2-Stage 1,536-Dim Sign Shortlist for MTP Draft Head:** Splits the 262,144-vocab draft head into a 512-dim MALL-resident lead (`16 MiB`) and a 1,024-dim non-temporal tail read only for surviving rows, followed by exact Q4 rescoring of the top 2,048 candidates — lifting C1 code decode **+5.0%** (`82.9 tok/s`, `84.5` peak), greedy code **+6.1%** (`105.6 tok/s`), and C4 decode to **167.3 tok/s**.
- **Non-Temporal `LoadOnce` (`slc+dlc`) Streaming & 2 MiB KFD Heap Guard:** Keeps 1-pass decode weights, scales, RaBitQ codes, and 100K second-sweep DSA scores from evicting active KV/MALL working sets while aligning dynamic DFlash-2 device buffers (`>= 64 KiB`) to 2 MiB KFD huge pages — lifting fixed-prompt 100K C1 **+4.7%–+5.0%** (`82.0 tok/s`) and 100K C4 to **156.9 tok/s (4/4 needles)**.
- **Zero-Spill RaBitQ `ScreenBoundKernel` for Certified `top_p` / `top_k` Sampling:** Extends exact 0-ULP RaBitQ head screening to nucleus and combined `top_k + top_p` draws with certified omitted-tail mass bounds (bypassing pure large `top_k > 4` to avoid fallback overhead) — lifting sampled `top_p=0.95` **+16.7% to +23.4%** (`62.9–72.5 tok/s`, bit-exact) at `186 VGPR / 0 spills`.
- **Zero-Latency 24K+ Long-Context Hybrid Arbiter & `VerifyPlan v2`:** Automatically hands single-stream DFlash-2 decode above 24,576 tokens to native MTP with staged taps (`0%` switch tax), lifting DFlash-2 100K C1 **+11.7%** to parity with MTP, paired with recalibrated multi-session verify budgets and `16/20-WGP` CU-masked `ExpertQueue` overlap.
- **Zero Spills Across 1,028 Kernels & `0.86 s` Pixtral Vision:** All **1,028** compiled kernels compile with **0 VGPR spills, 0 SGPR spills, and 0 private scratch bytes**, verified across **24/24** GPU suites, exact 262K PPL, and **12/12** `EXACT_512` parity ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start (Podman & Docker)

Requires AMD Strix Halo (`gfx1151`, 96–128 GiB UMA), ROCm 10.2 (`/dev/kfd`, `/dev/dri`), **Podman** (rootless) or **Docker**, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included). For DFlash-2 Hybrid mode, also download [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (1.84 GB).

```bash
# 1. Build the OCI container image (works with both Podman and Docker; add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.5.0 BUILD_JOBS=4 ./build_fedora.sh
# Docker alternative:
CONTAINER_ENGINE=docker TAG=mistral5-nano-gfx1151:v1.5.0 BUILD_JOBS=4 ./build_fedora.sh

# 2A. Rootless Podman — Default MTP mode (82.9 code, 2,806 100K PP, 66.4 GiB)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.5.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2B. Docker — Default MTP mode (add -v /path/to/dflash2:/dflash:ro and --dflash /dflash for Hybrid)
docker run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro mistral5-nano-gfx1151:v1.5.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2C. Zero-Latency DFlash-2 Hybrid (Podman or Docker: 156.9 @ 100K C4, 82.0 @ 100K C1; add --dflash-tree for 0.86 s vision)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro -v /path/to/dflash2:/dflash:ro localhost/mistral5-nano-gfx1151:v1.5.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --dflash /dflash --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, all GPU kernel test suites, `EXACT_512` parity verification, and the exact 262K-vocab PPL gate.

---

## License & Attribution

- **Engine Upstream & MIT Adaptations:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0, Copyright 2026 jaedync), with MIT-licensed adaptations from [**strigid-ai/strigid**](https://github.com/strigid-ai/strigid) and [**gufo-org/gufo**](https://github.com/gufo-org/gufo). Full third-party notices and exact upstream commits are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model & Drafter Weights:** Not included — download official target weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional DFlash-2 drafter weights from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter**, upstream (`jaedync/crucible-strix-halo`), and MIT contributors (`strigid-ai/strigid`, `gufo-org/gufo`) under Apache-2.0 Section 4(c)–(d).
