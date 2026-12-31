<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — keeping <strong>100% native weights</strong>, Pixtral vision active (0.84–1.22 s), 4 × 262K context, <strong>40.1 GiB free RAM</strong>, and zero spills across 1,018 kernels with both <strong>built-in MTP</strong> (<strong>2,807 tok/s 100K PP</strong>, <strong>79.0 tok/s code</strong>, <strong>103.2 tok/s greedy JSON</strong>) and <strong>optional DFlash-2 / Tree-DFlash2</strong> (<strong>163.5 tok/s C4</strong>, <strong>149.5 tok/s at 100K C4</strong>) — all with <strong>12/12 bit-exact 512-token parity</strong> against autoregressive decode and <strong>4/4 100K C4 needles</strong>.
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
> - **Hardware:** AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs / 20 WGPs, 124 GiB usable LPDDR5X-8000 UMA, **256 GB/s**), `power_dpm_force_performance_level = auto`, rootless Podman. Higher-PPT desktop boards can achieve even higher prefill throughput.
> - **Runtime & fidelity:** ROCm 10.2, 4 × 262K context, **100% native** BF16 + MXFP8 + MXFP4 target weights (66.4 GiB base MTP / 69.4 GiB with DFlash-2; **40.1 GiB** free RAM after 4 × 100K stress), **Pixtral vision active** (0.84 s Tree / 1.22 s DFlash-2 warm / 2.39 s cold), exact 262K-vocab GPU PPL gate **PASS** (prose top-5 99.93%, code top-5 100.00%, median KL 0.00033), **12/12 bit-exact 512-token parity** vs AR across MTP, DFlash-2, and DFlash-2 Tree, **4/4 100K C4 needle recall** across all 3 modes, **24/24** runnable GPU suites passing, and **0 spills across 1,018 kernels**.

---

## Benchmarks

### Same-Machine Comparison: MTP vs DFlash-2 (100% Native) vs Stock Lossy Q4

| Task | MTP (Native) | DFlash-2 (Native) | Stock Q4 |
| :--- | ---: | ---: | ---: |
| Prompt 25.6K | **2,998 tok/s** | 2,894 tok/s | 2,880 tok/s |
| Prompt 100K | **2,807 tok/s** | 2,777 tok/s | 2,680 tok/s |
| Decode (1 user) | **68.3 tok/s** | 66.9 tok/s | 61.5 tok/s |
| Decode Code | **79.0 tok/s** | 76.7 tok/s | 69.5 tok/s |
| Greedy Code / JSON | **98.6 / 103.2 tok/s** | 99.5 / 103.1 tok/s | — |
| 100K Context (1 user) | **74.3 tok/s** | 68.0 tok/s | 59.0 tok/s |
| Decode (4 users) | **162.6 tok/s** | **162.6 tok/s** | 148.0 tok/s |
| 100K Context (4 users) | 147.5 tok/s | **149.5 tok/s** | 128.0 tok/s |
| Vision (Pixtral 30L) | 2.39 s | **1.22 s** | — |
| Cold Boot | 28 s | **27 s** | — |
| Exact 512-tok vs AR | **4/4 exact** | **4/4 exact** | — |

<sub>*Measured on the exact same commit (`v1.4.0`) at 4 × 262K with Pixtral vision active. Peaks: MTP hits 3,018 tok/s at 25.6K PP (6.5K: 2,916 · 51.2K: 2,860 · 4 × 100K agg: 2,789), 81.1 tok/s low-effort code (73.1 sustained 2K thinking, 70.3 prose peak), 163.5 tok/s C4 decode peak (161.0 wall agg), and 157.0 tok/s 4-stream 100K sum (4/4 needles); DFlash-2 hits 163.1 tok/s C4 decode peak (160.4 wall agg), 155.7 tok/s 4-stream 100K sum (4/4 needles), and 27 s cold boot (4.0 s encode). **DFlash-2 Tree** (`--dflash-tree`): 2,929 peak PP, 66.5 prose / 76.6 low-effort code / **101.1 greedy code** / **103.1 greedy JSON** / 87.1 greedy math, **163.5 tok/s peak C4** (162.9 med / 161.0 wall pk), **68.6 tok/s 100K C1**, **146.0 tok/s 100K C4 (4/4 needles)**, **0.84 s vision**, 4/4 exact 512-tok parity. Plain AR reference: 41.7–42.1 tok/s (exact SHA-256 match).*</sub>

### Same-GPU Community Stacks (AMD Strix Halo `gfx1151 · 256 GB/s`)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (MTP)** | **100% Native** | **2,998 tok/s** | **79.0 tok/s** | **162.6 tok/s** |
| **This Engine (DFlash-2 / Tree)** | **100% Native** | **2,894 tok/s** | **76.7 tok/s** | **162.9 tok/s** |
| [libosmos v0.39.0](https://github.com/mrsirg97-rgb/libosmos) | 100% Native | 1,921 tok/s | 57.6 tok/s | 115.0 tok/s |
| [llama.cpp Vulkan](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) | 100% Native | — | 22.2 tok/s | — |
| Stock Crucible | Quant Q4 | 2,880 tok/s | 69.5 tok/s | 148.0 tok/s |
| [Strata v0.2.44](https://github.com/Niko1221/Strata) | Quant FITQ2 | — | 42.8 tok/s | — |
| [Gufo v0.46.0](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) | Quant Q4_K_XL | 2,679 tok/s | 77.3 tok/s | 201.9 tok/s |
| [SuperRoc v0.26.6](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) | Quant FP4 | 2,639 tok/s | 91.9 tok/s | — |
| [Crucible v0.63.0](https://github.com/jaedync/crucible-strix-halo) | Quant EXL3 | 3,472 tok/s | 91.6 tok/s | 159.1 tok/s |
| [Strigid v0.8.0](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-31-strigid-v080-gfx1151-benchmark-results.md) | Quant IQ4_NL | 2,835 tok/s | 141.3 tok/s | 194.6 tok/s |

<sub>*Verified 2026-12-31 on AMD Strix Halo `gfx1151` (256 GB/s UMA). Versus external native `libosmos v0.39.0`, this engine is **+56.1% faster in prompt**, **+37.1% faster in 1-user code decode** (and up to **101.1 / 103.2 tok/s** greedy code / JSON), and **+41.7% faster in 4-user decode** — while beating quantized `Crucible v0.63.0 (EXL3)` in **4-user decode** (162.9 vs 159.1 tok/s), quantized `Gufo v0.46.0 (Q4_K_XL)` in **1-user decode** (79.0 vs 77.3 tok/s) and prompt, and quantized `Strigid v0.8.0 (IQ4_NL)` in **cold prompt** (2,998 / 2,807 @ 100K vs 2,835 / 2,657 @ 100K). On 256 GB/s UMA, lossy 4-bit trunks read fewer dense weight bytes per token and remain faster for pure single-stream decode when quantization is acceptable. Strata source: [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon).*</sub>

---

## Key Optimizations

- **3-Stage Column- & Mean-Scaled RaBitQ `ScreenHead` (0 ULP Exact):** Cuts 262,144-vocab LM head UMA reads via column/mean-normalized 1-bit screening with exact BF16 rescore (`0 ULP` parity across 1–16 rows, `0` spills) — lifting single-user decode **+4.7% to +5.3%**, greedy JSON to **103.2 tok/s**, and pure AR to **42.1 tok/s**.
- **16/20-WGP CU-Masked `ExpertQueue` Side Stream & Wide Batch Decode:** Overlaps native routed MoE gate/up projections on a 16-WGP CU-masked side stream (`0xFFFF`, hardware-probed on Radeon 8060S) with GDP/DSA mixers, publishes batched decode state in one launch, scores up to 16 queries together, and uses immediate-zero BF16 WMMA — lifting 4-user decode to **163.5 tok/s** and 4 × 100K to **149.5 tok/s (4/4 needles)**.
- **Adaptive Multi-Session `BatchVerifyPlanner` & Isolated `PromptViews` Copy Drafter:** Dynamically budgets per-session speculative verify rows under concurrency (`1–8` streams) and indexes per-request line-numbered / JSON-escaped prompt views for lossless multi-token copies with zero cross-request leakage.
- **Instant Thinking-Off (`[THINK][/THINK]`) & Upstream Runtime Hardening:** Enforces zero wasted reasoning tokens when thinking is disabled, adds FP8 streaming sparse selection and graph/KV hygiene, cuts cold boot to **27–28 s**, and leaves **40.1 GiB** free RAM after 4 × 100K stress.
- **Zero Spills Across 1,018 Kernels & `0.84–1.22 s` Pixtral Vision:** All **1,018** compiled kernels maintain **0 VGPR spills, 0 SGPR spills, and 0 private scratch bytes**, with persistent 6-worker striped Pixtral streaming serving all 30 encoder layers ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start

Requires AMD Strix Halo (`gfx1151`, 96–128 GiB UMA), ROCm 10.2 (`/dev/kfd`, `/dev/dri`), rootless Podman, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included). For DFlash-2 mode, also download [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (1.84 GB).

```bash
# 1. Verify SHA256SUMS and build the container image (add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.4.0 BUILD_JOBS=4 ./build_fedora.sh

# 2A. Default MTP mode — best 1-user 100K (74.3 tok/s), 100K PP (2,807 tok/s), zero extra weights (66.4 GiB)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.4.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2B. DFlash-2 Hybrid mode — best 4-user 100K (149.5 tok/s, 4/4 needles; add --dflash-tree for 163.5 peak C4 & 0.84 s vision)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro -v /path/to/dflash2:/dflash:ro localhost/mistral5-nano-gfx1151:v1.4.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --dflash /dflash --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, all GPU kernel test suites, `EXACT_512` parity verification, and the exact 262K-vocab PPL gate.

---

## License & Attribution

- **Engine Upstream & MIT Adaptations:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0, Copyright 2026 jaedync), with MIT-licensed adaptations from [**strigid-ai/strigid**](https://github.com/strigid-ai/strigid) and [**gufo-org/gufo**](https://github.com/gufo-org/gufo). Full third-party notices and exact upstream commits are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model & Drafter Weights:** Not included — download official target weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional DFlash-2 drafter weights from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter**, upstream (`jaedync/crucible-strix-halo`), and MIT contributors (`strigid-ai/strigid`, `gufo-org/gufo`) under Apache-2.0 Section 4(c)–(d).
