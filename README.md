<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native · Hybrid · Vision">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — keeping <strong>100% native weights</strong>, Pixtral vision active (<strong>0.80 s</strong> warm · <strong>0.17 s</strong> no-think · <strong>-4.1%</strong> at 672×672 via conflict-free <code>ds_load_b128</code>), 4 × 262K context, <strong>22 s</strong> MTP warm-cache boot (<strong>384–561 MiB</strong> settled RSS), and <strong>0 spills across 1,028 kernels</strong>. Features a <strong>zero-latency hybrid speculative stack (MTP ↔ DFlash-2 + 128-probe CPU CopySuffix + live PromptViews)</strong> with <strong>0% switch tax</strong>, <strong>10/15-split long-window DFlash-2 attention (-15 VGPRs)</strong>, <strong>2,814 tok/s 100K PP</strong> (<strong>3,098 peak @ 25.6K</strong> · <strong>2,911 @ 51.2K</strong>), <strong>82.9 tok/s code</strong> (<strong>106.1 greedy JSON</strong> · <strong>194.7 CopySuffix edit</strong> · <strong>183.4 deep 128-probe edit</strong>), <strong>168.1 tok/s C4</strong> (<strong>165.3 C8</strong>), <strong>82.0 tok/s at 100K C1</strong>, <strong>4/4 100K C4 needles</strong> across all modes, and <strong>12/12 bit-exact 512-token parity</strong> vs autoregressive decode.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-speculation-mtp--dflash-2--copysuffix">Hybrid Speculation</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start-podman--docker">Quick Start</a> ·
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
> - **Runtime & fidelity:** ROCm 10.2, 4 × 262K context, **100% native** BF16 + MXFP8 + MXFP4 target weights (66.4 GiB base MTP / 69.4 GiB with DFlash-2; **22 s** MTP warm-cache boot / **43–46 s** partial-cache DFlash-2 boot), **Pixtral vision active** (0.80 s warm / 0.17 s no-think at 280×280; 1.70 s at 672×672), exact 262K-vocab GPU PPL gate **PASS** (prose top-5 99.93%, code top-5 100.00%, code median KL 0.000333), **12/12 bit-exact 512-token parity** vs AR across MTP, DFlash-2 Linear, and DFlash-2 Tree, **15/15 bit-exact sampled parity** (`top_p`/`top_k`/`min_p`), **24/24** GPU kernel suites + **93/93** CTest host suites + **1,761/1,761** Rust unit, formal listener replay & integration tests + **159/159** Python tests passing (`0` skipped), and **0 VGPR/SGPR spills & 0 scratch across 1,028 kernels** (`21/21` ISA checks PASS).

---

## Zero-Latency Hybrid Speculation (MTP ↔ DFlash-2 + CopySuffix)

A **zero-tax runtime arbiter** combines bounded **128-probe CPU CopySuffix** (`< 1 µs` median on 100K prompts) and live **PromptViews** with built-in **MTP-5** and optional **DFlash-2 / Spare-Row / Tree-DFlash2** (`--dflash`), staging hidden taps asynchronously with **0% switch tax** and **100% bit-identical output**:

| Regime | Active Drafter | Measured Throughput | Why It Wins |
| :--- | :--- | ---: | :--- |
| Code Editing & Refactoring | 128-Probe CPU CopySuffix + live PromptViews | **194.7 tok/s** (186.7 @ 8.7K · 183.4 deep · 131.6 numbered) | 128-probe / 4,096-cmp bounded host copy + true `match_len` PromptViews arbitration |
| Structured JSON & Math | DFlash-2 / Spare-Row + XGrammar DFA | **106.1 JSON** · **90.9 schema** · **93.8 math** | Free spare-row 2nd-choice branches + non-ASCII-safe XGrammar DFA cache |
| Medium Context (4K – 16K) | 10/15-Split Long-Window DFlash-2 | **75.9 tok/s** @ 12K · **185.7** @ 8.7K edit | Scales split-KV occupancy (`240–360` WGs) with zero-array `-15 VGPR` combine |
| Reasoning `[THINK]` & Prose | Native MTP-5 | **71.0 tok/s** (73.4 peak) | Lower UMA traffic per step during free-form reasoning |
| Long Context (24K – 262K) | Automatic MTP Handoff | **82.0 tok/s** @ 100K C1 | Avoids wide-verify DSA 100K bandwidth penalty with 0% switch tax |
| Multi-User (4–8 Concurrent) | Batched MTP + 16/20-WGP ExpertQueue | **168.1 C4** · **165.3 C8** · **163.6 sum @ 100K C4** | Saturates all 4 streams with 0-LDS-wait DPP/permlanex16 reductions |

---

## Benchmarks

### Same-Machine Comparison: This Engine (100% Native) vs Upstream Crucible Lossy Q4

| Task | This Engine (MTP) | This Engine (DFlash-2 Hybrid) | Upstream Crucible (Q4) |
| :--- | ---: | ---: | ---: |
| Prompt 25.6K | **3,072 tok/s** | 2,960 tok/s | 2,880 tok/s |
| Prompt 51.2K | **2,892 tok/s** | 2,821 tok/s | — |
| Prompt 100K | **2,814 tok/s** | 2,786 tok/s | 2,680 tok/s |
| Decode (1 user) | **71.0 tok/s** | 69.4 tok/s | 61.5 tok/s |
| Decode Code | **82.9 tok/s** | 80.3 tok/s | 69.5 tok/s |
| Code Edit (CopySuffix) | **194.7 tok/s** | 193.6 tok/s | — |
| Deep Edit (128-Probe) | **183.4 tok/s** | 182.5 tok/s | — |
| Greedy Code / JSON / Math | 105.0 / **106.1** / **93.8 tok/s** | **105.8** / 106.0 / 93.7 tok/s | — |
| Structured JSON (XGrammar) | **90.9 tok/s** | **90.9 tok/s** | — |
| Sampled `top_p=0.95` (T=0.6) | **72.5 tok/s** | 72.4 tok/s | — |
| 100K Context (1 user) | **82.0 tok/s** | 81.9 tok/s | 59.0 tok/s |
| Decode (4 users) | **168.1 tok/s** | 168.0 tok/s | 148.0 tok/s |
| Decode (8 users) | 159.5 tok/s | **165.3 tok/s** | — |
| 100K Context (4 users) | **163.6 tok/s** | 163.5 tok/s | 128.0 tok/s |
| Vision (280px / 672px) | **0.80 s** / 1.71 s | 0.81 s / **1.70 s** | — |
| Boot (warm MTP / partial-cache DFlash-2) | **22 s** | 43–46 s | — |
| Exact 512-tok vs AR | **4/4 exact** | **8/8 exact** | — |

<sub>*Measured on the exact `v1.8.0` build with deterministic fixed prompts (zero random nonces) at 4 × 262K with Pixtral vision active. Peaks: MTP reaches **3,098 tok/s** at 25.6K PP (2,911 @ 51.2K · 2,814 @ 100K C1), 73.4 prose peak, 84.4 code peak, **168.1 tok/s** C4 decode (165.5 wall), **4/4 100K C4 needles** (163.6 4-stream sum), **194.7** CopySuffix edit (**186.7** @ 8.7K · **183.4** 128-probe deep edit · 131.6 PromptViews), **0.80 s** warm / **0.32 s** repeat / **0.17 s** no-think 280px vision, and **22 s** boot; DFlash-2 Hybrid (Linear / Tree) reaches **2,974 tok/s** at 25.6K PP, **185.7 tok/s** @ 8.7K edit (**+2.9%** head-to-head), **75.9 tok/s** @ 12K (**+1.1%** TG / **+1.6%** PP head-to-head), **165.3 tok/s** C8 Tree (**+3.8%** head-to-head), **1.70 s** 672×672 vision (**-4.1%** head-to-head), **163.5** 4-stream 100K sum (**4/4 needles** across all modes), and **12/12** total exact 512-tok parity vs AR (40.7–42.2 tok/s). Sampled parity (seed=42, **15/15** bit-exact SHA-256 across all modes): `top_p=0.95` T=1.0 hits 63.0 tok/s, T=0.6 hits 72.5 tok/s, `top_k=40 + top_p=0.95` hits 69.3 tok/s, pure `top_k=40` hits 61.3 tok/s.*</sub>

### Same-GPU Community Stacks (AMD Strix Halo `gfx1151 · 256 GB/s`)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (MTP)** | **100% Native** | **3,072 tok/s** | **82.9 tok/s** | **168.1 tok/s** |
| **This Engine (DFlash-2 Hybrid)** | **100% Native** | **2,960 tok/s** | **80.3 tok/s** | **168.0 tok/s** |
| [libosmos v0.39.2](https://github.com/mrsirg97-rgb/libosmos) | 100% Native | 1,921 tok/s | 63.8 tok/s | 136.9 tok/s |
| [llama.cpp Vulkan](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) | 100% Native | — | 22.2 tok/s | — |
| Upstream Crucible (Q4) | Quant Q4 | 2,880 tok/s | 69.5 tok/s | 148.0 tok/s |
| [Strata v0.2.44](https://github.com/Niko1221/Strata) | Quant FITQ2 | — | 42.8 tok/s | — |
| [Gufo v0.46.0](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) | Quant Q4_K_XL | 2,679 tok/s | 77.3 tok/s | 201.9 tok/s |
| [SuperRoc v0.26.6](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) | Quant FP4 | 2,639 tok/s | 91.9 tok/s | — |
| [Upstream Crucible v0.63.0](https://github.com/jaedync/crucible-strix-halo) | Quant EXL3 | 3,472 tok/s | 91.6 tok/s | 159.1 tok/s |
| [Strigid v0.8.0](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-31-strigid-v080-gfx1151-benchmark-results.md) | Quant IQ4_NL | 2,835 tok/s | 141.3 tok/s | 194.6 tok/s |

<sub>*Verified 2027-01-01 on AMD Strix Halo `gfx1151` (256 GB/s UMA). Versus external native `libosmos` (`v0.39.2` lossless BF16 at 140W; NemoChonk GPU unchanged through `v0.42.1`), this engine is **+59.9% faster in prompt**, **+29.9% faster in 1-user code decode** (and **+52.7% faster in prose**: 71.0 vs 46.5 tok/s, up to **194.7 tok/s** on CopySuffix code edits), and **+22.8% faster in 4-user decode** (168.1 vs 136.9 tok/s) — while beating quantized `Crucible v0.63.0 (EXL3)` in **4-user decode** (168.1 vs 159.1 tok/s), quantized `Gufo v0.46.0 (Q4_K_XL)` in **1-user decode** (82.9 vs 77.3 tok/s) and prompt, and quantized `Strigid v0.8.0 (IQ4_NL)` in **cold prompt** (3,072 / 2,814 @ 100K vs 2,835 / 2,657 @ 100K). On 256 GB/s UMA, lossy 4-bit trunks read fewer dense weight bytes per token and remain faster for pure single-stream decode when quantization is acceptable. Strata source: [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon).*</sub>

---

## Key Optimizations

- **Long-Window 10/15-Split DFlash-2 Attention & `-15 VGPR` Zero-Array Merge:** Adapts SGLang's split-KV occupancy scaling (`5 → 10 / 15` splits = `240–360` WGs on 40 CUs, HIP-Graph-static with dynamic short-context gating) and replaces register arrays in `BlockAttnMerge*` with a zero-array two-pass combine (`28 → 13` VGPRs, `0` spills), delivering **+2.9%** on 8.7K long-range edits (**185.7 tok/s**) and **+1.1% TG / +1.6% PP** at 12K (**75.9 tok/s**).
- **Conflict-Free `ds_load_b128` Pixtral WMMA Vision:** Pads `PixtralWmmaKernel` probability tiles to 16-byte-aligned 40-BF16 stride (`20` LDS banks, `0` spills, `0` VGPR increase), replacing 16 bank-conflicting `ds_load_u16` loads with conflict-free `ds_load_b128` vector loads — cutting 672×672 Pixtral vision latency by **-3.7% to -4.1%** (**1.70 s**) and warm 280×280 vision to **0.80 s** (**0.17 s** no-think).
- **Hardened Server, KV Checkpointing, XGrammar & HIP Device-Error Propagation:** Reserves shared-start host KV checkpoints with verified multi-tenant isolation, preserves non-ASCII EBNF literals in the XGrammar compiler cache, bounds HTTP upload/memory/FD admission with `POLLRDHUP` / `POLLHUP` disconnect detection and EMFILE backoff, locks unchecked HIP calls at zero with clean `dlclose` unmap and KV open-rollback hardening, and adds paired statistical benchmarking (`tools/rival/paired.py`).
- **Direct BF16 DFlash-2 Loader & Page-Cache Preservation:** Eliminates transient float32 host staging during DFlash-2 load (`keep_bf16=true`, single-pass validation, coalesced `32 → 1` sync, post-load `malloc_trim(0)`), delivering **22 s** MTP warm-cache boot and **384–561 MiB** settled host RSS with **38–46 GiB** Linux page cache retained after 4×100K stress.
- **128-Probe Bounded CPU `CopySuffix`, Zero-LDS-Wait DPP & Zero-Spill `gfx1151` Kernels:** Combines `< 1 µs` 128-probe CopySuffix (**194.7** edit / **183.4** deep), live `PromptViews`, spare-row DFlash-2, RDNA3.5 `row_xmask`/`permlanex16` reductions, 1,536-dim MTP shortlist, non-temporal `LoadOnce`, certified 0-ULP RaBitQ `ScreenBoundKernel`, and `16/20-WGP` `ExpertQueue` with **0 spills / 0 scratch across all 1,028 kernels** ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start (Podman & Docker)

Requires AMD Strix Halo (`gfx1151`, 96–128 GiB UMA), ROCm 10.2 (`/dev/kfd`, `/dev/dri`), **Podman** (rootless) or **Docker**, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included). For DFlash-2 Hybrid mode, also download [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (1.84 GB).

```bash
# 1. Build the OCI container image (works with both Podman and Docker; add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.8.0 BUILD_JOBS=4 ./build_fedora.sh
# Docker alternative:
CONTAINER_ENGINE=docker TAG=mistral5-nano-gfx1151:v1.8.0 BUILD_JOBS=4 ./build_fedora.sh

# 2A. Rootless Podman — Default MTP mode (168.1 C4, 82.9 code, 194.7 edit, 22 s boot, 66.4 GiB)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.8.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2B. Docker — Default MTP mode (add -v /path/to/dflash2:/dflash:ro and --dflash /dflash for Hybrid)
docker run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro mistral5-nano-gfx1151:v1.8.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2C. Zero-Latency DFlash-2 Hybrid (Podman or Docker: 168.0 C4, 165.3 C8 Tree, 1.70 s 672px vision)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro -v /path/to/dflash2:/dflash:ro localhost/mistral5-nano-gfx1151:v1.8.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --dflash /dflash --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, all GPU kernel test suites, `EXACT_512` parity verification, and the exact 262K-vocab PPL gate.

---

## License & Attribution

- **Engine Upstream & Open-Source Adaptations:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0, Copyright 2026 jaedync), with Apache-2.0 adaptations from [**sgl-project/sglang**](https://github.com/sgl-project/sglang) and [**mlc-ai/xgrammar**](https://github.com/mlc-ai/xgrammar), and MIT-licensed adaptations from [**strigid-ai/strigid**](https://github.com/strigid-ai/strigid) and [**gufo-org/gufo**](https://github.com/gufo-org/gufo). Full third-party notices and exact upstream commits are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model & Drafter Weights:** Not included — download official target weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional DFlash-2 drafter weights from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter**, upstream (`jaedync/crucible-strix-halo`), and contributors (`sgl-project/sglang`, `strigid-ai/strigid`, `gufo-org/gufo`) under Apache-2.0 Section 4(c)–(d).
