<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native · Hybrid · Vision">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — keeping <strong>100% native weights</strong>, Pixtral vision active (<strong>0.79 s</strong> warm · <strong>0.17 s</strong> no-think · <strong>1.71 s</strong> at 672×672 via conflict-free <code>ds_load_b128</code>), 4 × 262K context, and <strong>0 spills across 1,028 kernels</strong>. Features a <strong>zero-latency hybrid speculative stack (MTP ↔ DFlash-2 + Rename-Aware 128-Probe CPU CopySuffix + Grammar-Forced XGrammar Drafting)</strong> with <strong>0% switch tax</strong>, <strong>ragged per-request DFlash-2 verify packing (+10.9% mixed C8 · +5.1% mixed C4)</strong>, <strong>rename-aware refactoring (+39.5% to 179.0 tok/s)</strong>, <strong>2,822 tok/s 100K PP</strong> (<strong>2,958 @ 15K</strong>), <strong>168.8 tok/s C4</strong> (<strong>161.6 C8</strong>), <strong>82.6 tok/s at 100K C1</strong>, <strong>4/4 100K C4 needles</strong>, and <strong>12/12 bit-exact 512-token parity</strong> vs autoregressive decode.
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
> - **Runtime & fidelity:** ROCm 10.2, 4 × 262K context, **100% native** BF16 + MXFP8 + MXFP4 target weights (66.4 GiB base MTP / 69.4 GiB with DFlash-2; **19 s** AR / **25–29 s** warm-cache DFlash-2 & MTP boot), **Pixtral vision active** (0.79 s warm / 0.17 s no-think at 280×280; 1.71–1.74 s at 672×672), **12/12 bit-exact 512-token parity** vs AR across MTP, DFlash-2 Linear, and DFlash-2 Tree, **6/6 0-ULP XGrammar structured JSON parity** vs AR, **15/15 bit-exact sampled parity** (`top_p`/`top_k`/`min_p`), **23/23** standalone GPU kernel suites + **8/8** real-weight tree GPU parity + **93/93** CTest host suites + **1,767/1,767** Rust tests + **179/179** Python tests passing (`0` skipped), and **0 VGPR/SGPR spills & 0 scratch across 1,028 kernels** (`21/21` ISA checks PASS).

---

## Zero-Latency Hybrid Speculation (MTP ↔ DFlash-2 + CopySuffix)

A **zero-tax runtime arbiter** combines request-isolated **Rename-Aware 128-Probe CPU CopySuffix** (`< 1 µs` median on 100K prompts), live **PromptViews**, and **0-ULP Grammar-Forced XGrammar Drafting** with built-in **MTP-5** and optional **DFlash-2 / Ragged-Batch / Spare-Row / Tree-DFlash2** (`--dflash`), staging hidden taps asynchronously with **0% switch tax** and **100% bit-identical output**:

| Regime | Active Drafter | Measured Throughput | Why It Wins |
| :--- | :--- | ---: | :--- |
| Code Editing & Refactoring | Rename-Aware 128-Probe CopySuffix + PromptViews | **194.7 edit** · **179.0 rename (+40.5%)** · **186.9 @ 8.7K** | Learns up to 8 request-local identifier renames on the fly + 128-probe host copy |
| Structured JSON & Math | Grammar-Forced XGrammar + DFlash-2 / Spare-Row | **105.7 JSON** · **91.7 schema** · **77.2 dense (+8.3%)** | Extends single-legal DFA runs for free and trims illegal neural draft suffixes (0-ULP) |
| Medium Context (6K – 16K) | 10/15-Split Long-Window DFlash-2 | **103.8 tok/s** @ 7.3K · **98.9** @ 15K (2,958 PP) | Scales split-KV occupancy (`240–360` WGs) with zero-array `-15 VGPR` combine |
| Reasoning `[THINK]` & Prose | Native MTP-5 | **73.3 tok/s** prose · **81.4 tok/s** code | Lower UMA traffic per step during free-form reasoning |
| Long Context (24K – 262K) | Automatic MTP Handoff | **82.6 tok/s** @ 100K C1 (2,822 PP) | Avoids wide-verify DSA 100K bandwidth penalty with 0% switch tax |
| Multi-User (4–8 Concurrent) | Ragged Per-Request DFlash-2 + 16/20-WGP ExpertQueue | **168.8 C4** · **161.6 C8** · **137.8 ragged (+10.9%)** | Allocates verify rows by per-request confidence + completion-aligned prefill tail-flush |

---

## Benchmarks

### Same-Machine Comparison: This Engine (100% Native) vs Upstream Crucible Lossy Q4

| Task | This Engine (MTP) | This Engine (DFlash-2 Hybrid) | Upstream Crucible (Q4) |
| :--- | ---: | ---: | ---: |
| Prompt 15K | — | **2,958 tok/s** | — |
| Prompt 25.6K | **2,920 tok/s** | 2,917 tok/s | 2,880 tok/s |
| Prompt 51.2K | **2,825 tok/s** | 2,822 tok/s | — |
| Prompt 100K | 2,801 tok/s | **2,822 tok/s** | 2,680 tok/s |
| Decode (1 user) | **73.3 tok/s** | 71.8 tok/s | 61.5 tok/s |
| Decode Code | **81.4 tok/s** | 79.3 tok/s | 69.5 tok/s |
| Code Edit (CopySuffix) | **194.7 tok/s** | 193.5 tok/s | — |
| Rename Refactor (CopySuffix) | **179.0 tok/s** | 177.8 tok/s | — |
| Deep Edit (128-Probe) | **183.4 tok/s** | 182.4 tok/s | — |
| Greedy Code / JSON / Math | 103.6 / **105.7** / **93.5 tok/s** | **103.8** / 105.3 / 93.3 tok/s | — |
| Structured JSON (Schema / Dense) | **91.7** / **77.2 tok/s** | 91.3 / 77.0 tok/s | — |
| Sampled `top_p=0.95` (T=0.6) | 72.5 tok/s | **72.5 tok/s** | — |
| 100K Context (1 user) | 82.5 tok/s | **82.6 tok/s** | 59.0 tok/s |
| Decode (4 users) | 168.6 tok/s | **168.8 tok/s** | 148.0 tok/s |
| Decode (8 users uniform / ragged) | 154.6 / — tok/s | **161.6** / **137.8 tok/s** | — |
| 100K Context (4 users) | 159.2 tok/s | **159.7 tok/s** | 128.0 tok/s |
| Vision (280px / 672px) | **0.79 s** / **1.71 s** | 0.85 s / 1.72–1.74 s | — |
| Cache Breakpoints Turn-2 (`POST /v1/messages`) | **0.42 s** (3.00×) | **0.43 s** (2.90×) | — |
| Exact 512-tok vs AR | **4/4 exact** | **8/8 exact** | — |

<sub>*Every figure above was measured directly on the exact `v1.9.0` build with deterministic fixed prompts (zero random nonces) at 4 × 262K with Pixtral vision active in a single continuous warm-chassis run per mode. Matched head-to-head vs `v1.8.0` on identical prompts: **Rename-Aware CopySuffix** jumps 127.5 → 177.8 DFlash-2 (**+39.5%**) and 179.0 MTP (**+40.5%**, bit-exact); **Ragged Mixed-Horizon C8** jumps 124.3 → 137.8 tok/s (**+10.9%**, 276.7 → 297.8 sum); **Ragged C4** jumps 109.3 → 114.8 tok/s (**+5.1%**); **C8 Uniform** jumps 158.0 → 161.6 tok/s (**+2.3%**); **Dense Forced XGrammar JSON** jumps 71.3 → 77.0 DFlash-2 (**+8.0%**) and 77.2 MTP (**+8.3%**, **2.26×** AR 34.1, 0-ULP); **Cluster Schema JSON** reaches 91.3–91.7 tok/s (**2.68×** AR 34.3, 0-ULP); **Concurrent C4 Arrival TTFT** drops 1.062 → 1.040 s mean (**-2.1%**, 0.919 s warm); **100K C1** reaches 82.6 tok/s / 2,822 tok/s PP (**4/4 100K C4 needles** in both MTP & DFlash-2). Parity gates: **12/12** `EXACT_512` vs AR (40.8–42.2 tok/s), **6/6** XGrammar JSON 0-ULP vs AR, and **15/15** bit-exact sampled (`seed=42`: `min_p`, `top_p@T1.0`, `top_p@T0.6`, `top_k=40`, `top_k+top_p`).*</sub>

### Same-GPU Community Stacks (AMD Strix Halo `gfx1151 · 256 GB/s`)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (MTP)** | **100% Native** | **2,920 tok/s** | **81.4 tok/s** | **168.6 tok/s** |
| **This Engine (DFlash-2 Hybrid)** | **100% Native** | **2,958 tok/s** | **79.3 tok/s** | **168.8 tok/s** |
| [libosmos v0.39.2](https://github.com/mrsirg97-rgb/libosmos) | 100% Native | 1,921 tok/s | 63.8 tok/s | 136.9 tok/s |
| [llama.cpp Vulkan](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) | 100% Native | — | 22.2 tok/s | — |
| Upstream Crucible (Q4) | Quant Q4 | 2,880 tok/s | 69.5 tok/s | 148.0 tok/s |
| [Strata v0.2.44](https://github.com/Niko1221/Strata) | Quant FITQ2 | — | 42.8 tok/s | — |
| [Gufo v0.46.0](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) | Quant Q4_K_XL | 2,679 tok/s | 77.3 tok/s | 201.9 tok/s |
| [SuperRoc v0.26.6](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) | Quant FP4 | 2,639 tok/s | 91.9 tok/s | — |
| [Upstream Crucible v0.63.0](https://github.com/jaedync/crucible-strix-halo) | Quant EXL3 | 3,472 tok/s | 91.6 tok/s | 159.1 tok/s |
| [Strigid v0.8.0](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-31-strigid-v080-gfx1151-benchmark-results.md) | Quant IQ4_NL | 2,835 tok/s | 141.3 tok/s | 194.6 tok/s |

<sub>*Re-verified 2027-01-02 on AMD Strix Halo `gfx1151` (256 GB/s UMA; upstream releases checked through `libosmos v0.42.1`, `SuperRoc v0.29.0`, `Strigid v0.8.1`, `Strata v0.2.49` — NemoChonk `gfx1151` figures unchanged). Versus external native `libosmos` (140W), this engine is **+54.0% faster in prompt**, **+27.6% faster in 1-user code decode** (**+57.6% faster in prose**: 73.3 vs 46.5 tok/s, up to **194.7 tok/s** on CopySuffix edits and **179.0 tok/s** on identifier renames), and **+23.3% faster in 4-user decode** (168.8 vs 136.9 tok/s) — while beating quantized `Crucible v0.63.0 (EXL3)` in **4-user decode** (168.8 vs 159.1 tok/s), quantized `Gufo v0.46.0 (Q4_K_XL)` in **1-user decode** (81.4 vs 77.3 tok/s) and prompt, and quantized `Strigid v0.8.0 (IQ4_NL)` in **prompt** (2,958 / 2,822 @ 100K vs 2,835 / 2,657 @ 100K). On 256 GB/s UMA, lossy 4-bit trunks read fewer dense bytes per token and remain faster for pure single-stream decode when quantization is acceptable. Strata source: [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon).*</sub>

---

## Key Optimizations

- **Ragged Per-Request DFlash-2 Verify Packing:** Calibrates per-request selector confidence and dynamically distributes shared `DecodeRows()` across heterogeneous concurrent batches (default ON in fast mode), delivering **+10.9%** on mixed-horizon C8 (**137.8 tok/s**), **+5.1%** on mixed C4 (**114.8 tok/s**), **+2.3%** on uniform C8 (**161.6 tok/s**), and **168.8 tok/s** C4 with **0-ULP** parity.
- **Request-Isolated Rename-Aware `CopySuffix`:** Learns up to 8 short multi-token identifier renames per request inside the `< 1 µs` 128-probe CPU suffix drafter (zero cross-request leakage, zero-allocation hot path), accelerating refactoring workloads by **+39.5% to +40.5%** (**177.8–179.0 tok/s** vs 127.5 in `v1.8.0`, bit-exact) while preserving **194.7 tok/s** verbatim edits and **183.4 tok/s** deep 128-probe edits.
- **0-ULP Grammar-Forced XGrammar Drafting & Linear Trimming:** Extends single-legal DFA forced token runs for free and trims illegal speculative draft suffixes before verification across C1, C4, and Tree modes, boosting dense forced JSON by **+8.0% to +8.3%** (**77.0–77.2 tok/s**, **2.26×** AR) and schema JSON to **91.3–91.7 tok/s** (**2.68×** AR) with **6/6** bit-exact AR parity.
- **Completion-Aligned Prefill Tail-Flush & Mid-Prefill `cache_breakpoints`:** Grants a bounded `+80 ms` scheduler grace when a single-command prefill tail (`<= 256` rows) can finish immediately without piggybacking cold prompts (**-2.1%** mean / **-2.6%** warm C4 arrival TTFT), and adds Anthropic `cache_control: ephemeral` mid-prefill breakpoints (`POST /v1/messages`, **2.9–3.0×** Turn-2 speedup) plus KV spill observability and `gfx1151` granule-24 alignment.
- **10/15-Split Long-Window DFlash-2, Conflict-Free `ds_load_b128` Pixtral Vision & Zero-Spill `gfx1151` Kernels:** Combines `10/15`-split DFlash-2 attention (`-15` VGPR `BlockAttnMerge*`), bank-conflict-free `4× ds_load_b128` Pixtral vision (**0.79 s** warm / **0.17 s** no-think 280px, **1.71 s** 672px), direct BF16 DFlash-2 loader, non-temporal `LoadOnce`, 0-ULP RaBitQ `ScreenBoundKernel`, and `16/20-WGP` `ExpertQueue` with **0 spills / 0 scratch across all 1,028 kernels** ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start (Podman & Docker)

Requires AMD Strix Halo (`gfx1151`, 96–128 GiB UMA), ROCm 10.2 (`/dev/kfd`, `/dev/dri`), **Podman** (rootless) or **Docker**, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included). For DFlash-2 Hybrid mode, also download [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (1.84 GB).

```bash
# 1. Build the OCI container image (works with both Podman and Docker; add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.9.0 BUILD_JOBS=4 ./build_fedora.sh
# Docker alternative:
CONTAINER_ENGINE=docker TAG=mistral5-nano-gfx1151:v1.9.0 BUILD_JOBS=4 ./build_fedora.sh

# 2A. Rootless Podman — Default MTP mode (168.6 C4, 81.4 code, 194.7 edit, 179.0 rename, 66.4 GiB)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.9.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2B. Docker — Default MTP mode (add -v /path/to/dflash2:/dflash:ro and --dflash /dflash for Hybrid)
docker run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro mistral5-nano-gfx1151:v1.9.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2C. Zero-Latency DFlash-2 Hybrid (Podman or Docker: 168.8 C4, 161.6 C8, 137.8 ragged C8, 82.6 @ 100K)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro -v /path/to/dflash2:/dflash:ro localhost/mistral5-nano-gfx1151:v1.9.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --dflash /dflash --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, all GPU kernel test suites, `EXACT_512` parity verification, and the exact 262K-vocab PPL gate.

---

## License & Attribution

- **Engine Upstream & Open-Source Adaptations:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0, Copyright 2026 jaedync), with Apache-2.0 adaptations from [**sgl-project/sglang**](https://github.com/sgl-project/sglang) and [**mlc-ai/xgrammar**](https://github.com/mlc-ai/xgrammar), and MIT-licensed adaptations from [**strigid-ai/strigid**](https://github.com/strigid-ai/strigid), [**gufo-org/gufo**](https://github.com/gufo-org/gufo), [**franzmoca/muse-glimmer-gufo-extension**](https://github.com/franzmoca/muse-glimmer-gufo-extension), and [**jesdga95/basalt**](https://github.com/jesdga95/basalt). Full third-party notices and exact upstream commits are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model & Drafter Weights:** Not included — download official target weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional DFlash-2 drafter weights from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter**, upstream (`jaedync/crucible-strix-halo`), and contributors (`sgl-project/sglang`, `strigid-ai/strigid`, `gufo-org/gufo`, `franzmoca/muse-glimmer-gufo-extension`, `jesdga95/basalt`) under Apache-2.0 Section 4(c)–(d).
