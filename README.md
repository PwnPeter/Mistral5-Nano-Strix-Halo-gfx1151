<h1 align="center">Mistral 5 Nano 95B on AMD Strix Halo (<code>gfx1151</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="AMD Strix Halo gfx1151 · Mistral 5 Nano 95B · 100% Native · Hybrid · Vision">
</p>

<p align="center">
  <code>gfx1151</code>-optimized C++/HIP &amp; Rust inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on <strong>AMD Strix Halo (128 GiB UMA, ROCm 10.2)</strong> — keeping <strong>100% native weights</strong>, Pixtral vision active (<strong>0.83 s</strong> MTP · <strong>0.87 s</strong> Hybrid · <strong>0.17 s</strong> warm no-think), 4 × 262K context, <strong>24 s</strong> direct-BF16 DFlash-2 boot (<strong>-37%</strong> host RSS · <strong>+7–9 GiB</strong> OS page cache kept), and <strong>0 spills across 1,028 kernels</strong>. Features a <strong>zero-latency hybrid speculative stack (MTP ↔ DFlash-2 + 128-probe CPU CopySuffix + live PromptViews)</strong> with <strong>0% switch tax</strong>, <strong>2,806 tok/s 100K PP</strong> (<strong>3,069 peak @ 25.6K</strong> · <strong>2,950 C1 100K</strong>), <strong>82.8 tok/s code</strong> (<strong>105.9 greedy JSON</strong> · <strong>194.6 CopySuffix edit</strong> · <strong>183.2 deep 128-probe edit</strong> · <strong>131.5 PromptViews</strong>), <strong>167.8 tok/s C4</strong>, <strong>81.9 tok/s at 100K C1</strong>, <strong>4/4 100K C4 needles</strong> across all modes, and <strong>12/12 bit-exact 512-token parity</strong> vs autoregressive decode.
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
> - **Runtime & fidelity:** ROCm 10.2, 4 × 262K context, **100% native** BF16 + MXFP8 + MXFP4 target weights (66.4 GiB base MTP / 69.4 GiB with DFlash-2; **24 s** DFlash-2 boot with direct BF16 loading), **Pixtral vision active** (0.83 s MTP / 0.87 s Hybrid cold; 0.32–0.36 s warm / 0.17–0.18 s warm no-think), exact 262K-vocab GPU PPL gate **PASS** (prose top-5 99.93%, code top-5 100.00%, code median KL 0.000333), **12/12 bit-exact 512-token parity** vs AR across MTP, DFlash-2 Linear, and DFlash-2 Tree, **15/15 bit-exact sampled parity** (`top_p`/`top_k`/`min_p`), **24/24** runnable GPU suites + **93/93** CTest host tests + **1,720/1,720** Rust unit tests + **108/108** static invariants passing, and **0 VGPR/SGPR spills & 0 scratch across 1,028 kernels** (`21/21` ISA checks PASS).

---

## Zero-Latency Hybrid Speculation (MTP ↔ DFlash-2 + CopySuffix)

A **zero-tax runtime arbiter** combines bounded **128-probe CPU CopySuffix** (`< 1 µs` median on 100K prompts) and live **PromptViews** with built-in **MTP-5** and optional **DFlash-2 / Spare-Row / Tree-DFlash2** (`--dflash`), staging hidden taps asynchronously with **0% switch tax** and **100% bit-identical output**:

| Regime | Active Drafter | Measured Throughput | Why It Wins |
| :--- | :--- | ---: | :--- |
| Code Editing & Refactoring | 128-Probe CPU CopySuffix + live PromptViews | **194.6 tok/s** (186.4 @ 8.7K · 183.2 deep · 131.5 numbered) | 128-probe / 4,096-cmp bounded host copy + true `match_len` PromptViews arbitration |
| Structured JSON & Math | DFlash-2 / Spare-Row + XGrammar DFA | **105.9 JSON** · **90.3 schema** · **93.7 math** | Free spare-row 2nd-choice branches + cached XGrammar DFA masks |
| Reasoning `[THINK]` & Prose | Native MTP-5 | **70.9 tok/s** (73.3 peak) | Lower UMA traffic per step during free-form reasoning |
| Long Context (24K – 262K) | Automatic MTP Handoff | **81.9 tok/s** @ 100K C1 | Avoids wide-verify DSA 100K bandwidth penalty with 0% switch tax |
| Multi-User (4 Concurrent) | Batched MTP + 16/20-WGP ExpertQueue | **167.8 C4** · **163.3 sum @ 100K C4** | Saturates all 4 streams with 0-LDS-wait DPP/permlanex16 reductions |

---

## Benchmarks

### Same-Machine Comparison: This Engine (100% Native) vs Upstream Crucible Lossy Q4

| Task | This Engine (MTP) | This Engine (DFlash-2 Hybrid) | Upstream Crucible (Q4) |
| :--- | ---: | ---: | ---: |
| Prompt 25.6K | **3,052 tok/s** | 2,900 tok/s | 2,880 tok/s |
| Prompt 100K | **2,806 tok/s** | 2,813 tok/s | 2,680 tok/s |
| Decode (1 user) | **70.9 tok/s** | 69.3 tok/s | 61.5 tok/s |
| Decode Code | **82.8 tok/s** | 80.1 tok/s | 69.5 tok/s |
| Code Edit (CopySuffix) | **194.6 tok/s** | 193.5 tok/s | — |
| Deep Edit (128-Probe) | **183.2 tok/s** | 182.4 tok/s | — |
| Greedy Code / JSON / Math | 104.6 / **105.9** / **93.7 tok/s** | **105.6** / 105.8 / **93.7 tok/s** | — |
| Structured JSON (XGrammar) | **90.3 tok/s** | **90.3 tok/s** | — |
| Sampled `top_p=0.95` (T=0.6) | 72.3 tok/s | **72.5 tok/s** | — |
| 100K Context (1 user) | 81.8 tok/s | **81.9 tok/s** | 59.0 tok/s |
| Decode (4 users) | **167.8 tok/s** | **167.8 tok/s** | 148.0 tok/s |
| 100K Context (4 users) | 153.5 tok/s | **153.9 tok/s** | 128.0 tok/s |
| Vision (Pixtral 30L) | **0.83 s** | 0.87 s | — |
| Boot (warm cache) | 27 s | **24 s** | — |
| Exact 512-tok vs AR | **4/4 exact** | **8/8 exact** | — |

<sub>*Measured on the exact `v1.7.0` build with deterministic fixed prompts (zero random nonces) at 4 × 262K with Pixtral vision active. Peaks: MTP hits **3,069 tok/s** at 25.6K PP (51.2K: 2,880 med / 2,903 peak · C1 100K warm: 2,950 · 4 × 100K agg: 2,815), 73.3 prose peak, 84.3 low-effort code peak, 167.8 tok/s C4 decode (165.0 wall agg), **4/4 100K C4 needles** (163.3 4-stream sum), **194.6** CopySuffix edit (186.4 @ 8.7K · **183.2** on 55-collision 128-probe deep edit · 131.5 numbered PromptViews), and **0.83 s** cold / 0.32 s warm / 0.17 s no-think vision; DFlash-2 Hybrid (Linear / Tree) boots in **24 s** (`-4 s` warm and `-16 s` post-4×100K vs v1.6.0, cutting settled host RSS by `-37%` and keeping `+6.9–9.1 GiB` more OS page cache), hits 2,909 peak PP @ 25.6K, 167.8 C4 decode, **162.3–162.5** 4-stream 100K sum (**4/4 needles** on both Linear and Tree), **0.87 s** Linear cold vision (0.34–0.36 s warm · 0.17–0.18 s no-think), and 4/4 exact 512-tok parity each (12/12 total vs AR). Sampled parity (seed=42, 15/15 bit-exact SHA-256 across all modes): `top_p=0.95` T=1.0 hits 62.7 tok/s, T=0.6 hits 72.5 tok/s, `top_k=40 + top_p=0.95` hits 69.3 tok/s, pure `top_k=40` hits 61.2 tok/s. Plain AR reference: 40.9–42.2 tok/s.*</sub>

### Same-GPU Community Stacks (AMD Strix Halo `gfx1151 · 256 GB/s`)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (MTP)** | **100% Native** | **3,052 tok/s** | **82.8 tok/s** | **167.8 tok/s** |
| **This Engine (DFlash-2 Hybrid)** | **100% Native** | **2,900 tok/s** | **80.1 tok/s** | **167.8 tok/s** |
| [libosmos v0.39.2](https://github.com/mrsirg97-rgb/libosmos) | 100% Native | 1,921 tok/s | 63.8 tok/s | 136.9 tok/s |
| [llama.cpp Vulkan](https://www.pondhousedata.com/blog/mistral-5-nano-nemochonk-local-benchmark) | 100% Native | — | 22.2 tok/s | — |
| Upstream Crucible (Q4) | Quant Q4 | 2,880 tok/s | 69.5 tok/s | 148.0 tok/s |
| [Strata v0.2.44](https://github.com/Niko1221/Strata) | Quant FITQ2 | — | 42.8 tok/s | — |
| [Gufo v0.46.0](https://github.com/gufo-org/gufo/blob/main/docs/internal/loom/nemochonk-nano-95b-a7b-preview/BENCHMARKS.md) | Quant Q4_K_XL | 2,679 tok/s | 77.3 tok/s | 201.9 tok/s |
| [SuperRoc v0.26.6](https://github.com/kingjones30/superroc/blob/main/docs/models/nemochonk-nano-95b-a7b/README.md) | Quant FP4 | 2,639 tok/s | 91.9 tok/s | — |
| [Upstream Crucible v0.63.0](https://github.com/jaedync/crucible-strix-halo) | Quant EXL3 | 3,472 tok/s | 91.6 tok/s | 159.1 tok/s |
| [Strigid v0.8.0](https://github.com/strigid-ai/strigid/blob/main/docs/2026-12-31-strigid-v080-gfx1151-benchmark-results.md) | Quant IQ4_NL | 2,835 tok/s | 141.3 tok/s | 194.6 tok/s |

<sub>*Verified 2027-01-01 on AMD Strix Halo `gfx1151` (256 GB/s UMA). Versus external native `libosmos v0.39.2` (lossless BF16, 140W; NemoChonk unchanged in v0.40.0), this engine is **+58.9% faster in prompt**, **+29.8% faster in 1-user code decode** (and **+52.5% faster in prose**: 70.9 vs 46.5 tok/s, up to **194.6 tok/s** on CopySuffix code edits), and **+22.6% faster in 4-user decode** (167.8 vs 136.9 tok/s) — while beating quantized `Crucible v0.63.0 (EXL3)` in **4-user decode** (167.8 vs 159.1 tok/s), quantized `Gufo v0.46.0 (Q4_K_XL)` in **1-user decode** (82.8 vs 77.3 tok/s) and prompt, and quantized `Strigid v0.8.0 (IQ4_NL)` in **cold prompt** (3,052 / 2,806 @ 100K vs 2,835 / 2,657 @ 100K). On 256 GB/s UMA, lossy 4-bit trunks read fewer dense weight bytes per token and remain faster for pure single-stream decode when quantization is acceptable. Strata source: [zhuxiangwei](https://github.com/zhuxiangwei/AI-MAX-395-Mistral-5-Nano) / [FITQ2](https://github.com/abliter8-ai/strata-fitq2-radeon).*</sub>

---

## Key Optimizations

- **Direct BF16 DFlash-2 Loader & Page-Cache Preservation:** Eliminates transient float32 host staging during DFlash-2 load (`keep_bf16=true`, single-pass header validation, direct fused QKV & interleaved Gate+Up H2D upload, coalesced `32 → 1` `pack_bad` sync, post-load `malloc_trim(0)`), cutting DFlash-2 boot to **24 s** (`-14%` warm / `-39%` post-4×100K), lowering settled host RSS by **-37%**, keeping **+6.9–9.1 GiB** more OS page cache, and speeding cold DFlash-2 Pixtral vision by **-20.7%** (`0.87–0.92 s`).
- **128-Probe Bounded CPU `CopySuffix` + Live `PromptViews` Arbitration:** Extends per-request CopySuffix probing from `32 → 128` (`4,096`-comparison cap, `< 1 µs` median on 100K prompts) with true `raw_match_len` arbitration and `DraftFromSlot` resume bypass — hitting **194.6 tok/s** on code edits, **183.2 tok/s** (**+4.0–4.2%**) on 55-collision deep edits, and **131.5 tok/s** on numbered code views.
- **Zero-LDS-Wait `gfx1151` DPP & `permlanex16` Reductions:** Replaces `__shfl_xor` cross-lane reductions with native RDNA3.5 `row_xmask` DPP and `permlanex16` across DSA, MoE router, shortlist, Pixtral vision, and DFlash-2 — delivering **167.8 tok/s** C4 and **0.83 s** cold / **0.17 s** warm no-think Pixtral vision.
- **Zero-Scratch Spare-Row DFlash-2 & Hardened Server/KV Runtime:** Packs 2nd-choice lateral candidates into idle `DecodeWidth<R>` buckets with `0` scratch, integrates upstream implicit `Constraint::OnlyCalls`, `/v1/responses` stream/JSON parity, atomic contended-stop KV write-ledger accounting, stack-safe iterative JSON/surrogate scans, and PCLMUL/carryless PNG CRC-32 folding.
- **2-Stage 1,536-Dim MTP Shortlist, Non-Temporal `LoadOnce` & RaBitQ `ScreenBoundKernel`:** Retains all prior lossless optimizations — 1,536-dim sign shortlist, `slc+dlc` non-temporal decode streaming, 2 MiB KFD huge-page guard, certified 0-ULP RaBitQ `top_p` / `top_k` sampling (**72.5 tok/s**), `16/20-WGP` CU-masked `ExpertQueue`, and **0 spills / 0 scratch across 1,028 kernels** ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md)).

---

## Quick Start (Podman & Docker)

Requires AMD Strix Halo (`gfx1151`, 96–128 GiB UMA), ROCm 10.2 (`/dev/kfd`, `/dev/dri`), **Podman** (rootless) or **Docker**, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (not included). For DFlash-2 Hybrid mode, also download [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (1.84 GB).

```bash
# 1. Build the OCI container image (works with both Podman and Docker; add --tests for GPU tests + PPL)
TAG=localhost/mistral5-nano-gfx1151:v1.7.0 BUILD_JOBS=4 ./build_fedora.sh
# Docker alternative:
CONTAINER_ENGINE=docker TAG=mistral5-nano-gfx1151:v1.7.0 BUILD_JOBS=4 ./build_fedora.sh

# 2A. Rootless Podman — Default MTP mode (167.8 C4, 82.8 code, 194.6 edit, 0.83 s vision, 66.4 GiB)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro localhost/mistral5-nano-gfx1151:v1.7.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2B. Docker — Default MTP mode (add -v /path/to/dflash2:/dflash:ro and --dflash /dflash for Hybrid)
docker run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro mistral5-nano-gfx1151:v1.7.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check

# 2C. Zero-Latency DFlash-2 Hybrid (Podman or Docker: 24 s boot, 167.8 C4, 0.87 s vision)
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro -v /path/to/dflash2:/dflash:ro localhost/mistral5-nano-gfx1151:v1.7.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --dflash /dflash --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

See [`VERIFY_FEDORA.md`](VERIFY_FEDORA.md) for strict `--network=none` verification, all GPU kernel test suites, `EXACT_512` parity verification, and the exact 262K-vocab PPL gate.

---

## License & Attribution

- **Engine Upstream & MIT Adaptations:** Built upon [**jaedync/crucible-strix-halo**](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0, Copyright 2026 jaedync), with MIT-licensed adaptations from [**strigid-ai/strigid**](https://github.com/strigid-ai/strigid) and [**gufo-org/gufo**](https://github.com/gufo-org/gufo). Full third-party notices and exact upstream commits are in [`NOTICE`](NOTICE) and [`crucible/docs/THIRD_PARTY.md`](crucible/docs/THIRD_PARTY.md).
- **Model & Drafter Weights:** Not included — download official target weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional DFlash-2 drafter weights from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter**, upstream (`jaedync/crucible-strix-halo`), and MIT contributors (`strigid-ai/strigid`, `gufo-org/gufo`) under Apache-2.0 Section 4(c)–(d).
