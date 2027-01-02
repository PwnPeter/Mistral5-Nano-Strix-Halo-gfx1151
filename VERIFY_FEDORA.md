# Build & Verification Guide — Mistral 5 Nano 95B (`gfx1151`, v1.9.0)

## 1. Prerequisites

- **Hardware:** AMD Strix Halo (`gfx1151`, Ryzen AI Max+ 395 / Radeon 8060S, `96–128 GiB` UMA)
- **OS & Runtime:** Linux `x86_64`, ROCm `10.2` (`/dev/kfd`, `/dev/dri`), **Podman (rootless)** or **Docker**
- **Target Weights (not included):** Official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors
- **Optional DFlash-2 Drafter (not included):** [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (`1.84 GB`, `81` tensors)

## 2. Verify Source Manifest & Build Container Images

```bash
# Dry-run plan + SHA256SUMS integrity verification (no container runtime needed)
./build_fedora.sh --plan --tests

# Build release serving image + GPU verification image (Podman default; set CONTAINER_ENGINE=docker for Docker)
TAG=localhost/mistral5-nano-gfx1151:v1.9.0 BUILD_JOBS=4 ./build_fedora.sh --tests
CONTAINER_ENGINE=docker TAG=mistral5-nano-gfx1151:v1.9.0 BUILD_JOBS=4 ./build_fedora.sh --tests
```

Verify static repository invariants without touching any GPU:

```bash
(
  cd crucible
  python3 -B -m unittest \
    tests.test_{layering,layout_symbols,model_geometry,maintainability_ratchet,layer_loops,near_copies,no_copies} \
    tests.test_{quoted_includes,switch_lists,switch_ratchet,switch_registry,dead_kernels,format_seam,hip_schedule_flags,nemochonk_trunk_tools}
)
```

## 3. Strict Spill Audit, GPU Unit Tests & Exact 262,144-Vocab Perplexity Gate

```bash
podman run --rm --network=none \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined \
  -v /path/to/model:/models:ro \
  localhost/mistral5-nano-gfx1151:v1.9.0-tests \
  bash -lc '
    python3 /src/tools/kernel_regs.py check-spills --strict /build/lib/libcrucible_nemochonk.so && \
    ./nemochonk_native_head_gpu && \
    ./nemochonk_dflash2_gpu && \
    ./nemochonk_tree_gpu /models && \
    ./nemochonk_native_model_gpu /models && \
    ./nemochonk_kld_long_gpu /models
  '
```

Expected `v1.8.0` gates: `0` GPU test failures across all suites (`24/24` standalone GPU suites + real-weight `nemochonk_tree_gpu /models` `8/8` parity), `0` VGPR/SGPR spills and `0` private scratch across `1,028` kernels (`21/21` ISA checks PASS, `BlockAttnMerge*` at `13` VGPRs, `4× ds_load_b128` in `PixtralWmmaKernel`), `93/93` CTest host tests passing (`0` skipped), `1,761/1,761` Rust unit, formal listener replay, and integration tests passing (`0` ignored), `159/159` Python tests passing (`0` skipped), and exact 262,144-vocab PPL `PASS` (`prose top-5 99.93%`, `code top-5 100.00%`, `code median KL 0.000333`).

## 4. Launch Serving Container (Podman & Docker — MTP or Zero-Latency DFlash-2 Hybrid)

**Podman — Default MTP mode** (zero extra weights, `66.4 GiB` base, `168.1 C4`, `82.9 code`, `194.7` CopySuffix edit, `22 s` boot):

```bash
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro \
  localhost/mistral5-nano-gfx1151:v1.9.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

**Docker — Default MTP or DFlash-2 Hybrid mode** (pass `--group-add video --group-add render --ipc=host`; add `-v /path/to/dflash2:/dflash:ro` and `--dflash /dflash` for Hybrid, or `--dflash-tree` for Tree):

```bash
docker run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add video --group-add render \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro \
  mistral5-nano-gfx1151:v1.9.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

**Podman — Zero-Latency DFlash-2 Hybrid mode** (`69.4 GiB` base, direct BF16 loader, 10/15-split long-window DFlash-2, `168.0 C4`, `165.3 C8` Tree, `1.70 s` 672×672 vision):

```bash
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --ipc=host --security-opt seccomp=unconfined -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro \
  -v /path/to/dflash2:/dflash:ro \
  localhost/mistral5-nano-gfx1151:v1.9.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --dflash /dflash --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

## 5. Smoke & Exact 512-Token Parity Check

```bash
# Health, vision, strict tools, and scoring smoke
python3 tests/live/bench.py --base-url http://127.0.0.1:18028 --smoke

# Bit-identical 512-token greedy parity (run AR first with --mtp-window 0, then compare MTP / DFlash-2 / Tree)
python3 tests/exact_512.py --base-url http://127.0.0.1:18028 --mode ar --ids /path/to/prompt_ids.json --reference /tmp/ar_ref.json
python3 tests/exact_512.py --base-url http://127.0.0.1:18028 --mode mtp --ids /path/to/prompt_ids.json --reference /tmp/ar_ref.json
```
