# Build & Verification Guide — Mistral 5 Nano 95B (`gfx1151`, v1.2.0)

## 1. Prerequisites

- **Hardware:** AMD Strix Halo (`gfx1151`, Ryzen AI Max+ 395 / Radeon 8060S, `96–128 GiB` UMA)
- **OS & Runtime:** Linux `x86_64`, ROCm `10.2` (`/dev/kfd`, `/dev/dri`), **rootless Podman**
- **Weights (not included):** Official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors

## 2. Verify Source Manifest & Build Container Images

```bash
# Dry-run plan + SHA256SUMS integrity verification (no container runtime needed)
./build_fedora.sh --plan --tests

# Build release serving image + GPU verification image (cap BUILD_JOBS to protect host RAM)
TAG=localhost/mistral5-nano-gfx1151:v1.2.0 BUILD_JOBS=4 ./build_fedora.sh --tests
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

## 3. Run GPU Unit Tests & Exact 262,144-Vocab Perplexity Gate

```bash
podman run --rm --network=none \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined \
  -v /path/to/model:/models:ro \
  localhost/mistral5-nano-gfx1151:v1.2.0-tests \
  bash -lc '
    ./nemochonk_gpu_tests && \
    ./nemochonk_dflash2_gpu && \
    ./nemochonk_rollback_gpu && \
    ./nemochonk_native_model_gpu /models && \
    ./nemochonk_kld_long_gpu /models
  '
```

Expected v1.2.0 gates: `0` GPU test failures, `0` VGPR/SGPR spills across `934` Wave32 kernels, exact 262,144-vocab PPL `11.13486` (prose) / `2.62746` (code).

## 4. Launch Isolated Serving Container

```bash
podman run --rm --name mistral5-nano \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined \
  -p 127.0.0.1:18028:18028 \
  -v /path/to/model:/models:ro \
  localhost/mistral5-nano-gfx1151:v1.2.0 \
  /models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 \
  --vision --thinking-loop-guard on --end-of-turn-guard on --default-thinking on --no-update-check
```

Then run the smoke & benchmark harness against the running server:

```bash
python3 tests/live/bench.py --base-url http://127.0.0.1:18028 --smoke
```
