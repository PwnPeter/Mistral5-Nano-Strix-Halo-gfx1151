# Verifying Astra Wave 10

This checkout was prepared on a live Fedora host. **Sections 1 and 2 cover offline work.** The remaining sections are an acceptance checklist for a separate, owner-authorized, idle GPU window. They contain no GPU or server launcher. Leave the production and rollback containers, images, volumes and model files alone.

## 1. Check the source and build plan

From the repository root, the following commands require no device and create no images. The delivery tests substitute a temporary command recorder for Podman.

```bash
./build_fedora.sh --plan --tests
python3 -B tests/check_delivery.py
```

The two output tags are `localhost/mistral5-nano-astra:wave10` and `localhost/mistral5-nano-astra:wave10-tests`. The plan checks `SHA256SUMS`, derives the source revision and prints a rootless check plus two builds. There is no implicit version probe or launch. For an authorized build, `./build_fedora.sh --tests` builds both tags separately from any trial. Run `./build_fedora.sh --sums` only after intentionally changing a file under `crucible` or `tests/live`.

The default optimization masks are `NEMOCHONK_WAVE7=239`, `NEMOCHONK_WAVE8=255`, `NEMOCHONK_WAVE9=255` and `NEMOCHONK_WAVE10=255`. Both images carry the four validated decimal integers in the corresponding `io.crucible.nemochonk.wave7`, `.wave8`, `.wave9` and `.wave10` labels. For a scheduling control, run the plan below. Give each control its own tag. The source ID identifies the engine files. The label and manifest digest distinguish builds with different masks.

```bash
NEMOCHONK_WAVE10=254 TAG=localhost/mistral5-nano-astra:wave10-c4-control ./build_fedora.sh --plan --tests
cmp FINAL_SUMMARY.md docs/waves/WAVE_10_FINAL_SUMMARY.md
cmp ARCHITECTURE.md docs/waves/WAVE_10_ARCHITECTURE.md
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c docs/waves/SHA256SUMS
```

These static checks need Python and Git. They run no model code.

```bash
(
  cd crucible
  python3 -B -m unittest tests.test_{layering,layout_symbols,model_geometry,maintainability_ratchet,layer_loops,near_copies,no_copies} \
    tests.test_{quoted_includes,switch_lists,switch_ratchet,switch_registry,dead_kernels,format_seam,hip_schedule_flags,nemochonk_trunk_tools}
)
```

## 2. Run offline checks in a compiler container

The shared local Wave 9 test image supplies ROCm 10.2, CMake, Ninja, a host compiler and Python. Mount the Wave 10 source read-only. Point the compiler at a private, writable scratch directory. The old model binaries inside the image are never invoked.

Before any trial, check the owner's inactivity controls and production priority. Inspect service definitions and rollback dependencies, existing images and available space on both filesystems. Record the inventory privately. Stop if the machine lacks headroom. The example uses an existing shared compiler image and creates no images.

```bash
set -euo pipefail
umask 077
OUT=$(mktemp -d "$HOME/astra-wave10.XXXXXXXX")
AUDIT="$OUT/offline-audit.txt"
STORE=$(podman info --format '{{.Store.GraphRoot}}')
test "$(podman info --format '{{.Host.Security.Rootless}}')" = true
REPO=localhost/mistral5-nano-astra
DIGEST=sha256:63870ea296593ed48e1ca0fe60ebc3a20b05967d68e739175a20d8c6ef361e7f
TOOL="$REPO@$DIGEST"
TOOL_ID=81b306919f6503325ff60f53df606acfdce663514de31b1d9b443f11baf91595
test "$(podman image inspect "$TOOL" --format '{{.Id}} {{.Digest}}')" = "$TOOL_ID $DIGEST"
{ date -Is; df -B1 / "$STORE"; podman images --no-trunc --digests; } >> "$AUDIT"
```

Each check owns one container. The trap targets its returned ID even if the command fails. The audit records inventory, identities, mounts, ports and cleanup. Keep compiler diagnostics separate. Never include request bodies, secrets or environment dumps in the audit.

```bash
offline_check() (
  set -euo pipefail
  test "$(podman info --format '{{.Host.Security.Rootless}}')" = true
  test "$(podman image inspect "$TOOL" --format '{{.Id}} {{.Digest}}')" = "$TOOL_ID $DIGEST"
  { date -Is; df -B1 / "$STORE"; podman images --no-trunc --digests; } >> "$AUDIT"
  cid=$(podman create --pull=never --network=none --cpus="${OFFLINE_CPUS:-2}" --cpu-shares=160 --memory=15g --pids-limit=384 \
    --env NEMOCHONK_WAVE7="${NEMOCHONK_WAVE7-239}" \
    --env NEMOCHONK_WAVE8="${NEMOCHONK_WAVE8-255}" \
    --env NEMOCHONK_WAVE9="${NEMOCHONK_WAVE9-255}" \
    --env NEMOCHONK_WAVE10="${NEMOCHONK_WAVE10-255}" \
    --env CTEST_TIMEOUT="${CTEST_TIMEOUT:-120}" \
    --cap-drop=ALL --security-opt=no-new-privileges --security-opt=label=disable -v "$PWD":/w:ro -v "$OUT":/work:rw --workdir /w \
    --entrypoint /bin/bash "$TOOL" /w/tests/offline_fedora.sh "$@")
  cleanup_offline() {
    podman rm -f "$cid" >/dev/null
    if podman container exists "$cid"; then exit 1; else test "$?" -eq 1; fi
    { date -Is; echo "$cid removed, shared compiler image retained"; df -B1 / "$STORE"; } >> "$AUDIT"
  }
  trap cleanup_offline EXIT
  echo "NemoChonk Astra Wave 10 $1 $TOOL $TOOL_ID $cid $PWD:/w:ro $OUT:/work:rw internal port none" >> "$AUDIT"
  podman start "$cid" >/dev/null
  ports=$(podman port "$cid")
  printf 'podman port %s %s\n' "$cid" "${ports:-none}" >> "$AUDIT"
  if [[ -z $ports ]]; then echo "no published port" >> "$AUDIT"; else exit 1; fi
  status=$(podman wait "$cid")
  podman logs "$cid"
  echo "exit $status" >> "$AUDIT"
  test "$status" = 0
)
```

Run individual stages as needed. The compiler runner refuses device access. Both host modes use the recorded PyTorch parity input. `kernels` runs translated C++ on the CPU. The additional `network` stage generates a nine-sublayer synthetic checkpoint in the private scratch directory, then compares a scalar reference with the CPU translation of the HIP network. Use a fresh scratch directory per configuration. No checkpoint mount is needed. `isa` emits assembly and checks all kernels in the plugin and drafter. `compile` links the plugin and the test targets without executing device binaries.

```bash
CTEST_TIMEOUT=360 offline_check host-all
OFFLINE_CPUS=4 offline_check scales
offline_check kernels
offline_check network
offline_check encode
offline_check c1-wave10
offline_check c4-wave10
offline_check isa
offline_check compile
```

The optional `scales` stage needs 1.125 GiB of temporary shard space. It runs serial, reader, reader and serial sweeps over generated W1 and W2 scale data. Require 12,288 byte-identical matrices each time and 11,520 staged matrices in each reader run. The temporary shard directory is private and released on exit. Use four CPU cores to reproduce the loader comparison.

The `encode` stage compares the old and grouped Strands encoders on generated 9,216 × 3,072 BF16 and 4,096 × 3,072 MXFP8 inputs. It alternates order over six runs. Check exact equality of the LUT, offsets, payload, dimensions and format. The clock excludes input generation, storage and upload. The host Strand test also compares all BF16 bit patterns over 254 normal power-of-two scales.

The `c1-wave10` comparison uses W10=255 and W10=0 on the same short synthetic model. It compares all proposal IDs, parents, branch flags and FP32 target logits byte for byte over eight greedy and keyed windows. A positive margin deliberately creates an empty packet. Check rollback and the next true roots. For long C1, `offline_check kernels test_ops` compares the original and fused cache writes, index queries, selected IDs, route outputs and prepared heads. Include an odd width across 16,384, a branched 100,003-position window and a ragged batch.

The `c4-wave10` comparison fixes the lead policy in both arms. W10=1 disables the other seven changes. Rotate the slots, keep different suffix lengths and check proposals and all 35 target rows across widths 4, 10, 8, 9 and 4. Forced acceptance gives no estimate of real yield. The host scheduler test separately checks warm and cold leads, permutations, invalid inputs and the cumulative limit.

For the full network comparison, repeat `network` with `NEMOCHONK_WAVE10=0` in a fresh directory. Compare every reported KL, the six proposal windows, first proposals and replay checks. The default W7/W8/W9 masks are 239/255/255. W10=0 selects the Wave 9 algorithms. W9=0 plus W10=0 selects the earlier eight-row donor policy. W7 bit 16 remains retired. All controls retain the high-reuse tile.

After the link step, check the artifacts using Python and GNU readelf on the host. This reads the bundled ELF sections without loading the plugin or starting any binary. For the pinned ROCm 10.2 toolchain it also checks the AMDGPU metadata of the shipping plugin and every test code object. Check the 932 default plugin entries separately from the repeated kernel records in the 28 test programs. Require zero scratch and spills in both.

```bash
python3 -B tests/isa/linked.py "$OUT/cmake"
```

Use `host` for 22 NemoChonk CTests or `host-all` for all 84 offline CTests. The runner sets `NEMOCHONK_PARITY_RECORD` to the bundled compressed oracle. That test executes the normal parity binary with recorded PyTorch input. A missing or corrupt fixture must fail. Require zero skips. Use `CTEST_TIMEOUT=360` on a shared compiler host if 120 seconds is too short. Check 932 gfx1151 kernels, 90 standalone decode variants at ten widths, zero SGPR and VGPR spills, zero private scratch and zero loop barriers in standalone Strands projections.

The default CPU run covers 18 suites. It uses bounded cases for wide residuals, scan, tile products, gather and experts. The emulator assigns four cooperating GDP workgroups to separate CPU processes. At 129 and 255 rows it checks a complete ring panel followed by a one-row or 127-row tail. GPU memory ordering and the full-size cases remain device gates. To repeat the nine-row regression alone, use `offline_check kernels test_native_decode`. Require the DSA check for every width from 1 through 16, including guard columns and inactive rows.

Check four `C4 prior` rows and four reordered `C4 MTP` calls with four root comparisons each. Require ≤10 target rows per call and ≤8.8 on every prefix starting with zero credit. A cold stream gets its root and a lookup may keep its first match. In the W9=0, W10=0 control the old budget allows at most eight rows, including the 3/1/3/1 case. Rejecting a suffix must leave the true next root intact. Also check the mixed acceptance window, long contexts and both draft trees. Keep the existing median KL limit of 0.003 nats and per-row limit of 0.05 nats.

The DFlash emulator must report identical output, history, matrix, drafter KV and next draft bits for 1/6/16 rows after accepting six tokens. Check the 20-token prompt capture against the CPU drafter. Inspect the 9- and 16-query split selection cases, the 100,003-key merge, the mixed-slot publication and the inclusive packet margin. Check bitwise parity of fused index normalization, 5–10-row paired grids, staging of a 4/3/2/1 target across a page boundary, four-matrix GDP input restoration and the expert activation scales. For both aligned and bounded BF16 tiles require 32 vector stores per lane across 256 threads, 24 KiB LDS and 208–212 VGPRs. Check the paged 100,003-position score and gather comparisons, the two `causal_landmarks` batches with future decoys, one-barrier wave-local expert and GDP paths, and byte equality of the combined routing, pack and prepared merge. The bounded tile test covers split Q/K/V destinations at 33 and 256 rows with the production output strides.

The default kernel suite includes the 16K vision layout check. To run it alone use `offline_check kernels vision_arena`. It verifies 126 resident and 144 streamed BF16 slices, reserves virtual addresses for shared scratch and checks five synthetic layers across both regions of the single mapped slot, rejects a live-slot overwrite and reuses the allocation for a second image. It uses no checkpoint. The delivery suite independently checks each layer's byte count against the supplied checkpoint headers. Compilation also regenerates the 16K CPU and device test programs. Preserve the private audit after removing any unneeded build artifacts in the dedicated scratch directory.

## 3. Isolated GPU acceptance only

These steps need an authorized evaluator and an idle machine with enough UMA for the model. Never run them alongside production. Repeat the inventory and dependency review from section 2. Resolve **both** new images by full manifest digest and verify the corresponding immutable local IDs. The tags are discovery names only.

```bash
pin_image() {
  local tag=$1 digest id ref
  test "$(podman info --format '{{.Host.Security.Rootless}}')" = true
  read -r digest id < <(podman image inspect "$tag" --format '{{.Digest}} {{.Id}}')
  [[ $digest =~ ^sha256:[0-9a-f]{64}$ && $id =~ ^[0-9a-f]{64}$ ]]
  ref="$REPO@$digest"
  test "$(podman image inspect "$ref" --format '{{.Digest}} {{.Id}}')" = "$digest $id"
  printf '%s %s %s\n' "$tag" "$ref" "$id" >> "$AUDIT"
  printf '%s\n' "$ref"
}
SERVER_IMAGE=$(pin_image "$REPO:wave10")
TEST_IMAGE=$(pin_image "$REPO:wave10-tests")
```

For every job use rootless Podman with the verified reference and `--pull=never`. Record the date, engine, repository, digest, ID, container ID, each mount in both directions and its mode, internal port and effective `podman port` result. Explicitly record the absence of a port on device-only jobs. Keep port 18028 inside the isolated network namespace. A benchmark client can join that namespace. If publication is necessary, bind exclusively to loopback.

Use the following argument sets in the evaluator. Only the optional DFlash regression needs the second model. Mount the output directory at `/out` read-write and `tests/live` at `/live` read-only for the client. Never mount weights read-write.

```bash
MODEL_ARGS=(-v "$MODEL":/models:ro )
OPTIONAL_DRAFT=(-v "$DFLASH":/dflash:ro )
SERVE=(/models --port 18028 --ctx 262144 --streams 4 --fit off --host-reserve-mib 12288 --vision
       --thinking-loop-guard on --end-of-turn-guard on --thinking-answer-room auto
       --default-max-tokens max --default-thinking on --no-update-check
       --allowed-host 127.0.0.1:18028 --allowed-host localhost:18028)
```

Before loading the real model, use the test image in `/build/bin` to exercise the device tests and the small synthetic network. Require all 11 leaderboard suites to pass with `GPU_UNIT_TEST_FAILURES=0`. The nine-layer model must match its rebuilt DFlash prompt snapshot and prompt logits as well as positions 20–25 in both the 16- and nine-row verification windows. In particular, check `nemochonk_native_decode_gpu` at nine input rows and four output channels. At row 1, output 7 must keep the sentinel bits `0x7f7f7f7f`. Require the scan ring and wide panels to match at 2,035, 6,515 and 9,203 rows, including recurrent state, history, padding and canaries. An exactness failure blocks speed comparisons.

```bash
for t in native_decode native_fused native_head huffman linear gdp dsa ops native_select native_experts native_scan \
         native_attend native_gather native_tile native_wide native_prefill g64 batch_decode routed_grouped_moe sparse_w2 \
         dflash2; do
  ./nemochonk_${t}_gpu
done
./nemochonk_native_model reference /tmp/short
./nemochonk_native_model_gpu check /tmp/short
```

## 4. Live performance and quality gates

Use the server image and `SERVE` on the isolated evaluator. Record time to readiness and memory before start, after load, at peak and after cleanup. Measure warm and cold checkpoint caches separately. Test the first image with an empty image cache, repeat it, then check text-only responses again. This exercises the shared arenas and reports the extra image latency.

The following commands belong inside the separate benchmark client. The corpus files contain public repository token IDs for the PPL test and must be kept separate from the audit.

```bash
client() { python3 /live/bench.py --text /src --out /out/metrics.jsonl "$@"; }
client smoke
client pp
client c1
client c4
client long
client long4
client score
client corpus --text-out /out
```

Check zero cached tokens on cold prompts. Measure the default native MTP-5 configuration with profiling off. Confirm tools, reasoning effort, both thinking guards, completion logprobs, metrics and host filtering. Require four 262,144-token slots, ≤71.0 GiB peak UMA, readiness within 19 s and the two-color vision test within 1.2 s. Include the lazy 104 MiB mapping after the first image. Measure the cold boot target of 65.2 GiB before any image. Verify first image, repeat image, then text to exercise arena reuse.

| Metric | Astra Wave 9 measured | Wave 10 acceptance target in tokens/s unless noted |
|---|---:|---:|
| Cold PP at 6.5K / 25.6K / 51.2K | 2,917.7 / 2,991.9 / 2,894.8 | ≥2,940 / ≥3,030 / ≥2,920 |
| Short C1 prose / code / low | 65.18 / 70.59 / 75.50 | ≥66 / ≥73 / ≥78 |
| Short C4 aggregate / decode-only | 151.22 / 153.84 | 156–162 aggregate |
| 100K C1 PP / generation | 2,792.6 / 64.20, True | Preserve recall, compare generation to Opus W9 at 67.19 |
| 100K C4 PP / aggregate / sum | 2,805.3 / 136.05 / 143.55 | ≥2,825 / 140–145 / 147–153 and 4/4 needles |
| Full C4 rows and time per pass | 7.85 and 50.42–52.59 ms | 8.0–8.5 and 49.5–50.0 ms or less |
| Per-stream tokens per full pass | 1.93 on the reported stream | 1.95–2.05 |

Record aggregate counts, elapsed time, widths, acceptance and token rates. Separate wall throughput, decode-only throughput and the sum of stream rates. Retain the four per-slot needle outcomes. Compare the same cold prompts and seeds, then repeat with reuse. Test the 32,768-position selector transition, 32/33-token prompt boundary and mixed C2–C4 rollback. Separate steady C4 from arrival and drain. Four roots share up to six additional rows, including lookup. Reject any pass above ten, or any prefix from empty credit above 8.8. Weak leads can give fewer than eight rows. Never add filler. DFlash uses its own geometry.

Fix W7/W8/W9=239/255/255. Compare W10=255 with 254 for the warm lead adjustment, 253 for eight-row read-ahead, 251 for decode queues, 247 for C1 attention, 239 for GDP restore, 223 for expert scales, 191 for vision mapping and 127 for the encoder. W10=0 is the combined control. Record accepted drafts by phase, counts of second and third MTP steps, per-width latency, yield and aggregate time. At 50 ms, 1.95 tokens per sequence gives an ideal 156 tokens/s across four synchronized streams before overhead.

For a separate diagnostic pass set `CRUCIBLE_PROFILE=1`. Collect only the numeric prompt-pass lines. Check `strands=1` for eligible 1–32-token text spans, including the 20-token DFlash prompt. Require `strands=0` at 33, 50 and 64 rows. Compare `pack_input` at 2,035, 6,515, 9,203 and 16,384 rows. Track `experts`, `expand_huff`, `gdp_inputs_ms` (GDP input restoration only), `tile_gdp`, `tile_dense`, `dsa_attend`, `wide`, `fused_scan` and `rest` as context grows. Profiled runs use serial GDP restoration. Use W10=239 to isolate the load order. Compare W9=255 with W9=247 unprofiled to isolate side-stream overlap at fixed W10. A 25.6K prompt has two chunks. Record both. Profiling synchronizes the device, so exclude those rates from the unprofiled comparison.

Release the server before running any full-model test binary. Use one job at a time with the test image. Report both full-vocabulary PPL changes against the exact oracle and require each increase to be at most 0.15% for the Wave 10 quality gate. Expect the Wave 9 pair of −0.044% prose and +0.116% code. Any increase above 0.5% exceeds the hard limit. Also require tree and rollback equivalence.

```bash
./nemochonk_kld_long_gpu /models --corpus prose:/out/prose.txt --corpus code:/out/code.txt \
  --scratch-dir /out --json-out /out/ppl.json
python3 - <<'PY'
import json
report = json.load(open("/out/ppl.json"))
assert report["trunk"] == "native" and report["pass"]
assert {r["corpus"] for r in report["results"]} == {"prose", "code"}
for row in report["results"]:
    result = row["all"]
    delta = result["runtime_ppl"] / result["reference_ppl"] - 1
    print(row["corpus"], format(delta, "+.3%"))
    assert delta <= 0.0015
PY
./nemochonk_tree_gpu /models
./nemochonk_rollback_gpu /models --batch
```

An optional `--dflash /dflash` regression may use the following client command in its own run. Exclude its numbers from the MTP comparison.

```bash
client curve
```

After every job, including failures, remove only the container IDs that the evaluator created. Compare image IDs with the preflight inventory. Remove newly created, unneeded trial images by their verified IDs only after excluding shared, production and rollback dependencies. Never prune globally or remove volumes, weights or the prior compiler image. Verify absence of the trial resources, recheck both filesystems and complete the private audit.
