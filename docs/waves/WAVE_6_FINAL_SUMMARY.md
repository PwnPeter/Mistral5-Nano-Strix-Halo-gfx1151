# Astra Wave 6 handoff

27 December 2026 · MS-S1 Max · gfx1151 · ROCm 10.2 · base `a373d51` · branch `wave6-astra`

**Offline validation only.** No GPU device, live server, production checkpoint or live benchmark was used. The dry run names `localhost/mistral5-nano-astra:wave6` and `localhost/mistral5-nano-astra:wave6-tests`. The images were not built or deployed. The native target, four 262K slots, optional DFlash, vision, tools, scoring and service interface remain in place.

## Changes

- **DFlash**. The first 20-token snapshot and the rebuilt prompt now use the same Strand arithmetic. The drafter captures both chunks at their proper offsets and commits once. The model test compares the rebuilt snapshot and prompt logits as well as positions 20–25. The short-prompt limit is 32 rows.
- **GDP and dense prefill**. An LDS swizzle puts adjacent outputs in each lane. The compiler emits 32 wide BF16 stores in place of 128 narrow stores. Dense W1 uses full 256-row tiles before a bounded remainder.
- **Routed experts**. Adjacent W1 activation codes share a halfword. W2 loads two steps of codes and scales together and keeps the original ordered BF16 pairs. All 512 experts and the model's ten routes remain available.
- **DSA**. Eight waves share a query panel across 256 keys. A register-resident top-k merge reads the 16K window once and puts the final IDs in the first buffer. Decode prefetches the next slice and keeps split selection available for 9–16 queries.
- **MTP and decode**. Native C2–C4 schedules one to three drafts per slot from the committed prefix. Four unrestricted slots start at 12 rows and can reach 16. C1 retains depth five. Score-block bounds skip ineligible packet reads, and one grid publishes accepted anchors and priors. The Strand decoder consumes three short codes from a 32-bit prefix before shifting its full reservoir. The 6-, 12- and 16-row BF16 input kernels each went from 16 to six wide right shifts with unchanged VGPR counts.
- **Vision**. One temporary 109,060,096-byte coherent mapping holds disjoint attention and MLP regions. Positional reads overlap the other phase's consumers. The original buffered path remains available if mapping fails. No vision tower was added to idle memory.

## Offline evidence

The compiler and CPU simulations used a shared, digest-verified rootless Podman image with no network, published ports or device access. Only the private scratch mount was writable. The source mount was read-only. The private audit records inventory, identities, mounts, ports, space and targeted cleanup.

| Check | Result |
|---|---|
| Source and delivery | 108 structural and 21 delivery checks passed. The two build commands and 2,776 hashes verified. The engine source ID is `69d752369008effb56a09bcc956cb39914f8b9f4`. |
| Host | 20 tests passed with no skips. Recorded PyTorch parity had a maximum absolute error of 5.96046 × 10⁻⁷. |
| CPU kernel emulation | 18 suites passed, including 22 native weight samples, 1–16-row decode, dense and routed projections, vision region reuse, DSA and DFlash2. |
| DFlash regression | Six accepted GDP outputs, recurrent matrix, history, drafter KV and next draft output matched byte for byte for six single steps, one six-row pass and one 16-row pass. Capture covered the 16+4 split. |
| gfx1151 ISA | All 910 plugin and drafter kernels have zero SGPR, VGPR and folded spills and zero private scratch. All 81 standalone decode variants at nine widths passed the loop-barrier check. |
| Build | Linked the plugin, scalar reference and all 28 GPU test executables. Static ELF inspection confirmed the plugin export and gfx1151 HIP bundles, including the native model and DFlash2 tests. No GPU binary was executed. |

### Compiler comparison

The same compiler produced assembly for the Wave 5 base and the Wave 6 engine. Counts below describe the generated code. The W1 count includes the separate scale stores and all static branches. The 16K merge and FP16 scorer use more registers to reduce repeated reads.

| Kernel and measurement | Wave 5 | Wave 6 |
|---|---:|---:|
| Paired W1 global store instructions | 706 byte | 317 halfword + 72 byte |
| Aligned BF16 tile stores | 128 × 16 bits | 32 × 64 bits |
| Aligned BF16 tile VGPRs / LDS bytes | 208 / 24,576 | 212 / 24,576 |
| FP16 index scorer VGPRs / LDS bytes | 94 / 0 | 116 / 16,640 |
| Streaming top-k merge VGPRs / LDS bytes | 47 / 17,448 | 108 / 1,064 |
| BF16 Strand input VGPRs at 6 / 12 / 16 rows | 93 / 144 / 168 | 93 / 144 / 168 |

## Hardware acceptance still required

The owner’s Wave 5 measurements below are baselines. The final column lists Wave 6 goals. Static counts and emulated parity cannot establish hardware performance, peak memory or GPU determinism.

| Metric | Astra Wave 5 live | Wave 6 gate or target |
|---|---:|---:|
| GPU suites | 10/11 | 11/11, zero failures |
| Exact 262,144-vocabulary PPL delta, prose / code | −0.044% / +0.116% | ≤ +0.15% each |
| Cold PP at 6.5K / 25.6K / 51.2K | 2,905.1 / 2,986.3 / 2,883.2 | ≥ 3,150 / 3,300 / 3,250 |
| Short C1 prose / code / low | 61.94 / 69.20 / 72.87 | 70–85+ |
| Short C4 wall | 151.90 | 185–210+ |
| 100K C1 PP / generation | 2,776.2 / 60.44 | ≥ 3,050 / 70 |
| 100K C4 PP / generation | 2,787.6 / 133.66 | ≥ 3,050 / 165–185+, 4/4 needles |
| Boot / two-color vision | 19 s / 2.85 s | ≤ 19 s / 1.5 s |
| Post-100K-C4 memory | 70.96 GiB | ≤ 71 GiB, hard limit 72 GiB |

Rates are tokens per second. The hard PPL ceiling is +0.5% per corpus. First verify the device suites and both full-vocabulary comparisons. Then compare default scheduling against `CRUCIBLE_TUNE_ROWS=0` on identical prompts, reporting acceptance, rows per pass and pass latency together. Additional rows can increase routed reads on low-acceptance workloads. Measure the first uncached image and peak UMA separately. See `ARCHITECTURE.md` and `VERIFY_FEDORA.md` for the data paths and isolated acceptance procedure.
