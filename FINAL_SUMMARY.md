# Astra Wave 10 · native Mistral 5 Nano 95B

**Final offline candidate for the MS-S1 Max, Radeon 8060S `gfx1151`, ROCm 10.2.** The most concrete change to the common decode pass is a reduction from 162 to 144 vector registers and from 8 to 6 KiB of LDS in the eight-row GDP update. The 256 × 128 prefill tile retains 208–212 VGPRs. The encoder produced identical bytes on both timed CPU fixtures.

**Qualification remains open.** The owner's Wave 9 measurements are the baseline. This wave used no live GPU, server or full checkpoint. The engineering targets below require a separate hardware run. An offline build cannot certify a performance win, full-checkpoint PPL, device races, peak UMA or retrieval.

## Pourquoi

The CPU and 40 GPU compute units share 124 GiB of LPDDR5X-8000. The theoretical 256 GB/s bus sustains roughly 212–220 GiB/s in the lab. Each extra verification row can reuse a projection stream and bring in more routed weights. Each of the 28 routed sublayers selects ten of 512 experts per token. This makes accepted tokens per unit of elapsed time the useful measure. At four steady streams, 1.95 tokens per stream in 50 ms gives an ideal 156 tokens/s. Arrival, different finish times, rejection and synchronization reduce whole-request throughput. A sum of stream rates cannot substitute for wall throughput.

### The ten-wave record

| Wave | What the live record taught us |
|---|---|
| 1 | Astra's native prefill and lossy decode combination failed qualification at +0.762% / +1.075% PPL. The authoritative target must remain native through decode. |
| 2 | Native Astra recovered −0.044% / +0.116% and a 21 s boot. Opus showed that reversible exponent coding could support much faster verification. |
| 3 | Astra combined shared Strands, GPU multi-token prediction and ascending K. Opus's coordinated long prompts reached 134.33 aggregate at 100K C4. Its W3 source became the Wave 4 starting point. |
| 4 | Chained proposals and ordered dots recovered the PPL pair. Cross-wave barriers cost roughly 6–9% in decode. |
| 5 | Keeping each dot within a wave and supporting partial prompt panels recovered speed. A DFlash determinism failure kept the release gate open. |
| 6 | DFlash capture and replay were repaired. A C4 pass with 11.51 rows yielded 2.07 tokens per stream but took 63.4 ms. Further speculation needed a budget. |
| 7 | Grouped 128-bit reads, narrower verification and shared GDP weights brought passes to 49.89–50.90 ms and hybrid vision to 1.19 s. The low-register prefill retile lost throughput. |
| 8 | The eight-wave tile, lazy C1 tree and parallel scale staging recovered 2,989.9 at 25.6K and 19 s boot. C4 yield remained 1.74 at 7.98 rows. |
| 9 | Confidence gates, ten-row fusion and overlapped GDP restoration delivered 136.05 aggregate / 143.55 summed with four needles, at 50.42–52.59 ms. The reported stream reached 1.93 tokens per pass and 37.60 tokens/s. |
| 10 | The offline candidate reduces register and queue pressure, reuses the C4 attention strategy for C1, and shortens host packing. The next comparison must test all of them at the same memory and quality limits. |

The Opus Wave 9 comparison informed two choices. Its 0.86 s vision result came with all 30 tower layers resident and about 75.9 GiB peak memory. Astra keeps 14 resident layers and streams 16. Opus reached 71.60 on short C1 code and 67.19 at 100K C1 with a host-ranked tree. Astra preserves its lazy device ranking and targets the long-context cache and index work. Both engines used ascending-K native Strands and reported the same PPL pair. Their 9,360 MB and 6,838 MB encoding totals differ from the actual bytes read per pass.

## Comment

The release defaults are `NEMOCHONK_WAVE7=239`, `NEMOCHONK_WAVE8=255`, `NEMOCHONK_WAVE9=255` and `NEMOCHONK_WAVE10=255`. Use W10=0 for the combined Wave 9 algorithm control. The following W10 values disable one change at a time. `ARCHITECTURE.md` gives the layouts, safety conditions, file paths and proofs.

| W10 control | What changes with the default build | Check first |
|---:|---|---|
| 254 | Recent acceptance above 60% and a smoothed share above 70% can lower the relative C4 lead threshold by up to one eighth. Keep the 1.734602 and 2.197225 complete-prefix floors. | Accepted rows by phase, extra MTP steps and elapsed time. |
| 253 | Restore the smaller two-word exponent refill at eight rows. Keep 128-bit grouped literal reads, ascending K and the ten-row prefetch. | Compare eight and ten real rows separately. |
| 251 | Carry each decode route ID and rank through the workgroup barriers and clear only the gap between queues. | Shrinking batches, padding and exact scatter permutation. |
| 247 | Pack C1 routing, KV and index data together past 2,048 positions. Pair key scans at 16,384 and fuse projection preparation into the merge. | Up to 24 fewer launches. Check branch masks, selected IDs and full logits. |
| 239 | Issue the next GDP strip before decoding the current prefix in the overlapped restore. | Compare elapsed time with profiling off. Check partial tiles and ring tails. |
| 223 | Share native W2 activation scale words within each half-wave using DPP. | Same sparse masks, original output slots and bitwise canaries. |
| 191 | Prime the first streamed vision layer during the resident prefix. Reuse one coherent mapping after the completed image fetch. | Cold and repeat image times, then post-vision text peak. |
| 127 | Append up to three prefix codes together, emit escapes from lane masks and round normal MXFP8 values directly with ties to even. | Identical packed bytes and end-to-end cold readiness. |

`C4Budget` accounts in fifths of a row. Four roots are mandatory. One lookup per slot can consume additional space. The first limit is eight and the burst limit is ten. Every completed prefix starting with zero credit satisfies `5 × total rows ≤ 44 × passes`. The 8.0–8.5 mean is a tuning goal. Low-confidence prompts can legitimately run narrower. Stable slot IDs break ties. Target verification, suffix repair, the deterministic DFlash path and the exact reference stay authoritative.

The native HIP loader rejects replacement packed trunks. BF16, MXFP8 and routed MXFP4 preserve their checkpoint values and scales. The auxiliary screen only bounds vocabulary candidates. The native head evaluates survivors and remains available for full logits. No lossy target conversion, calibration data or new drafter is needed.

### Hardware scorecard

All throughput values are tokens/s. Wave 9 figures come from the owner's 28 December 2026 leaderboard for `1397693`. Wave 10 entries are targets.

| Gate | Astra Wave 9 measured | Wave 10 target |
|---|---:|---:|
| 100K C4 aggregate / summed generation | 136.05 / 143.55 | 140–145 / 147–153 |
| 100K C4 rows / yield per stream / pass time | 7.85 / 1.93 reported / 50.42–52.59 ms | 8.0–8.5 / 1.95–2.05 / 49.5–50.0 ms or less |
| Short C4 aggregate / decode-only | 151.22 / 153.84 | 156–162 aggregate |
| Short C1 prose / code / low | 65.18 / 70.59 / 75.50, peak 81.77 | ≥66 / ≥73 / ≥78 |
| 100K C1 prefill / generation | 2,792.6 / 64.20 | Preserve recall and compare against Opus's 67.19 generation |
| Cold prefill 6.5K / 25.6K | 2,917.7 / 2,991.9 | ≥2,940 / ≥3,030 |
| Cold prefill 51.2K / 100K C4 | 2,894.8 / 2,805.3 | ≥2,920 / ≥2,825 |
| Boot / two-color vision | 22 s / 1.59 s | ≤19 s / ≤1.2 s |
| Boot / peak UMA | 65.33 / 70.77 GiB | 65.2 / ≤71.0 GiB |
| Full-vocabulary PPL delta, prose / code | −0.044% / +0.116% | Reproduce both, each increase ≤0.15% |
| GPU suites / 100K C1 / 100K C4 | 11/11 / True / 4/4 | 11/11 with zero failures / True / 4/4 |

One mapped layer is 109,060,096 bytes. The mapping is lazy and survives the first successful image. Adding it to the prior text peak gives a **70.87 GiB planning estimate**. The first image uses one fewer slot than Wave 9. Repeat images avoid allocating and freeing the mapping. Actual peak, allocator overhead and loss of second-slot look-ahead are hardware checks.

### Offline evidence

* **Host and source.** All 84 registered CTests passed without skips, including recorded PyTorch parity. The W10=0 control passed all 22 NemoChonk CTests. The 108 source and architecture checks passed. The scheduler and encoder passed AddressSanitizer, UndefinedBehaviorSanitizer and checked library assertions. The scheduler ran 1,000 saturated passes at exactly 8,800 rows, then 20,000 randomized batches with order permutations. The encoder test checked 65,536 BF16 patterns at 254 power-of-two scale exponents.
* **CPU encoder.** Over six alternating single-thread trials, generated BF16 9,216 × 3,072 took 109.44 ms control and 84.84 ms grouped at the median. MXFP8 4,096 × 3,072 took 85.34 and 50.94 ms. All encoded fields matched. The clock excludes disk, device upload and service startup.
* **Device code.** The default and W10=0 builds each emitted 932 Wave32 kernels with zero private scratch, zero SGPR and VGPR spills and no folded spills. The archived W9 source emitted 931. The compiler retains the C1 paired scan in the disabled control. All 90 standalone decode variants passed the barrier and register checks. The seven high-reuse tile variants stayed at 208–212 VGPRs.
* **Link and replay.** The plugin, CPU reference and 28 gfx1151 test programs linked. Static ELF checks found zero scratch and spills in 932 plugin entries and 12,985 test kernel records including duplicates. All 18 CPU-translated HIP suites passed. DFlash replay at 1/6/16 rows matched KV, next draft, output, history and matrix bits after six accepted tokens. Additional expert tests passed at 9, 16 and 31 rows.
* **Synthetic parity.** Proposal data and full target logits matched byte for byte across 33 C1 rows and 35 C4 rows. The C4 comparison held the lead policy fixed and exercised widths 4, 10, 8, 9 and 4. Both builds passed the 105-row network check. All 86 printed KL values agreed, with short / long medians of 0.00151 / 0.00113 nats. At position 24 both builds and the archived Wave 9 run proposed token 6,290. The scalar reference proposed 8,810. The target verified that window. These checks do not measure real acceptance or PPL.
* **Static changes.** The decode queue went from three global 32-bit load sites and two stores to one of each. Both sparse W2 variants went from 177 to 174 VGPRs and 20 to 14 static 32-bit buffer-load sites, retaining eight 64-bit activation-load sites. These counts describe the generated instructions. Hardware counters are needed for actual traffic.

## Transférabilité

**GB10 SM121a.** Reuse the canonical encoding, lane-prefix logic, weakest-lead ranking, credit accounting and causal masks. Refit warp tiles and register limits on GB10's 128 GiB UMA. Price synchronization and expert exchange across tensor-parallel ranks, including 200 GbE RoCE traffic. Compare per-rank CUDA graphs against ragged launches. Measure CPU file reads and tensor-core work together.

**RTX PRO 4000 SFF SM120a.** The native checkpoint exceeds 24 GiB VRAM. Keep native backing storage and a bounded expert cache or shard over devices. Price a new row against PCIe transfers and the 60 W power limit. Use pinned host staging, explicit asynchronous copies and completion events. Validate masked shuffles and tails, then retune tile reuse and occupancy at steady clocks.

On both platforms, test full logits, accepted suffix replay, page boundaries, first and repeated images and complete memory peaks. The AMD DPP selectors, 16K chunk, 208-register tile, 14-layer prefix and lead constants require local measurement.

## Release and rollback

The build plan selects `localhost/mistral5-nano-astra:wave10` and `localhost/mistral5-nano-astra:wave10-tests`. The locked offline Rust release binary embeds the same source ID as the 2,781-entry manifest, `e8174cbc3e90254449821bb81f5ce567f48b366f`. `docs/waves/SHA256SUMS` protects both documents for Waves 6–10. The Wave 10 snapshots match the top-level files. Preserve the Wave 9 digest for rollback.

All compilation and emulation ran under rootless Podman. Each job used a verified manifest digest and immutable local ID, `--pull=never`, no network, no device mapping, read-only sources, private writable scratch and no published port. Shared images and weights were preserved. No new container image was built or published.

`VERIFY_FEDORA.md` separates offline reproduction from a future authorized idle-device run. Require four 262,144-token slots, the native loader, read-only weights, `--network=none`, loopback `--allowed-host` entries, `--thinking-loop-guard on` and `--end-of-turn-guard on`. Reject promotion on a failed device suite, PPL drift, lost needle, memory excess or throughput regression. Keep the 11 hardware suites and the translated CPU tests as distinct results.
