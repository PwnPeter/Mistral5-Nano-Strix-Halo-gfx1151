#!/usr/bin/env python3
"""Checks of the parts that only run on the Fedora host: the Dockerfile, build_fedora.sh and the commands in the documents.
They also recompute the traffic table of ARCHITECTURE.md from the tensor shapes of the real checkpoint."""
import gzip
import hashlib
import json
import os
import pathlib
import re
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests/live"))
import bench

BASE = "ghcr.io/jaedync/crucible-strix-halo@sha256:119946e46ce0dce7ed2844d7228cf4fa955cc0c1abccb931be9e808277d1641c"
BASE_ID = "47eae9b0a011d8fa6b3b8a048a0c55acecc24bc64f8a4ea3090129529626aab6"
BUILDERS = {
    "rocm": ("341db6a21b6cd71501e723eccbd851783df318fc37a49423d1b10eedaccbf774",
             "eab5bc6ead17dbd7e0c1202d288a7f6bdcf462d645e865b0c887f66f330a1255"),
    "cargo": ("11e748c2aaa7ce0a48c33510f3a31f80538353d625dc489aac7883f3427b4184",
              "6a4c6f5d0a59d7d17863d5ac40982c0fc554275fc9d9886e65bb2714346bd4b9"),
}
REPO = "localhost/mistral5-nano-astra"
CMAKE = (ROOT / "crucible/CMakeLists.txt").read_text()
VERIFY = (ROOT / "VERIFY_FEDORA.md").read_text()
DOCUMENTS = {p.name: p.read_text() for p in ROOT.glob("*.md") if p.name.isupper() or p.stem.isupper()}


def syntax(script, shell="bash"):
    done = subprocess.run([shell, "-n"], input=script, capture_output=True, text=True)
    return done.stderr


class Container(unittest.TestCase):
    def setUp(self):
        text = re.sub(r"^#.*\n", "", (ROOT / "Dockerfile").read_text(), flags=re.M)
        self.steps = [line.split(None, 1) for line in re.sub(r"\\\n", " ", text).splitlines() if line.strip()]

    def of(self, kind):
        return [value for name, value in self.steps if name == kind]

    def test_instructions(self):
        self.assertLessEqual({name for name, _ in self.steps}, {"ARG", "FROM", "RUN", "COPY", "WORKDIR", "ENTRYPOINT", "LABEL"})
        for command in self.of("RUN"):
            self.assertEqual(syntax(command, "sh"), "", command)

    def test_wave16_image_labels(self):
        titles = [re.search(r'org.opencontainers.image.title="([^"]+)"', v)[1] for v in self.of("LABEL")]
        self.assertEqual(titles, ["mistral5-nano-astra-wave16-tests", "mistral5-nano-astra-wave16"])
        header = (ROOT / "crucible/engine/model/nemochonk/kernels/wave7.h").read_text()
        for wave, mask in ((7, 239), (8, 255), (9, 255), (10, 255), (11, 255), (12, 255), (13, 255), (14, 255), (15, 255), (16, 255)):
            name = f"NEMOCHONK_WAVE{wave}"
            self.assertIn(f"{name}={mask}", self.of("ARG"))
            self.assertIn(f"#define {name} {mask}\n", header)
            self.assertIn(f'set({name} "{mask}" CACHE STRING', CMAKE)
            self.assertIn(f'-D{name}="${{{name}}}"', " ".join(self.of("RUN")))
            for label in self.of("LABEL"):
                self.assertIn(f'io.crucible.nemochonk.wave{wave}="${{{name}}}"', label)

    def test_release_revision_and_cap(self):
        for label in self.of("LABEL"):
            self.assertIn('org.opencontainers.image.revision="${SOURCE_ID}"', label)
        [cargo] = [c for c in self.of("RUN") if "cargo build" in c]
        self.assertIn('CRUCIBLE_GIT_SHA="${SOURCE_ID}"', cargo)
        limits = [arg for arg in self.of("ARG") if arg.startswith("BUILD_JOBS=")]
        self.assertEqual(limits, ["BUILD_JOBS=4"] * 3)

    def test_images_are_pinned(self):
        self.assertIn(f"BASE_IMAGE={BASE}", self.of("ARG"))
        for name, var in (("rocm", "ROCM_IMAGE"), ("cargo", "RUST_IMAGE")):
            self.assertIn(f"{var}={REPO}-{name}@sha256:{BUILDERS[name][1]}", self.of("ARG"))
        self.assertIn("docker.io/library/rust@sha256:8514999d4786ef12efe89239e86b3d0a021b94b9d35108c8efe6c79ca7dc1a65",
                      (ROOT / "Dockerfile").read_text())
        stages = [value.split(" AS ") for value in self.of("FROM")]
        self.assertEqual([s[0] for s in stages], ["${ROCM_IMAGE}", "engine-build", "${RUST_IMAGE}", "${BASE_IMAGE}"])
        self.assertNotIn("apt-get", " ".join(self.of("RUN")))
        [cargo] = [c for c in self.of("RUN") if "cargo build" in c]
        self.assertIn('cargo build --offline -j "${BUILD_JOBS}"', cargo)
        self.assertIn("--locked", cargo)
        self.assertIn("rm -rf /src", self.of("RUN"))
        for command in self.of("RUN"):
            if "ninja " in command:
                self.assertIn('-j "${BUILD_JOBS}"', command)

    def test_it_replaces_two_files_of_the_base_image(self):
        final = self.steps[max(i for i, s in enumerate(self.steps) if s[0] == "FROM"):]
        copies = [value.split() for name, value in final if name == "COPY"]
        self.assertEqual([c[2] for c in copies], ["/opt/crucible/lib/crucible/libcrucible_nemochonk.so", "/opt/crucible/bin/crucible"])
        self.assertLessEqual({c[0] for c in copies}, {"--from=engine-build", "--from=server-build"})
        upstream = (ROOT / "crucible/Dockerfile.ghcr").read_text()
        for path in ("/opt/crucible/lib/crucible", "/opt/crucible/bin/crucible", "ROCM_RUNTIME_PKG=amdrocm-runtime10.2"):
            self.assertIn(path, upstream)

    def test_targets_and_options_exist(self):
        commands = " ".join(self.of("RUN"))
        targets = set(re.findall(r"\b(?:crucible_plugin|nemochonk)_\w+\b", commands.replace("libcrucible", "")))
        self.assertEqual(len(targets), 6, targets)
        units = re.search(r"foreach\(unit IN ITEMS (.*?)\)\n(?=.*add_custom_target\(nemochonk_\$\{unit\}_gpu)", CMAKE, re.S)[1].split()
        custom = set(re.findall(r"add_custom_target\((\w+)", CMAKE)) | {f"nemochonk_{unit}_gpu" for unit in units}
        self.assertLessEqual(targets, custom)
        options = set(re.findall(r"-D(\w+)=", commands))
        self.assertLessEqual(options, set(re.findall(r"(?:option|set)\((\w+)", CMAKE)))

    def test_plugin_and_server_agree_on_the_prompt_pass(self):
        engine, server = [c for c in self.of("RUN") if "crucible_plugin_nemochonk" in c or "cargo build" in c]
        self.assertIn("-DNEMOCHONK_PREFILL_16K=ON", engine)
        self.assertIn("NEMOCHONK_PREFILL_16K=1", server)

    def test_native_weights_are_the_default(self):
        self.assertNotRegex(" ".join(" ".join(s) for s in self.steps), "CRUCIBLE_NEMO_TRUNK|stock")
        self.assertIn("ENTRYPOINT", (ROOT / "crucible/Dockerfile.ghcr").read_text())

    def test_pixtral_and_native_guards(self):
        backend = (ROOT / "crucible/engine/ffi/nemochonk_backend.cc").read_text()
        server = (ROOT / "crucible/rust/crucible-server/src/cli/nemochonk.rs").read_text()
        weights = (ROOT / "crucible/engine/model/nemochonk/weights.h").read_text()
        vision = (ROOT / "crucible/engine/model/nemochonk/vision_gpu.h").read_text()
        self.assertIn("if (!cfg.vision) throw Failure(CRUCIBLE_E_CONFIG", backend)
        self.assertIn("if !layout.vision || layout.vision_degraded", server)
        self.assertIn("Require(trunk_opt.dir.empty() && (exact_ || (trunk_opt.native_prefill == trunk::NativePrefill::kNative", weights)
        self.assertIn("native_prefill_ == trunk::NativePrefill::kNative)),", weights)
        self.assertIn("kSlots = wave9::vision_pipeline ? 2 : 1;", vision)
        self.assertIn("wave11::prime_both ? slots_ : 1", vision)
        self.assertLess(vision.index("if constexpr (wave12::early_vision) prime();"),
                        vision.index("Buffer::Upload(ws.rgb_u8"))
        self.assertIn("std::min(pipeline.WarmSlots(),num_layers-VisionStream::kPrefix)", vision)
        self.assertLess(vision.index("ws.source->ReadAhead("), vision.index("if constexpr (wave12::early_vision) prime();"))
        self.assertIn("s->file->Advise(s->offset,s->bytes)", weights)

    def test_the_context_holds_only_the_source(self):
        self.assertEqual((ROOT / ".containerignore").read_text().split(), ["*", "!crucible"])
        self.assertEqual({v.split()[0] for v in self.of("COPY") if not v.startswith("--from")}, {"crucible"})

    def test_wave14_preserves_c4_floors(self):
        policy = (ROOT / "crucible/engine/model/nemochonk/c4.h").read_text()
        self.assertIn("static constexpr float second=1.734602f, third=2.197225f;", policy)
        self.assertIn("l.weakest=std::min(l.weakest,lead);", policy)
        self.assertIn("step && l.weakest<(step==1 ? second : third)", policy)


class BuildScript(unittest.TestCase):
    def build(self, *args, root=ROOT, rootless=True, mask="239", new="255", wave9="255", wave10="255",
              wave11="255", wave12="255", wave13="255", wave14="255", wave15="255", wave16="255", jobs="4", corrupt=None):
        """The podman commands of the script. A shell script that prints its arguments takes the place of podman."""
        with tempfile.TemporaryDirectory() as folder:
            podman = pathlib.Path(folder, "podman")
            pins = {BASE: (BASE_ID, BASE.split("sha256:")[1])}
            for name, (identifier, digest) in BUILDERS.items():
                pins[identifier] = pins[f"{REPO}-{name}@sha256:{digest}"] = (identifier, digest)
            replies = "".join(f'  {ref}) echo "{identifier} sha256:{digest if ref != corrupt else "0" * 64}" ;;\n'
                              for ref, (identifier, digest) in pins.items())
            podman.write_text(f'#!/bin/sh\necho "$*" >> {folder}/calls\n'
                              f'if [ "$1" = info ]; then echo {str(rootless).lower()}; fi\n'
                              'if [ "$1" = image ]; then case "$5" in\n' + replies + '  *) exit 1 ;; esac; fi\n')
            podman.chmod(0o755)
            done = subprocess.run([root / "build_fedora.sh", *args], capture_output=True, text=True,
                                  env={**os.environ, "NEMOCHONK_WAVE7": mask, "NEMOCHONK_WAVE8": new,
                                       "NEMOCHONK_WAVE9": wave9, "NEMOCHONK_WAVE10": wave10,
                                       "NEMOCHONK_WAVE11": wave11, "NEMOCHONK_WAVE12": wave12,
                                       "NEMOCHONK_WAVE13": wave13, "NEMOCHONK_WAVE14": wave14,
                                       "NEMOCHONK_WAVE15": wave15, "NEMOCHONK_WAVE16": wave16,
                                       "BUILD_JOBS": jobs, "TAG": "",
                                       "PATH": f"{folder}:{os.environ['PATH']}"})
            calls = pathlib.Path(folder, "calls")
            self.printed = done.stdout.splitlines()
            return done.returncode, calls.read_text().splitlines() if calls.exists() else []

    def test_commands(self):
        tag = f"{REPO}:wave16"
        build = (r"build --network=none --pull=never --layers --force-rm --jobs=1 --cpu-shares=128 --memory=6g --memory-swap=6g "
                 r"--build-arg SOURCE_ID=[0-9a-f]{40} --build-arg BUILD_JOBS=4 --build-arg NEMOCHONK_WAVE7=239 "
                 r"--build-arg NEMOCHONK_WAVE8=255 --build-arg NEMOCHONK_WAVE9=255 "
                 r"--build-arg NEMOCHONK_WAVE10=255 --build-arg NEMOCHONK_WAVE11=255 "
                 r"--build-arg NEMOCHONK_WAVE12=255 --build-arg NEMOCHONK_WAVE13=255 "
                 r"--build-arg NEMOCHONK_WAVE14=255 --build-arg NEMOCHONK_WAVE15=255 "
                 r"--build-arg NEMOCHONK_WAVE16=255 ")
        inspect = "image inspect --format {{.Id}} {{.Digest}} "
        checks = ["info --format {{.Host.Security.Rootless}}", inspect + BASE]
        for name, (identifier, digest) in BUILDERS.items():
            repo = f"{REPO}-{name}"
            checks.extend([inspect + identifier, f"tag {identifier} {repo}:sha256-{digest}", inspect + repo + "@sha256:" + digest])
        for args in ((), ("--tests",)):
            status, calls = self.build(*args)
            self.assertEqual((status, calls[:-2]), (0, checks))
            self.assertRegex(calls[-2], rf"^{build}-t {re.escape(tag)} \.$")
            self.assertRegex(calls[-1], rf"^{build}--target gpu-tests -t {re.escape(tag)}-tests \.$")

    def test_engine_manifest_revision(self):
        manifest = (ROOT / "SHA256SUMS").read_bytes().splitlines(keepends=True)
        lines = [line for line in manifest if b"  crucible/" in line]
        self.assertTrue(lines)
        revision = hashlib.sha256(b"".join(lines)).hexdigest()[:40]
        status, calls = self.build("--tests")
        self.assertEqual(status, 0)
        builds = [call for call in calls if call.startswith("build ")]
        self.assertEqual(len(builds), 2)
        for command in builds:
            self.assertIn(f"--build-arg SOURCE_ID={revision} ", command)
        self.assertIn(revision, DOCUMENTS["FINAL_SUMMARY.md"])

    def test_offline_pins_and_job_limit(self):
        for ref in [BASE, *[ref for name, (identifier, digest) in BUILDERS.items()
                           for ref in (identifier, f"{REPO}-{name}@sha256:{digest}")]]:
            status, calls = self.build(corrupt=ref)
            self.assertEqual(status, 1)
            self.assertFalse(any(c.startswith("build ") for c in calls))
        for value in ("0", "", "-1", "5", "6", "7", "06", "1 2"):
            self.assertEqual(self.build(jobs=value), (2, []))
        for value in ("1", "2", "3", "4"):
            status, calls = self.build(jobs=value)
            self.assertEqual((status, len(calls)), (0, 10))
            for call in calls[-2:]:
                self.assertIn(f"--build-arg BUILD_JOBS={value} ", call)

    def test_ablation_mask(self):
        for mask in ("0", "111", "127", "191", "239", "254"):
            status, calls = self.build("--tests", mask=mask)
            self.assertEqual((status, len(calls)), (0, 10))
            for call in calls[-2:]:
                self.assertIn(f"--build-arg NEMOCHONK_WAVE7={mask} ", call)
        for mask in ("", "-1", "025", "256", "0xff", "1 2"):
            self.assertEqual(self.build("--tests", mask=mask), (2, []))

    def test_wave8_to_wave16_controls(self):
        for wave, key in ((8, "new"), (9, "wave9"), (10, "wave10"), (11, "wave11"), (12, "wave12"), (13, "wave13"), (14, "wave14"), (15, "wave15"), (16, "wave16")):
            for mask in ("0", "31", "63", "64", "128", "255", *(str(255 ^ (1 << bit)) for bit in range(8))):
                status, calls = self.build("--tests", **{key: mask})
                self.assertEqual((status, len(calls)), (0, 10))
                for call in calls[-2:]:
                    self.assertIn(f"--build-arg NEMOCHONK_WAVE{wave}={mask} ", call)
            for mask in ("", "-1", "063", "256", "0x1", "1 2"):
                self.assertEqual(self.build("--tests", **{key: mask}), (2, []))

    def test_rootful_build_is_rejected(self):
        self.assertEqual(self.build("--tests", rootless=False), (1, ["info --format {{.Host.Security.Rootless}}"]))

    def test_plan_prints_the_commands_and_runs_none(self):
        for args in ((), ("--tests",)):
            calls = self.build(*args)[1]
            self.assertEqual(self.build("--plan", *args), (0, []))
            self.assertEqual(self.printed, [f"podman {call}" for call in calls])

    def test_unknown_argument(self):
        for args in (("--push",), ("--plan", "--push"), ("--plan", "--sums"), ("--tests", "--plan")):
            self.assertEqual(self.build(*args), (2, []), args)

    def test_damaged_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            shutil.copy2(ROOT / "build_fedora.sh", root)
            files = [root / name for name in ("crucible/a b.h", "crucible/sub/table.bin", "tests/live/bench.py")]
            for i, file in enumerate(files):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(f"content {i}")
            self.assertEqual(self.build("--sums", root=root), (0, []))
            self.assertEqual(self.build(root=root)[0], 0)
            for file in files:
                content = file.read_text()
                file.write_text("")
                self.assertEqual(self.build(root=root), (1, []), file)
                file.unlink()
                self.assertEqual(self.build(root=root), (1, []), file)
                file.write_text(content)
            self.assertEqual(self.build(root=root)[0], 0)


class GreedyParity(unittest.TestCase):
    def test_exact_512_checks_ids_and_prompt(self):
        parity = runpy.run_path(str(ROOT / "tests/exact_512.py"))
        marks, compare = parity["fingerprints"], parity["compare"]
        prompt = [1, 2001, 34]
        emitted = [999, 35, 262143, 111] * 128
        baseline = marks(prompt, emitted)
        compare(baseline, marks(prompt, emitted.copy()))
        with self.assertRaisesRegex(ValueError, "different prompt"):
            compare(baseline, marks(prompt + [8], emitted))
        for index in (0, 41, 511):
            altered = emitted.copy()
            altered[index] = 100
            with self.assertRaisesRegex(ValueError, f"position {index + 1}$"):
                compare(baseline, marks(prompt, altered))
        for invalid in (emitted[:-1], emitted + [0], [True] * 512, [-1] * 512, [262144] * 512):
            with self.assertRaises(ValueError):
                marks(prompt, invalid)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare(baseline[:512], baseline)


class StrandBarriers(unittest.TestCase):
    def test_control_flow(self):
        check = runpy.run_path(str(ROOT / "tests/isa/check.py"))["check_barriers"]
        # A post-loop activation fence can sit directly after an unlabelled fallthrough.
        check("activation", "s_barrier\n.LBB0_1:\nv_add\ns_cbranch_scc0 .LBB0_1\ns_barrier\ns_endpgm\n")
        for loop in (
            "s_barrier\n.LBB0_1:\ns_barrier\ns_branch .LBB0_1\n",
            ".LBB0_1:\ns_barrier\ns_cbranch_scc0 .LBB0_3\n.LBB0_2:\ns_endpgm\n.LBB0_3:\ns_branch .LBB0_1\n",
        ):
            with self.assertRaisesRegex(AssertionError, "barrier in a loop"):
                check("strand", loop)


class LinkedKernels(unittest.TestCase):
    def test_gather_shapes(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["verify_gather"]
        name = b"\xa5.name\xd9\x93_ZN8crucible9nemochonk7kernels13native_gather6detailL10GatherRowsILb0EE"
        def image(size):
            return b"\xb9.group_segment_fixed_size\xcd" + struct.pack(">H", size) + name
        self.assertEqual(check(image(31168), 255), 1)
        self.assertEqual(check(image(32192), 0), 1)
        self.assertEqual(check(b"", 255), 0)
        for stale in (image(31232), image(31168) + image(31232), name):
            with self.assertRaises(AssertionError):
                check(stale, 255)

    def test_update_shapes(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["verify_updates"]

        def updates(wide, ten, compact=False):
            result = bytearray()
            for rows in (8, 10):
                for k in (1536, 4096):
                    result += b"\xb9.group_segment_fixed_size"
                    size = 8192 if wide and not (compact and rows == 8) else 6144
                    result += b"\0" if rows == 10 and not ten else b"\xcd" + struct.pack(">H", size)
                    result += b"\xa5.name\xd9}" + f"_ZN8crucible9nemochonk3gpu12NativeUpdateILi{rows}ELi{k}EE".encode()
            return result

        for mask in (0, 2, 4, 255):
            bundle = updates(mask & 4, mask & 2)
            check(bundle, mask, 0)
            check(updates(mask & 4, mask & 2, True), mask, 255)
            if mask & 4:
                with self.assertRaises(AssertionError):
                    check(bundle, mask, 255)
            for changed in (2, 4):
                with self.assertRaises(AssertionError):
                    check(bundle, mask ^ changed, 0)
            with self.assertRaises(AssertionError):
                check(bundle[:-10], mask, 0)

    def test_compact_outputs(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["verify_outputs"]

        def image(regs):
            records = []
            for width, count in zip((6, 8, 10, 12, 16), regs):
                name = f"_ZN8crucible9nemochonk7kernels13native_decode7OutputsILi{width}EEE".encode()
                record = b"\xb9.group_segment_fixed_size\xcd" + struct.pack(">H", 12288 if width == 10 else 8192)
                record += b"\xa5.name\xd9" + bytes([len(name)]) + name
                record += b"\xab.vgpr_count" + (b"\xcc" if count >= 128 else b"") + bytes([count])
                records.append(record + b"\xaf.wavefront_size\x20")
            return b"".join(records)

        good = image([116, 144, 165, 183, 214])
        old = image([169, 157, 174, 189, 225])
        self.assertEqual(check(good, 255), {6: 116, 8: 144, 10: 165, 12: 183, 16: 214})
        check(old, 0)
        for stale in (old, good + good, good[:-24], good.replace(b".vgpr_count", b".xxxx_count", 1),
                      good.replace(b"\xcd\x30\x00", b"\xcd\x20\x00"), image([117, 144, 165, 183, 214])):
            with self.assertRaises(AssertionError):
                check(stale, 255)

    def test_paired_scans(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["verify_index_scans"]
        prefix = (b"\xa5.name\xd9\x89_ZN8crucible9nemochonk7kernels10dsa_detail12index_scores"
                  b"ILi6ENS0_3gpu")
        ragged, single = (prefix + scan + b"ELb0EEE" for scan in (b"9IndexRuns", b"10IndexPairs"))
        def record(scan, size, vgprs=69):
            encoded = b"\xcd" + struct.pack(">H", size) if size else b"\0"
            count = (b"\xcc" if vgprs >= 128 else b"") + bytes([vgprs])
            return (b"\xb9.group_segment_fixed_size" + encoded + scan +
                    b"\xab.vgpr_count" + count + b"\xaf.wavefront_size\x20")
        for mask in (0, 255):
            runs = record(ragged, 8256 if mask else 0, 73 if mask else 170)
            pairs = record(single, 16512 if mask else 0, 69 if mask else 166)
            check(runs + pairs, 255, mask)
            check(pairs, 0, mask)
            with self.assertRaises(AssertionError):
                check(b"", 0, mask)
            for stale in (runs, pairs, runs + runs, pairs + pairs + runs, ragged + single,
                          runs.replace(b".vgpr_count", b".xxxx_count") + pairs,
                          runs + record(single, 16512 if mask else 0, 70 if mask else 167),
                          record(ragged, 8256 if mask else 0, 74 if mask else 171) + pairs,
                          record(ragged, 0 if mask else 8256) + pairs, runs + record(single, 8256)):
                with self.assertRaises(AssertionError):
                    check(stale, 255, mask)

        compact = record(ragged, 8192, 73) + record(single, 16384, 69)
        self.assertEqual(check(compact, 255, 255, 255), {"IndexRuns": 73, "IndexPairs": 69})
        for mask, wrong in ((255, runs + pairs), (0, compact)):
            with self.assertRaises(AssertionError):
                check(wrong, 255, 255, mask)

    def test_wave15_draft_notes(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["verify_draft_shapes"]

        def note(shape, size, vgprs):
            encoded = b"\xcd" + struct.pack(">H", size) if size >= 256 else bytes([size])
            return (b"\xb9.group_segment_fixed_size" + encoded + b"\xa5.name\xd9\x89_ZN8crucible9nemochonk"
                    + shape + b"\xab.vgpr_count" + bytes([vgprs]) + b"\xaf.wavefront_size\x20")

        draft = b"7kernels10dsa_detail3mqaINS1_11DsaDraftRow"
        merge = b"11dflash2_gpu12_GLOBAL__N_115TopKMergeKernel"
        for mask, tile, front in ((255, 9248, 12864), (0, 17440, 64)):
            image = note(draft, tile, 94) * 2 + note(merge, front, 21)
            self.assertEqual(check(image, mask), [94, 94, 21])
            for bad in (image + note(draft, tile, 94), image[len(note(draft, tile, 94)):],
                        image.replace(note(merge, front, 21), note(merge, front, 25))):
                with self.assertRaises(AssertionError):
                    check(bad, mask)
            with self.assertRaises(AssertionError):
                check(image, mask ^ 8)

    def test_wave14_selection_notes(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["verify_selection"]

        def record(name, size, vgprs):
            return (b"\xb9.group_segment_fixed_size\xcd" + struct.pack(">H", size)
                    + b"\xa5.name\xd9\x89_ZN8crucible9nemochonk7kernels" + name
                    + b"\xab.vgpr_count" + (b"\xcc" if vgprs >= 128 else b"") + bytes([vgprs])
                    + b"\xaf.wavefront_size\x20")

        notes = [
            record(b"10dsa_detailL17CachedIndexScoresE", 16640, 116),
            record(b"10dsa_detailL13RegisterMergeE", 4724, 126),
            record(b"6screen7RescoreINS2_10NativeHeadE", 4112, 63),
            record(b"13native_select6detailL9SelectRowILi16E", 4660, 104),
            record(b"13native_select6detailL9SelectRowILi32E", 5172, 198),
        ]
        image = b"".join(notes)
        self.assertEqual(len(check(image, 255, 255)), 5)
        with self.assertRaises(AssertionError):
            check(image.replace(notes[2], record(b"6screen7RescoreINS2_10NativeHeadE", 4112, 64)), 255, 255)
        for bad in (image + notes[0], image[len(notes[0]):], image.replace(b"\xcd\x10\x10", b"\xcd\x10\x00"),
                    image.replace(b"\xab.vgpr_count\x74", b"\xab.vgpr_count\x75")):
            with self.assertRaises(AssertionError):
                check(bad, 255, 255)
        with self.assertRaises(AssertionError):
            check(image, 255, 0)

    def test_c1_disjoint_queue_barriers(self):
        check = runpy.run_path(str(ROOT / "tests/isa/check.py"))["check_queue_paths"]
        # Three common MQA sites and one independent queue on each side.
        queue = "s_barrier\nglobal_load_b32\ns_barrier\ns_barrier\nglobal_store_b32\n"
        body = ("s_mov_b32 s38, 0\ns_cmp_lg_u32 s29, 64\ns_cbranch_scc0 .LBB0_2\n"
                "s_cbranch_scc0 .LBB0_4\n" + queue + "s_branch .LBB0_5\n"
                ".LBB0_2:\ns_mov_b32 s38, 0\ns_cbranch_scc0 .LBB0_4\n"
                "s_mov_b32 s38, -1\ns_branch .LBB0_5\n"
                ".LBB0_4:\nglobal_load_b32\n" + queue +
                ".LBB0_5:\ns_and_b32 vcc_lo, exec_lo, s38\ns_cbranch_vccz .LBB0_6\n" +
                queue + ".LBB0_6:\ns_endpgm\n")
        check(body)
        for bad in (body.replace("s_barrier", "s_nop 0", 1),
                    body.replace("s_barrier", "s_barrier\ns_barrier", 1),
                    body.replace("s_branch .LBB0_5", "s_branch .LBB0_2", 1),
                    body.replace("s_mov_b32 s38, 0", "s_mov_b32 s38, -1", 1),
                    body.replace("global_store_b32", "global_store_b64", 1),
                    body.replace("s_cbranch_vccz", "s_cbranch_vccnz")):
            with self.assertRaises(AssertionError):
                check(bad)

    def test_wave12_offline_controls(self):
        runner = (ROOT / "tests/offline_fedora.sh").read_text()
        self.assertIn("c1-wave12|c4-wave12", runner)
        self.assertIn("flag=NEMOCHONK_WAVE12", runner)
        self.assertIn("filecmp.cmp(*sys.argv[1:],shallow=False)", runner)
        self.assertIn("NEMOCHONK_WAVE12", (ROOT / "tests/emu/build.sh").read_text())
        self.assertIn("NEMOCHONK_WAVE12", (ROOT / "tests/isa/check.py").read_text())
        self.assertIn("read_mask(12, 255)", (ROOT / "tests/isa/linked.py").read_text())

    def test_wave13_offline_controls(self):
        runner = (ROOT / "tests/offline_fedora.sh").read_text()
        self.assertEqual(syntax(runner), "")
        self.assertEqual(syntax((ROOT / "tests/emu/build.sh").read_text()), "")
        self.assertIn("c1-wave13|c4-wave13", runner)
        self.assertRegex(runner, r"flag=NEMOCHONK_WAVE13\s+control=0")
        for path in ("emu/build.sh", "isa/check.py"):
            self.assertIn("NEMOCHONK_WAVE13", (ROOT / "tests" / path).read_text())
        self.assertIn("read_mask(13, 255)", (ROOT / "tests/isa/linked.py").read_text())
        kernels = ROOT / "crucible/engine/model/nemochonk/kernels"
        opts = (kernels / "wave7.h").read_text().split("namespace crucible::nemochonk::wave13 {")[1]
        flags = re.findall(r"constexpr bool (\w+) = NEMOCHONK_WAVE13 & (\d+);", opts)
        expected = ("compact_outputs", "fast_mwg_select", "fixed_mx8", "overwrite_mx8",
                    "vision_ahead", "radix_scan", "panel_offsets", "run_visibility")
        self.assertEqual(flags, [(name, str(1 << i)) for i, name in enumerate(expected)])
        self.assertIn("static_assert(tiles == 4)", (kernels / "dsa_select.h").read_text())

    def test_wave14_offline_controls(self):
        runner = (ROOT / "tests/offline_fedora.sh").read_text()
        self.assertIn("c1-wave14|c4-wave14", runner)
        self.assertRegex(runner, r"flag=NEMOCHONK_WAVE14\s+control=0")
        for path in ("emu/build.sh", "isa/check.py"):
            self.assertIn("NEMOCHONK_WAVE14", (ROOT / "tests" / path).read_text())
        self.assertIn("read_mask(14, 255)", (ROOT / "tests/isa/linked.py").read_text())
        model = ROOT / "crucible/engine/model/nemochonk"
        header = (model / "kernels/wave7.h").read_text()
        flags = re.findall(r"constexpr bool (\w+) = NEMOCHONK_WAVE14 & (\d+);", header)
        expected = ("fast_vision_pool", "trim_heap", "fast_boot_pack", "sparse_rescore",
                    "causal_tiles", "parallel_merge", "index_weights", "striped_bins")
        self.assertEqual(flags, [(name, str(1 << i)) for i, name in enumerate(expected)])
        code = "\n".join(p.read_text() for p in model.rglob("*.h"))
        for name in expected:
            self.assertIn("wave14::" + name, code)
        weights = (model / "weights.h").read_text()
        self.assertIn("std::make_unique_for_overwrite<float[]>(count/32)", weights)
        self.assertIn("std::make_unique_for_overwrite<uint16_t[]>(count)", weights)
        self.assertLess(weights.index("StackFilters();"), weights.index("malloc_trim(0)"))
        vision = (model / "vision_gpu.h").read_text()
        self.assertIn("wave14::fast_vision_pool && count==2", vision)
        self.assertLess(vision.index("pipeline_.Retire(layer,ffn)"), vision.index("++released_"))

    def test_wave15_offline_controls(self):
        runner = (ROOT / "tests/offline_fedora.sh").read_text()
        self.assertIn("c1-wave15|c4-wave15", runner)
        self.assertRegex(runner, r"flag=NEMOCHONK_WAVE15\s+control=0")
        for path in ("emu/build.sh", "isa/check.py"):
            self.assertIn("NEMOCHONK_WAVE15", (ROOT / "tests" / path).read_text())
        self.assertIn("read_mask(15, 255)", (ROOT / "tests/isa/linked.py").read_text())
        model = ROOT / "crucible/engine/model/nemochonk"
        header = (model / "kernels/wave7.h").read_text()
        flags = re.findall(r"constexpr bool (\w+) = NEMOCHONK_WAVE15 & (\d+);", header)
        expected = ("early_advice", "compact_codes", "small_outputs", "draft_lds",
                    "full_screen", "sorted_merge", "think_mtp", "defer_taps")
        self.assertEqual(flags, [(name, str(1 << i)) for i, name in enumerate(expected)])
        code = "\n".join(p.read_text() for p in model.rglob("*") if p.suffix in (".h", ".hip"))
        for name in expected:
            self.assertIn("wave15::" + name, code)

    def test_wave16_offline_controls(self):
        runner = (ROOT / "tests/offline_fedora.sh").read_text()
        self.assertIn("c1-wave16|c4-wave16", runner)
        self.assertRegex(runner, r"flag=NEMOCHONK_WAVE16\s+control=0")
        for path in ("emu/build.sh", "isa/check.py"):
            self.assertIn("NEMOCHONK_WAVE16", (ROOT / "tests" / path).read_text())
        self.assertIn("read_mask(16, 255)", (ROOT / "tests/isa/linked.py").read_text())
        model = ROOT / "crucible/engine/model/nemochonk"
        header = (model / "kernels/wave7.h").read_text()
        flags = re.findall(r"constexpr bool (\w+) = NEMOCHONK_WAVE16 & (\d+);", header)
        expected_b = ("fast_index_100k", "fast_select_100k", "fast_mqa_100k", "prefill_no_128_fallback",
                      "prefill_overlap", "prefill_epilogue_100k", "fast_vision_pool", "fast_boot_stream")
        expected_a = ("dmtp_seed", "batch_mtp_gate", "ewma_arbiter", "q2_screen",
                      "l4_short8", "fused_swiglu", "bf16_draft_act", "cu40_waves")
        expected = [(name, str(1 << i)) for i, name in enumerate(expected_b)] + [
            (name, str(1 << i)) for i, name in enumerate(expected_a)
        ]
        self.assertEqual(flags, expected)
        code = "\n".join(p.read_text() for p in model.rglob("*") if p.suffix in (".h", ".hip"))
        for name, _ in expected:
            self.assertIn("wave16::" + name, code)
        check_q = runpy.run_path(str(ROOT / "tests/isa/check.py"))["check_queue_paths"]
        queue = "s_barrier\nglobal_load_b32\ns_barrier\ns_barrier\nglobal_store_b32\n"
        body32 = ("s_mov_b32 s38, 0\ns_cmp_lg_u32 s29, 32\ns_cbranch_scc0 .LBB0_2\n"
                  "s_cbranch_scc0 .LBB0_4\n" + queue + "s_branch .LBB0_5\n"
                  ".LBB0_2:\ns_mov_b32 s38, 0\ns_cbranch_scc0 .LBB0_4\n"
                  "s_mov_b32 s38, -1\ns_branch .LBB0_5\n"
                  ".LBB0_4:\nglobal_load_b32\n" + queue +
                  ".LBB0_5:\ns_and_b32 vcc_lo, exec_lo, s38\ns_cbranch_vccz .LBB0_6\n" +
                  queue + ".LBB0_6:\ns_endpgm\n")
        check_q(body32, 32)
        check_w16 = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["verify_wave16"]
        def w16_note(sym, size, vgprs):
            enc = b"\xcd" + struct.pack(">H", size) if size >= 256 else bytes([size])
            return (b"\xb9.group_segment_fixed_size" + enc + b"\xa5.name\xd9\x89_ZN8crucible9nemochonk7kernels"
                    + sym + b"\xab.vgpr_count" + bytes([vgprs]) + b"\xaf.wavefront_size\x20")
        img = (w16_note(b"14native_prefill22ExpandMx8AttentionTileE", 8192, 23) +
               w16_note(b"7huffman20ExpandRowsPairKernelE", 4096, 68) +
               w16_note(b"12native_routeL9RouteRowsILb1EE", 0, 66) +
               w16_note(b"10dsa_detail17select_mwg_coarseI", 16384, 29) * 2 +
               w16_note(b"10dsa_detail25select_mwg_compact_finishI", 4096, 35) * 2)
        self.assertEqual(len(check_w16(img, 255)), 5)
        self.assertEqual(len(check_w16(img, 0)), 3)

    def test_gpu_program_inventory(self):
        programs = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["GPU_PROGRAMS"]
        regular = re.search(r"foreach\(op IN ITEMS (linear gdp dsa [^)]+)\)", CMAKE)[1].split()
        self.assertEqual(len(programs), 28)
        self.assertEqual(programs, {*regular, "dflash2", "native_model", "kld_long", "rollback"})
        for name in ("linked.py", "relocations.sh"):
            self.assertTrue((ROOT / "tests/isa" / name).is_file())
        self.assertEqual(syntax((ROOT / "tests/isa/relocations.sh").read_text()), "")

    def test_linked_attention_queues(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["verify_queues"]
        prefix = (b"\xb9.group_segment_fixed_size\xcd" + struct.pack(">H", 17440) +
                  b"\xa5.name\xd9\x90_ZN8crucible9nemochonk7kernels10dsa_detail3mqaINS1_8DsaKvRowELb0E")
        single, ragged = (prefix + batch + b"14AttentionQueueEEE"
                          for batch in (b"NS1_8DsaBatchENS0_3gpu", b"NS0_3gpu13AttentionViewENS5_"))
        check(single + ragged)
        for stale in (single, ragged, single + single, single + ragged + single,
                      single.replace(struct.pack(">H", 17440), b"\0\0") + ragged):
            with self.assertRaises(AssertionError):
                check(stale)

    def test_device_notes(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["kernel_count"]
        fields = (b".private_segment_fixed_size", b".sgpr_spill_count", b".vgpr_spill_count")
        record = b"\x85" + b"".join(bytes([0xa0 | len(f)]) + f + b"\0" for f in fields)
        record += b"\xaf.wavefront_size\x20\xb3.uses_dynamic_stack\xc2"
        image = b"amdgcn-amd-amdhsa--gfx1151\0\x7fELF\x02\x01\x01\x40"

        def note(array):
            data = (b"\x83\xaeamdhsa.kernels" + array + b"\xadamdhsa.target\xa7gfx1151"
                    b"\xaeamdhsa.version\x92\x01\x02")
            return image + struct.pack("<III", 7, len(data), 32) + b"AMDGPU\0\0" + data

        good = note(b"\x91" + record) + note(b"\xdc\0\x10" + record * 16)
        self.assertEqual(check(good), 17)
        for field in fields:
            with self.assertRaises(AssertionError):
                check(good.replace(field + b"\0", field + b"\1", 1))
        for broken in (good.replace(b".uses_dynamic_stack\xc2", b".uses_dynamic_stack\xc3", 1),
                       good.replace(b".uses_dynamic_stack", b".uses_missing_stack", 1), good + image, note(b"\x92" + record), good[:-10]):
            with self.assertRaises(AssertionError):
                check(broken)


class Documents(unittest.TestCase):
    blocks = re.findall(r"```bash\n(.*?)```", VERIFY, re.S)

    def test_they_exist(self):
        self.assertEqual(set(DOCUMENTS), {"ARCHITECTURE.md", "VERIFY_FEDORA.md", "FINAL_SUMMARY.md"})

    def test_predecessor_manifest_is_immutable(self):
        manifest = (ROOT / "docs/waves/SHA256SUMS").read_bytes()
        historical = b"".join(manifest.splitlines(keepends=True)[:12])
        # Exact Wave 6 through 11 archive, inherited from seed 3e9b47a.
        self.assertEqual(hashlib.sha256(historical).hexdigest(),
                         "8adaeaced08dbd46569ca98b296335463339a18c7b76b91954c71e41a161c343")

        # Extend the predecessor lock through Wave 12, inherited from 19bc526.
        previous = b"".join(manifest.splitlines(keepends=True)[:14])
        self.assertEqual(hashlib.sha256(previous).hexdigest(),
                         "4c0827599194c930c81a20726fe491e72057bfeed76bc878ed4568be869633af")

        archive = b"".join(manifest.splitlines(keepends=True)[:16])
        self.assertEqual(hashlib.sha256(archive).hexdigest(),
                         "125f9efdab3684febb76054226a74b2e1dd82ec1de7e39296795919c3441059e")

        frozen = b"".join(manifest.splitlines(keepends=True)[:18])
        self.assertEqual(hashlib.sha256(frozen).hexdigest(),
                         "b12520e957bcfac3eb78494c9a0cc4591dfcff712bdd6ef9546b5d770fd2447a")

        # Protect the two release snapshots even if their manifest is rewritten.
        release = b"".join(manifest.splitlines(keepends=True)[:20])
        self.assertEqual(hashlib.sha256(release).hexdigest(),
                         "930f8c7ae8b59884354c2b3269b738b00f8629ff3587bd7ba5beb067d1a298f9")

    def test_wave_archive(self):
        manifest = ROOT / "docs/waves/SHA256SUMS"
        expected = {f"docs/waves/WAVE_{i}_{name}.md" for i in range(6, 17)
                    for name in ("ARCHITECTURE", "FINAL_SUMMARY")}
        lines = [line.split("  ") for line in manifest.read_text().splitlines()]
        self.assertEqual(sorted(path for _, path in lines), sorted(expected))
        for digest, path in lines:
            self.assertEqual(digest, hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), path)

    def test_wave14_to_wave16_snapshots(self):
        for name in ("ARCHITECTURE.md", "FINAL_SUMMARY.md"):
            path = ROOT / "docs" / "waves" / f"WAVE_14_{name}"
            current = ROOT / "docs" / "waves" / f"WAVE_16_{name}"
            self.assertEqual(current.read_bytes(), (ROOT / name).read_bytes())
            self.assertIn("NEMOCHONK_WAVE16", DOCUMENTS[name])
            self.assertIn("NEMOCHONK_WAVE15", DOCUMENTS[name])
            self.assertIn("NEMOCHONK_WAVE14", DOCUMENTS[name])
            for phrase in ("Pourquoi", "Comment", "Transférabilité", "SM121a", "SM120a", "NEMOCHONK_WAVE7", "NEMOCHONK_WAVE8", "NEMOCHONK_WAVE9", "NEMOCHONK_WAVE10", "NEMOCHONK_WAVE11", "NEMOCHONK_WAVE12", "NEMOCHONK_WAVE13"):
                self.assertIn(phrase, path.read_text())
                self.assertIn(phrase, DOCUMENTS[name])

    def test_commands_parse(self):
        self.assertGreater(len(self.blocks), 6)
        for block in self.blocks:
            self.assertEqual(syntax(block), "", block)

    def test_commands_leave_production_alone(self):
        commands = "\n".join(re.sub(r"#.*", "", b) for b in self.blocks)
        self.assertEqual(set(re.findall(r"\b180\d\d\b", commands)), {"18028"})
        self.assertNotRegex(commands, r"\b(ssh|scp|sudo|systemctl|reboot)\b|--publish| -p \d")
        self.assertNotRegex(commands, r"--device[= ]|--privileged|podman (?:run|prune|system prune)\b")
        self.assertIn("podman create --pull=never --network=none", commands)
        self.assertIn("podman image inspect", commands)
        self.assertIn("{{.Host.Security.Rootless}}", commands)
        self.assertIn('podman port "$cid"', commands)
        self.assertIn("trap cleanup_offline EXIT", commands)
        for target in re.findall(r"podman (?:stop|rm|kill)(?: -t \d+| -f)? (\S+)", commands):
            self.assertEqual(target.strip(";"), '"$cid"')
        mounts = re.findall(r'-v "?\$(?:MODEL|DFLASH)"?:\S+', commands)
        self.assertEqual({m.split('":')[1] for m in mounts}, {"/models:ro", "/dflash:ro"})

    def test_named_programs_exist(self):
        commands = "\n".join(self.blocks).replace("\\\n", " ")
        loop = re.search(r"for t in (.*?); do\n.*nemochonk_\$\{t\}_gpu", commands, re.S)[1].split()
        self.assertGreater(len(loop), 15)
        for name in [f"nemochonk_{t}_gpu" for t in loop] + re.findall(r"\./(nemochonk_\w*[a-z])\b(?!\$)", commands):
            short = name.removeprefix("nemochonk_").removesuffix("_gpu")
            self.assertTrue(re.search(rf"\b(nemochonk_)?{short}(_gpu)?\b", CMAKE), name)
        used = set(re.findall(r"^client (\w+)", commands, re.M))
        self.assertEqual(used, {*bench.TESTS, *bench.EXTRA})

    def test_references(self):
        steps = set(re.findall(r"^## (\d+)\. ", VERIFY, re.M))
        for name, text in DOCUMENTS.items():
            for step in re.findall(r"`VERIFY_FEDORA\.md`,? step (\d)|step (\d) of `VERIFY_FEDORA\.md`", text):
                self.assertIn("".join(step), steps, name)
            for path in re.findall(r"`((?:tests|crucible|docs|engine|rust|kernels)/[\w./-]+\.\w+)`", text):
                places = [ROOT, ROOT / "crucible", ROOT / "crucible/engine/model/nemochonk"]
                self.assertTrue(any((p / path).exists() for p in places), f"{name}: {path}")


class Roofline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shapes = {}
        for path in (ROOT / "tests/deps/model").glob("header-*.gz"):
            data = gzip.decompress(path.read_bytes())
            cls.shapes |= json.loads(data[8:8 + struct.unpack("<Q", data[:8])[0]])

    def test_streamed_vision_footprint(self):
        layers = {}
        for name, tensor in self.shapes.items():
            if not name.startswith("vision_encoder.transformer.layers."):
                continue
            layer, key = name.split(".", 4)[3:]
            self.assertEqual(tensor["dtype"], "BF16")
            start, end = tensor["data_offsets"]
            layers.setdefault(int(layer), {})[key] = end - start
        self.assertEqual(set(layers), set(range(30)))
        self.assertEqual(len(layers[0]), 9)
        self.assertEqual(max(layers[0].values()), 24 << 20)
        for layer in layers.values():
            self.assertEqual(layer, layers[0])
        tower = sum(sum(layer.values()) for layer in layers.values())
        doc = DOCUMENTS["ARCHITECTURE.md"]
        self.assertIn(f"{sum(layers[0].values()):,} bytes", doc)
        self.assertIn(f"| {tower:,} |", doc)
        self.assertIn(f"**{tower + (576 << 20) + 704_692_224:,}", doc)

    def test_shared_gdp_and_prefix(self):
        # The old Huffman image stored at least one byte per weight,
        # one bit per pair, one 144-byte descriptor per row and a LUT.
        roles = tuple(f".attention.{role}.weight" for role in ("wq", "wk", "wv", "wo_gate"))
        tensors = [t for name, t in self.shapes.items()
                   if name.startswith("layers.") and name.endswith(roles)
                   and name.removesuffix("weight") + "qscale_weight" not in self.shapes]
        self.assertEqual(len(tensors), 128)
        self.assertTrue(all(t["dtype"] == "BF16" and t["shape"][1] == 3072 for t in tensors))
        rows = sum(t["shape"][0] for t in tensors)
        self.assertEqual(rows, 589824)
        floor = rows * (3072 + 192 + 144) + len(tensors) * 4096
        layer = sum(t["data_offsets"][1] - t["data_offsets"][0] for name, t in self.shapes.items()
                    if name.startswith("vision_encoder.transformer.layers.0."))
        weights = (ROOT / "crucible/engine/model/nemochonk/weights.h").read_text()
        count = int(re.search(r"kPrefix = wave7::shared_gdp && wave7::resident_vision \? (\d+) : 0", weights)[1])
        self.assertEqual(count, 14)
        self.assertGreater(floor - layer * count, 0)
        for size in (floor, layer * count, layer * (30 - count), floor - layer * count):
            self.assertIn(f"{size:,}", DOCUMENTS["ARCHITECTURE.md"])

    def test_traffic_of_a_decode_pass(self):
        shapes = self.shapes
        formats = {name.removesuffix("qscale_weight") for name in shapes if name.endswith("qscale_weight")}
        bf16, mx8 = {}, {}  # The number of weights in each part of the table.
        gdp = {name.split("attention.")[0] for name in shapes if name.endswith("w_beta.weight")}
        for name, tensor in shapes.items():
            if not name.startswith("layers.") or not name.endswith(".weight") or len(tensor["shape"]) != 2 or "_conv" in name or ".experts." in name:
                continue
            part = ("Shared FFN" if "shared_experts" in name else "Dense FFN" if ".ffn." in name else "Router" if "attention" not in name else
                    "GDP" if name.split("attention.")[0] in gdp else "DSA")
            group = mx8 if name.removesuffix("weight") in formats else bf16
            group[part] = group.get(part, 0) + tensor["shape"][0] * tensor["shape"][1]
        self.assertEqual(set(bf16) | set(mx8), {"GDP", "Router", "DSA", "Shared FFN", "Dense FFN"})
        number = r"\**([\d,.]+) MB\** \| "
        table = re.findall(rf"^\| \**([\w ]+?)[ ,(*].*?\| {number}{number}{number}\**([\d.]+)(?: ms)?\** \|$", DOCUMENTS["ARCHITECTURE.md"], re.M)
        rows = {name: tuple(float(v.replace(",", "")) for v in values) for name, *values in table}
        self.assertEqual(len(rows), 7, rows)
        # The fewest and most bits of an MXFP8 and a BF16 weight, in the format of wave 1 and in strands: weights_test.hip.
        rates = {1: ((8.25, 11.10), (8.25, 11.37)), 2: ((6.74, 10.74), (7.01, 11.02))}
        for part in set(bf16) | set(mx8):
            row = next(v for k, v in rows.items() if part.startswith(k))
            for column, bounds in rates.items():
                low, high = (mx8.get(part, 0) * mx / 8e6 + bf16.get(part, 0) * bf / 8e6 for mx, bf in bounds)
                self.assertGreaterEqual(row[column], low - .1, part)
                self.assertLessEqual(row[column], high + .1, part)
        *parts, total = rows.values()
        for packed, _, strands, ms in rows.values():
            self.assertAlmostEqual(ms, (strands - packed) / 240, delta=.06)  # 240 GB/s
        for i in (0, 1, 2):
            self.assertAlmostEqual(sum(p[i] for p in parts), total[i], delta=.3)


if __name__ == "__main__":
    unittest.main()
