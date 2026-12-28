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

    def test_wave10_image_labels(self):
        titles = [re.search(r'org.opencontainers.image.title="([^"]+)"', v)[1] for v in self.of("LABEL")]
        self.assertEqual(titles, ["mistral5-nano-astra-wave10-tests", "mistral5-nano-astra-wave10"])
        header = (ROOT / "crucible/engine/model/nemochonk/kernels/wave7.h").read_text()
        for wave, mask in ((7, 239), (8, 255), (9, 255), (10, 255)):
            name = f"NEMOCHONK_WAVE{wave}"
            self.assertIn(f"{name}={mask}", self.of("ARG"))
            self.assertIn(f"#define {name} {mask}\n", header)
            self.assertIn(f'set({name} "{mask}" CACHE STRING', CMAKE)
            self.assertIn(f'-D{name}="${{{name}}}"', " ".join(self.of("RUN")))
            for label in self.of("LABEL"):
                self.assertIn(f'io.crucible.nemochonk.wave{wave}="${{{name}}}"', label)

    def test_images_are_pinned(self):
        self.assertIn(f"BASE_IMAGE={BASE}", self.of("ARG"))
        self.assertIn("RUST_IMAGE=docker.io/library/rust@sha256:8514999d4786ef12efe89239e86b3d0a021b94b9d35108c8efe6c79ca7dc1a65", self.of("ARG"))
        stages = [value.split(" AS ") for value in self.of("FROM")]
        self.assertEqual([s[0] for s in stages], ["${BASE_IMAGE}", "engine-build", "${RUST_IMAGE}", "${BASE_IMAGE}"])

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

    def test_the_context_holds_only_the_source(self):
        self.assertEqual((ROOT / ".containerignore").read_text().split(), ["*", "!crucible"])
        self.assertEqual({v.split()[0] for v in self.of("COPY") if not v.startswith("--from")}, {"crucible"})


class BuildScript(unittest.TestCase):
    def build(self, *args, root=ROOT, rootless=True, mask="239", new="255", wave9="255", wave10="255"):
        """The podman commands of the script. A shell script that prints its arguments takes the place of podman."""
        with tempfile.TemporaryDirectory() as folder:
            podman = pathlib.Path(folder, "podman")
            podman.write_text(f'#!/bin/sh\necho "$*" >> {folder}/calls\n'
                              f'if [ "$1" = info ]; then echo {str(rootless).lower()}; fi\n')
            podman.chmod(0o755)
            done = subprocess.run([root / "build_fedora.sh", *args], capture_output=True, text=True,
                                  env={**os.environ, "NEMOCHONK_WAVE7": mask, "NEMOCHONK_WAVE8": new, "NEMOCHONK_WAVE9": wave9, "NEMOCHONK_WAVE10": wave10, "PATH": f"{folder}:{os.environ['PATH']}"})
            calls = pathlib.Path(folder, "calls")
            self.printed = done.stdout.splitlines()
            return done.returncode, calls.read_text().splitlines() if calls.exists() else []

    def test_commands(self):
        tag, build = "localhost/mistral5-nano-astra:wave10", r"build --build-arg SOURCE_ID=[0-9a-f]{40} --build-arg BUILD_JOBS=4 --build-arg NEMOCHONK_WAVE7=239 --build-arg NEMOCHONK_WAVE8=255 --build-arg NEMOCHONK_WAVE9=255 --build-arg NEMOCHONK_WAVE10=255 "
        check = "info --format {{.Host.Security.Rootless}}"
        for args, builds in {(): [f"-t {tag} ."], ("--tests",): [f"-t {tag} .", f"--target gpu-tests -t {tag}-tests ."]}.items():
            status, calls = self.build(*args)
            self.assertEqual((status, len(calls), calls[0]), (0, len(builds) + 1, check))
            for call, end in zip(calls[1:], builds):
                self.assertRegex(call, f"^{build}{re.escape(end)}$")

    def test_ablation_mask(self):
        for mask in ("0", "111", "127", "191", "239", "254"):
            status, calls = self.build("--tests", mask=mask)
            self.assertEqual((status, len(calls)), (0, 3))
            for call in calls[1:]:
                self.assertIn(f"--build-arg NEMOCHONK_WAVE7={mask} ", call)
        for mask in ("", "-1", "025", "256", "0xff", "1 2"):
            self.assertEqual(self.build("--tests", mask=mask), (2, []))

    def test_wave8_to_wave10_controls(self):
        for wave, key in ((8, "new"), (9, "wave9"), (10, "wave10")):
            for mask in ("0", "31", "63", "64", "128", "255", *(str(255 ^ (1 << bit)) for bit in range(8))):
                status, calls = self.build("--tests", **{key: mask})
                self.assertEqual((status, len(calls)), (0, 3))
                for call in calls[1:]:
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

    def test_paired_scans(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["verify_index_scans"]
        prefix = (b"\xa5.name\xd9\x89_ZN8crucible9nemochonk7kernels10dsa_detail12index_scores"
                  b"ILi6ENS0_3gpu")
        ragged, single = (prefix + scan + b"ELb0EEE" for scan in (b"9IndexRuns", b"10IndexPairs"))
        check(ragged + single, 255)
        check(single, 0)
        with self.assertRaises(AssertionError):
            check(b"", 0)
        for stale in (ragged, single, ragged + ragged, single + single + ragged):
            with self.assertRaises(AssertionError):
                check(stale, 255)

    def test_device_notes(self):
        check = runpy.run_path(str(ROOT / "tests/isa/linked.py"))["kernel_count"]
        fields = (b".private_segment_fixed_size", b".sgpr_spill_count", b".vgpr_spill_count")
        record = b"\x84" + b"".join(bytes([0xa0 | len(f)]) + f + b"\0" for f in fields)
        record += b"\xaf.wavefront_size\x20"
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
        for broken in (good + image, note(b"\x92" + record), good[:-10]):
            with self.assertRaises(AssertionError):
                check(broken)


class Documents(unittest.TestCase):
    blocks = re.findall(r"```bash\n(.*?)```", VERIFY, re.S)

    def test_they_exist(self):
        self.assertTrue({"ARCHITECTURE.md", "VERIFY_FEDORA.md", "FINAL_SUMMARY.md"}.issubset(set(DOCUMENTS)))

    def test_wave_archive(self):
        manifest = ROOT / "docs/waves/SHA256SUMS"
        expected = {f"docs/waves/WAVE_{i}_{name}.md" for i in range(6, 11)
                    for name in ("ARCHITECTURE", "FINAL_SUMMARY")}
        lines = [line.split("  ") for line in manifest.read_text().splitlines()]
        self.assertEqual(sorted(path for _, path in lines), sorted(expected))
        for digest, path in lines:
            self.assertEqual(digest, hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), path)

    def test_wave10_snapshots(self):
        for name in ("ARCHITECTURE.md", "FINAL_SUMMARY.md"):
            path = ROOT / "docs" / "waves" / f"WAVE_10_{name}"
            self.assertEqual(path.read_bytes(), (ROOT / name).read_bytes())
            for phrase in ("Pourquoi", "Comment", "Transférabilité", "SM121a", "SM120a", "NEMOCHONK_WAVE7", "NEMOCHONK_WAVE8", "NEMOCHONK_WAVE9", "NEMOCHONK_WAVE10"):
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
        header_dir = ROOT / "tests/deps/model"
        headers = sorted(header_dir.glob("header-*.gz")) if header_dir.is_dir() else []
        if not headers:
            raise unittest.SkipTest("Optional checkpoint header fixtures (tests/deps/model/header-*.gz) not present")
        cls.shapes = {}
        for path in headers:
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
