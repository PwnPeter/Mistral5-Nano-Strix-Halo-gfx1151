#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify ROCm 10.2 link products and AMDGPU notes without loading any ELF."""
from pathlib import Path
import re
import struct
import subprocess
import sys


def kernel_count(bundle):
    # Each uncompressed gfx1151 code object has one NT_AMDGPU_METADATA note.
    # ROCm 10.2 emits a MessagePack map starting with the kernel array. Check
    # the declared array length independently of the number of fields found.
    objects = bundle.count(b"\x7fELF\x02\x01\x01\x40")
    notes = list(re.finditer(re.escape(b"AMDGPU\0\0\x83\xaeamdhsa.kernels"), bundle))
    assert objects == len(notes) == bundle.count(b"amdgcn-amd-amdhsa--gfx1151") > 0
    total = 0
    for note in notes:
        namesz, size, kind = struct.unpack_from("<III", bundle, note.start() - 12)
        assert namesz == 7 and kind == 32
        start = note.start() + 8
        data = bundle[start:start + size]
        assert len(data) == size and b"amdhsa.target" in data and b"gfx1151" in data
        pos = note.end() - start
        tag = data[pos]
        if 0x90 <= tag <= 0x9f:
            count = tag - 0x90
        else:
            assert tag == 0xdc
            count = struct.unpack_from(">H", data, pos + 1)[0]
        assert count > 0
        # LLVM uses fixstr keys, then one-byte positive fixints for these
        # expected values. Reject missing fields and unknown encodings.
        for field, value in ((b".private_segment_fixed_size", 0), (b".sgpr_spill_count", 0),
                             (b".vgpr_spill_count", 0), (b".wavefront_size", 32)):
            key = bytes([0xa0 | len(field)]) + field
            assert data.count(key) == data.count(key + bytes([value])) == count, field
        total += count
    return total


def check_lds(bundle, position, expected, shape):
    key = b"\xb9.group_segment_fixed_size"
    at = bundle.rfind(key, max(0, position - 256), position)
    assert at >= 0, shape
    encoded = b"\xcd" + struct.pack(">H", expected) if expected else b"\0"
    assert bundle.startswith(encoded, at + len(key)), (shape, "wrong LDS", expected)


def verify_gather(bundle, mask):
    # Check every test which includes GatherRows, including the separately
    # generated short model. The new factor staging uses existing padding.
    name = rb"\xa5\.name\xd9._ZN8crucible9nemochonk7kernels13native_gather6detailL10GatherRowsILb[01]EE"
    matches = list(re.finditer(name, bundle, re.S))
    for m in matches:
        check_lds(bundle, m.start(), 31168 if mask & 8 else 32192, "GatherRows")
    return len(matches)


def verify_updates(bundle, mask, wave10):
    """Reject an older, spill-free plugin linked against the wrong Strands reader."""
    # The pinned compiler writes a MessagePack str8 name after the LDS size.
    # These four kernels use a positive fixint (zero) or a big-endian uint16.
    name = rb"\xa5\.name\xd9._ZN8crucible9nemochonk3gpu12NativeUpdateILi(8|10)ELi(1536|4096)EE"
    seen = set()
    for m in re.finditer(name, bundle, re.S):
        shape = (int(m[1]), int(m[2]))
        assert shape not in seen, shape
        seen.add(shape)
        ahead = mask & 4 and not (shape[0] == 8 and wave10 & 2)
        expected = 8192 if ahead else 6144
        if shape[0] == 10 and not mask & 2:
            expected = 0
        check_lds(bundle, m.start(), expected, shape)
    assert seen == {(r, k) for r in (8, 10) for k in (1536, 4096)}, seen


def verify_index_scans(bundle, mask):
    """Distinguish both paired index specializations from the scalar scan."""
    name = (rb"\xa5\.name\xd9._ZN8crucible9nemochonk7kernels10dsa_detail12index_scores"
            rb"ILi6ENS0_3gpu(9IndexRuns|10IndexPairs)ELb0EEE")
    expected = [b"10IndexPairs", b"9IndexRuns"] if mask & 32 else [b"10IndexPairs"]
    assert sorted(re.findall(name, bundle, re.S)) == expected, "wrong paired index scans"


def verify(build):
    tests = sorted((build / "bin").glob("nemochonk_*_gpu"))
    plugin = build / "lib/libcrucible_nemochonk.so"
    reference = build / "bin/nemochonk_native_model"
    # W8 gates instantiation of the ragged IndexRuns specialization.
    # Even with W8=W10=0, ROCm 10.2 emits the C1 IndexPairs kernel.
    config = build / "CMakeCache.txt"
    def read_mask(wave, default):
        if not config.exists():
            return default
        value = re.search(rf"^NEMOCHONK_WAVE{wave}:STRING=(\d+)$", config.read_text(), re.M)
        assert value and int(value[1]) <= 255, f"missing or invalid Wave {wave} build mask"
        return int(value[1])

    w8 = read_mask(8, 255)
    w9 = read_mask(9, 255)
    w10 = read_mask(10, 255)
    # ROCm 10.2 emits all 13 ten-row specializations and both by-value
    # staging kernels even when W9=0 selects the old host launch policy.
    expected = 915 + int(bool(w8 & 32)) + 13 + 2 + 1
    assert len(tests) == 28 and (build / "bin/nemochonk_native_model_gpu") in tests
    kernels = 0
    for target in [reference, plugin, *tests]:
        data = target.read_bytes()
        assert data.startswith(b"\x7fELF\x02\x01") and data[18:20] == b"\x3e\x00", target
        if target == reference:
            continue
        sections = subprocess.check_output(["readelf", "-SW", target])
        section = re.search(rb"\.hip_fatbin\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)\s", sections)
        assert section, target
        offset, size = (int(n, 16) for n in section.groups())
        assert offset + size <= len(data), target
        try:
            count = kernel_count(data[offset:offset + size])
        except AssertionError as error:
            raise AssertionError(f"{target.name} failed AMDGPU metadata checks {error}") from error
        gathers = verify_gather(data[offset:offset + size], w8)
        if target == plugin or target.name in ("nemochonk_native_model_gpu", "nemochonk_native_gather_gpu"):
            assert gathers, (target.name, "missing GatherRows")
        if target == plugin:
            assert count == expected, (count, expected)
            verify_updates(data[offset:offset + size], w9, w10)
            verify_index_scans(data[offset:offset + size], w8)
        else:
            kernels += count
    assert b"crucible_plugin_v1" in subprocess.check_output(["readelf", "--dyn-syms", "-W", plugin])
    print(f"Verified plugin ({expected} kernels), CPU reference and {len(tests)} gfx1151 binaries "
          f"({kernels} test kernel records including duplicates), zero scratch and spills")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
