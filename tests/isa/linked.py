#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify ROCm 10.2 link products and AMDGPU notes without loading any ELF."""
from pathlib import Path
import re
import struct
import subprocess
import sys


GPU_PROGRAMS = frozenset("""
    linear gdp dsa ops parity g64 kld batch_decode routed_grouped_moe sparse_w2 tree vision huffman
    native_prefill native_wide native_scan native_attend native_experts native_select native_gather
    native_tile native_decode native_fused native_head dflash2 native_model kld_long rollback
""".split())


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
        # A zero fixed segment alone does not exclude dynamic stack use.
        key = b"\xb3.uses_dynamic_stack"
        assert data.count(key) == data.count(key + b"\xc2") == count, "AMDGPU dynamic stack"
        total += count
    return total


def check_lds(bundle, position, expected, shape):
    key = b"\xb9.group_segment_fixed_size"
    at = bundle.rfind(key, max(0, position - 256), position)
    assert at >= 0, shape
    if expected < 128:
        encoded = bytes([expected])
    elif expected < 256:
        encoded = b"\xcc" + bytes([expected])
    else:
        encoded = b"\xcd" + struct.pack(">H", expected)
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


def vgpr_count(bundle, m):
    # Read the kernel's own note. An adjacent kernel's count must never
    # satisfy a missing, duplicated or malformed register field.
    end = bundle.find(b"\xaf.wavefront_size", m.end(), m.end() + 768)
    assert end > m.end()
    fields = bundle[m.end():end]
    key = b"\xab.vgpr_count"
    assert b"\xa5.name" not in fields and fields.count(key) == 1
    raw = fields.split(key)[1]
    assert raw and (0 < raw[0] < 128 or (raw[0] == 0xcc and len(raw) >= 2))
    value = raw[1] if raw[0] == 0xcc else raw[0]
    return value


def verify_index_scans(bundle, mask, wave12, wave14=0, wave16=0):
    """Distinguish both paired index specializations from the scalar scan."""
    if wave16 & 1:
        name = (rb"\xa5\.name\xd9._ZN8crucible9nemochonk7kernels10dsa_detail16index_scores_f16"
                rb"ILi6ENS0_3gpu(9IndexRuns|10IndexPairs|10DraftPairs)ELb[01]EEE")
        expected = [b"10DraftPairs", b"10IndexPairs", b"9IndexRuns"] if mask & 32 else [b"10DraftPairs", b"10IndexPairs"]
        scans = list(re.finditer(name, bundle, re.S))
        assert sorted(m[1] for m in scans) == expected, "wrong paired fdot2 index scans"
        counts = {}
        for m in scans:
            tag = m[1]
            size = 2048 if tag == b"10DraftPairs" else (4096 if tag == b"9IndexRuns" else 8192)
            check_lds(bundle, m.start(), size, tag)
            value = vgpr_count(bundle, m)
            assert 0 < value <= 64, (tag, value)
            counts[tag.decode()[2:] if tag.startswith(b"10") else tag.decode()[1:]] = value
        return counts
    name = (rb"\xa5\.name\xd9._ZN8crucible9nemochonk7kernels10dsa_detail12index_scores"
            rb"ILi6ENS0_3gpu(9IndexRuns|10IndexPairs)ELb0EEE")
    expected = [b"10IndexPairs", b"9IndexRuns"] if mask & 32 else [b"10IndexPairs"]
    scans = list(re.finditer(name, bundle, re.S))
    assert sorted(m[1] for m in scans) == expected, "wrong paired index scans"
    counts = {}
    for m in scans:
        ragged = m[1] == b"9IndexRuns"
        size = (8192 if wave14 & 64 else 8256) * (1 if ragged else 2)
        check_lds(bundle, m.start(), size if wave12 & 1 else 0, m[1])
        value = vgpr_count(bundle, m)
        limit = (73 if ragged else 69) if wave12 & 1 else (170 if ragged else 166)
        assert 0 < value <= limit, (m[1], value, limit)
        counts["IndexRuns" if ragged else "IndexPairs"] = value
    return counts


def verify_outputs(bundle, wave13, wave15=None):
    """Match the native output kernels in the linked plugin, including LDS and VGPR fields."""
    name = rb"\xa5\.name\xd9._ZN8crucible9nemochonk7kernels13native_decode7OutputsILi(4|5|6|8|10|12|16)EEE"
    caps = {6: 116, 8: 144, 10: 165, 12: 183, 16: 214} if wave13 & 1 else {
        6: 169, 8: 157, 10: 174, 12: 189, 16: 225}
    if wave15 is not None:
        caps.update({4: 97, 5: 107} if wave15 & 4 else {4: 136, 5: 145})
    records = {}
    for m in re.finditer(name, bundle, re.S):
        width = int(m[1])
        if wave15 is None and width < 6:
            continue
        assert width not in records, width
        check_lds(bundle, m.start(), 12288 if width == 10 else 8192, width)
        value = vgpr_count(bundle, m)
        assert 0 < value <= caps[width], (width, value, caps[width])
        records[width] = value
    assert records.keys() == caps.keys(), records
    return records


def verify_draft_shapes(bundle, wave15):
    """Both the queued and standalone MTP attention bodies must have the packed tile."""
    prefix = rb"\xa5\.name\xd9._ZN8crucible9nemochonk"
    shapes = (
        (b"7kernels10dsa_detail3mqaINS1_11DsaDraftRow", 2, 9248 if wave15 & 8 else 17440),
        (b"11dflash2_gpu12_GLOBAL__N_115TopKMergeKernel", 1, 12864 if wave15 & 32 else 64),
    )
    counts = []
    for pattern, expected, size in shapes:
        records = list(re.finditer(prefix + pattern, bundle, re.S))
        assert len(records) == expected, (pattern, len(records))
        for match in records:
            check_lds(bundle, match.start(), size, pattern)
            regs = vgpr_count(bundle, match)
            assert 0 < regs <= (24 if expected == 1 else 128), (pattern, regs)
            counts.append(regs)
    return counts


def verify_selection(bundle, wave13, wave14):
    """Match the actual panel and vocabulary kernels, independently of labels."""
    extra = 3 * 257 * 4 if wave14 & 128 else 0
    shapes = [
        (b"10dsa_detailL17CachedIndexScoresE", 16640, 116),
        (b"10dsa_detailL13RegisterMergeE", 1064 + 18 * 32 + extra, 126 if extra else 128),
        # The link build allocates 63 VGPRs here. Standalone clang emits 62.
        (b"6screen7RescoreINS2_10NativeHeadE", 4112 if wave14 & 8 else 4096, 63 if wave14 & 8 else 64),
    ]
    for blocks, limit in ((16, 104 if extra else 103), (32, 198)):
        size = 1064 + (blocks * 32 if wave13 & 64 else 0) + extra
        shapes.append((f"13native_select6detailL9SelectRowILi{blocks}E".encode(), size, limit))
    counts = {}
    for symbol, size, limit in shapes:
        pattern = rb"\xa5\.name\xd9._ZN8crucible9nemochonk7kernels" + symbol
        matches = list(re.finditer(pattern, bundle, re.S))
        assert len(matches) == 1, (symbol, "missing or duplicate")
        m = matches[0]
        check_lds(bundle, m.start(), size, symbol)
        value = vgpr_count(bundle, m)
        assert value <= limit, (symbol, value, limit)
        counts[symbol.decode()] = value
    return counts


def verify_queues(bundle, wave16=0):
    """Both the single-slot and ragged launch must contain the fused route block."""
    name = (rb"\xa5\.name\xd9._ZN8crucible9nemochonk7kernels10dsa_detail3mqaINS1_8DsaKvRowELb0E"
            rb"(NS1_8DsaBatchENS0_3gpu|NS0_3gpu13AttentionViewENS5_)14AttentionQueueEEE")
    queues = list(re.finditer(name, bundle, re.S))
    assert len(queues) == len({m[1] for m in queues}) == 2, "missing or duplicate attention queue"
    for m in queues:
        check_lds(bundle, m.start(), 17440, "attention queue")
        if wave16 & 4:
            regs = vgpr_count(bundle, m)
            assert 0 < regs <= 96, ("attention queue", regs)


def verify_wave16(bundle, wave16):
    """Verify Wave 16 2-sweep top-k and fused prefill kernels in the linked plugin."""
    prefix = rb"\xa5\.name\xd9._ZN8crucible9nemochonk7kernels"
    shapes = [
        (b"14native_prefill22ExpandMx8AttentionTileE", 1, 8192, 32),
        (b"7huffman20ExpandRowsPairKernelE", 1, 4096, 72),
        (b"12native_routeL9RouteRowsILb1EE", 1, 0, 72),
    ]
    if wave16 & 2:
        shapes.extend([
            (b"10dsa_detail17select_mwg_coarseI", 2, 16384, 36),
            (b"10dsa_detail25select_mwg_compact_finishI", 2, 4096, 40),
        ])
    counts = {}
    for pattern, expected, size, limit in shapes:
        records = list(re.finditer(prefix + pattern, bundle, re.S))
        assert len(records) == expected, (pattern, len(records))
        vals = []
        for match in records:
            check_lds(bundle, match.start(), size, pattern)
            regs = vgpr_count(bundle, match)
            assert 0 < regs <= limit, (pattern, regs, limit)
            vals.append(regs)
        counts[pattern.decode()] = vals
    return counts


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
    w11 = read_mask(11, 255)
    w12 = read_mask(12, 255)
    w13 = read_mask(13, 255)
    w14 = read_mask(14, 255)
    w15 = read_mask(15, 255)
    w16 = read_mask(16, 255)
    # ROCm 10.2 emits all 13 ten-row specializations, both by-value staging kernels
    # and all 28 Wave 16 drafter kernels even when the host control mask is zero.
    expected = 915 + int(bool(w8 & 32)) + 13 + 2 + 1 + 2 + 4 + 28 + (3 if w16 & 1 else 0) - (4 if w16 & 2 else 0)
    required = {f"nemochonk_{unit}_gpu" for unit in GPU_PROGRAMS}
    actual = {target.name for target in tests}
    assert len(tests) == len(required) == 28 and actual == required, (required - actual, actual - required)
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
            counts = verify_index_scans(data[offset:offset + size], w8, w12, w14, w16)
            print("Linked index .vgpr_count", counts)
            verify_queues(data[offset:offset + size], w16)
            print("Linked Wave 16 .vgpr_count", verify_wave16(data[offset:offset + size], w16))
            if (read_mask(7, 239), w8, w9, w10, w11, w12) == (239, 255, 255, 255, 255, 255):
                print("Linked selection .vgpr_count", verify_selection(data[offset:offset + size], w13, w14))
                print("Linked Outputs .vgpr_count", verify_outputs(data[offset:offset + size], w13, w15))
                print("Linked draft MQA and top-k .vgpr_count", verify_draft_shapes(data[offset:offset + size], w15))
        else:
            kernels += count
    assert b"crucible_plugin_v1" in subprocess.check_output(["readelf", "--dyn-syms", "-W", plugin])
    print(f"Verified plugin ({expected} kernels, W11={w11}, W12={w12}, W13={w13}, W14={w14}, W15={w15}, W16={w16}), CPU reference and {len(tests)} gfx1151 binaries "
          f"({kernels} test kernel records including duplicates), zero scratch and spills")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
