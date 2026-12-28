#!/usr/bin/env python3
"""check.py PLUGIN.s DRAFTER.s

Check the gfx1151 code of the plugin: each kernel of the native decode path exists for all its row counts, keeps its
registers out of memory (this path exists to save memory traffic), calls no function, and uses the BF16 dot product.
The expert kernels of long prompt passes and the 4-bit kernel of the drafter also keep their registers out of memory and
call no function.
"""
import os
import re
import subprocess
import sys

W9 = int(os.getenv("NEMOCHONK_WAVE9", "255"))
W10 = int(os.getenv("NEMOCHONK_WAVE10", "255"))
# HIP instantiates the ten-row launch even when the host never dispatches
# it. Audit all generated kernels. Check the fused and control bodies below.
ROWS = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16}
# kernel: versions for each row count
BY_ROWS = {"Inputs": 2, "Outputs": 1, "DenseActivated": 1, "DenseDown": 1, "HeadRows": 1, "Alone": 3}
OTHERS = ["NativeUpdate", "NativeShared", "NativeWideMx", "ExpertProjection", "ExpertFirstKernel", "SparseSecondKernel", "Q4BlockKernel"]


def check_barriers(name, code):
    """The LUT load and dense activation can synchronize, the strand loop cannot."""
    # A conditional branch has two successors. Follow both, including assembler
    # fallthrough between blocks and cold paths laid out after the main loop.
    labels = {m[1]: m.start() for m in re.finditer(r"^(\.LBB\d+_\d+):", code, re.M)}
    # LLVM can omit a label on the fallthrough edge. A fence after the loop's
    # conditional back edge belongs to a new block even when no label precedes it.
    transfers = re.finditer(r"^\s*s_(?:cbranch_\w+|branch|endpgm)\b[^\n]*\n", code, re.M)
    starts = sorted({0, *labels.values(), *(m.end() for m in transfers), len(code)})
    next_pc = {}
    barriers = set()
    for lo, hi in zip(starts, starts[1:]):
        block = code[lo:hi]
        if "s_barrier" in block:
            barriers.add(lo)
        edges = {labels[t] for t in re.findall(r"\bs_(?:cbranch_\w+|branch)\s+(\.LBB\d+_\d+)", block)}
        if not re.search(r"\bs_(?:branch|endpgm)\b", block) and hi < len(code):
            edges.add(hi)
        next_pc[lo] = edges
    assert barriers, f"{name} has no table staging barrier"
    for start in barriers:
        seen, todo = set(), [*next_pc[start]]
        while todo:
            pc = todo.pop()
            assert pc != start, f"{name} has a barrier in a loop"
            if pc not in seen:
                seen.add(pc)
                todo.extend(next_pc[pc])


def main(*paths):
    found = []
    for path in paths:
        with open(path) as source:
            text = source.read()
        starts = {m[1]: m.start() for m in re.finditer(r"^(\w+):", text, re.M)}
        before = len(found)
        for m in re.finditer(r"\n\t\.amdhsa_kernel (\w+)\n(.*?)\t\.end_amdhsa_kernel", text, re.S):
            start = starts[m[1]]
            found.append((m[1], text[start:text.index(".Lfunc_end", start)], dict(re.findall(r"\.amdhsa_(\w+) (\S+)", m[2]))))
        count = len(found) - before
        for kind in ("sgpr", "vgpr"):
            spills = re.findall(rf"\.{kind}_spill_count:\s*(\d+)", text)
            assert len(spills) == count > 0, f"{path} has incomplete {kind} spill metadata"
            assert all(v == "0" for v in spills), f"{path} reports {kind} spills in kernel metadata"
    names = subprocess.run(["c++filt"], input="\n".join(f[0] for f in found), capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(names) == len(found) > 500 and all(meta["wavefront_size32"] == "1" for _, _, meta in found)
    print(f"TEST OK the plugin compiles for gfx1151: {len(found)} kernels")

    for name, (_, code, meta) in zip(names, found):
        assert meta["private_segment_fixed_size"] == "0" and "Folded Spill" not in code, f"{name} spills registers"
        assert "scratch_load" not in code and "scratch_store" not in code, f"{name} accesses private scratch"
    for kernel in ("RankProposal", "AdvanceProposal", "PublishRows", "select_window_merge", "GroupedDecodeKernel",
                   "CachedIndexScores", "RegisterMerge"):
        assert any("::" + kernel in name for name in names), kernel
    assert not any("::ExpandStrips" in name or "::ShortRows" in name for name in names)
    print(f"TEST OK zero private scratch and zero SGPR, VGPR or folded spills across all {len(found)} kernels")

    # The high-reuse tile covers 256 x 128 with eight waves. A low
    # register count alone selects the slower Wave 7 schedule.
    threads = 256
    stores = 256 * 128 // (threads * 4)
    tiles, registers = {}, []
    for name, (_, code, meta) in zip(names, found):
        if "native_tile::TileProduct<" not in name:
            continue
        registers.append(int(meta["next_free_vgpr"]))
        assert code.count("v_wmma_f32_16x16x16_bf16") == stores, name
        assert int(meta["group_segment_fixed_size"]) == 24576, name
        assert "ds_load_b128" in code and "buffer_load_b128" in code, name
        tile = re.search(r"native_tile::TileProduct<\([^()]*::Out\)2, (true|false), unsigned short>", name)
        if tile:
            tiles[tile[1]] = code.count("global_store_b64")
    assert tiles == {"true": stores, "false": stores}, f"unexpected BF16 vector store counts: {tiles}"
    assert len(registers) == 7 and min(registers) >= 208 and max(registers) <= 212, registers
    print(f"TEST OK {len(registers)} native tile variants, {min(registers)}..{max(registers)} VGPRs, "
          f"{stores} vector BF16 stores x {threads} threads for aligned and bounded outputs")

    # Structural checks complement numerical emulation. Only assert the
    # optimized shape for enabled bits, so independent controls still work.
    w7 = int(os.getenv("NEMOCHONK_WAVE7", "239"))
    w8 = int(os.getenv("NEMOCHONK_WAVE8", "255"))

    def matching(part):
        hits = [(code, int(meta["group_segment_fixed_size"]))
                for name, (_, code, meta) in zip(names, found) if part in name]
        assert hits, part
        return hits

    for bit, symbol, size, barriers in (
            (4, "native_decode::ExpandGdp<true>", 24576, 1),
            (8, "native_gather::detail::GatherRows<false>", 31168, 4),
            (16, "native_experts::PrefillMixNormPanelKernel", 24704, 1)):
        if w8 & bit:
            for code, lds in matching(symbol):
                assert lds == size and code.count("s_barrier") == barriers, symbol
                if bit == 8 and w7 == 239 and w8 == 255:
                    # Scaling moved to the lower half-wave. No additional
                    # LDS or barrier is needed to publish its compensation.
                    assert code.count("v_max3_f32") == (20 if W9 & 32 else 28), symbol
                    assert code.count("v_wmma_f32_16x16x16_f16") == 32, symbol
                if bit == 16:
                    assert "global_load_b128" in code, symbol
    if w8 & 32:
        [(paired, lds)] = matching("gpu::IndexRuns, false>")
        assert lds == 0 and paired.count("buffer_load_b128") == 2 and "v_mad_i64_i32" in paired
    # The C1 kernel is emitted even when its host launch is disabled.
    [(paired, lds)] = matching("gpu::IndexPairs, false>")
    assert lds == 0 and paired.count("buffer_load_b128") == 2 and "v_mad_i64_i32" in paired
    if W10 & 4:
        [(queue, lds)] = matching("linear::GroupKernel<true, 16>")
        assert queue.count("global_load_b32") == queue.count("global_store_b32") == 1
        assert queue.count("s_barrier") == 3 and lds == 4116
    if w8 & 128 and w7 & 4:
        assert len(matching("gpu::PackIndexedRoute<")) == 2
        matching("merge<crucible::nemochonk::gpu::PrepareMx>")
    for code, lds in matching("gpu::NativeUpdate<10, "):
        if W9 & 2:
            assert lds == (8192 if W9 & 4 else 6144) and "v_dot2_f32_bf16" in code
        else:
            assert lds == 0 and "v_dot2_f32_bf16" not in code
    matching("gpu::NativeShared<10>")
    matching("screen::Coarse<10>")
    ahead8 = W9 & 4 and not W10 & 2
    for code, lds in matching("gpu::NativeUpdate<8, "):
        assert lds == (8192 if ahead8 else 6144), lds
    if W10 & 2 and (w7, w8, W9) == (239, 255, 255):
        used = [int(meta["next_free_vgpr"]) for name, (_, _, meta) in zip(names, found)
                if "gpu::NativeUpdate<8, " in name]
        assert len(used) == 2 and max(used) <= 144, used
    for code, lds in matching("native_decode::Inputs<8, "):
        assert lds == (12288 if ahead8 else 8192)
        if ahead8 and w7 & 2:
            assert "buffer_load_b128" in code and "buffer_load_b64" not in code
    if W9 & 16 and w7 & 32:
        for code, lds in matching("native_experts::SparseSecondKernel<"):
            assert lds == 65536 and code.count("buffer_load_b64") >= 4
            if W10 & 32:
                assert code.count("row_share") >= 4 and code.count("buffer_load_b32") <= 14
    for kernel in ("gpu::StageTarget(", "gpu::StageDraft("):
        [(code, lds)] = matching(kernel)
        assert lds == 0 and "s_barrier" not in code
    print(f"TEST OK panel, gather, expert and decode shapes for masks {w7}/{w8}/{W9}/{W10}")

    rows, others = {name: [] for name in BY_ROWS}, set()
    for name, (_, code, meta) in zip(names, found):
        kernel = re.match(rf"void crucible::nemochonk::(?:kernels::native_decode::({'|'.join(BY_ROWS)})|(?:gpu|kernels::native_experts|kernels::draft_q4)::({'|'.join(OTHERS)}))<(?:\d+, (?=\d))?(\d+)?", name)
        if not kernel:
            continue
        assert "Folded Spill" not in code and "s_swappc" not in code, f"{name} spills registers or calls a function"
        assert meta["private_segment_fixed_size"] == "0", f"{name} has registers in memory"
        if kernel[2]:
            others.add(kernel[2])
        else:
            rows[kernel[1]].append(int(kernel[3]))
            if kernel[1] != "HeadRows":
                check_barriers(name, code)
            assert "v_dot2_f32_bf16" in code or kernel[1] == "DenseActivated", f"{name} has no BF16 dot product"
    for kernel, versions in BY_ROWS.items():
        assert sorted(rows[kernel]) == sorted([*ROWS] * versions), f"{kernel}: {sorted(rows[kernel])}"
    assert others == set(OTHERS), others
    print(f"TEST OK native decode kernels: {sum(map(len, rows.values()))} versions for {len(ROWS)} row counts, no register spills")
    print("TEST OK no workgroup barrier on a loop in any standalone strand projection")


if __name__ == "__main__":
    main(*sys.argv[1:])
