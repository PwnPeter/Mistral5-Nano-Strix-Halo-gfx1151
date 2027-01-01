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
W11 = int(os.getenv("NEMOCHONK_WAVE11", "255"))
W12 = int(os.getenv("NEMOCHONK_WAVE12", "255"))
W13 = int(os.getenv("NEMOCHONK_WAVE13", "255"))
W14 = int(os.getenv("NEMOCHONK_WAVE14", "255"))
W15 = int(os.getenv("NEMOCHONK_WAVE15", "255"))
W16 = int(os.getenv("NEMOCHONK_WAVE16", "255"))
W17 = int(os.getenv("NEMOCHONK_WAVE17", "255"))
W18 = int(os.getenv("NEMOCHONK_WAVE18", "255"))
# HIP instantiates the ten-row launch even when the host never dispatches
# it. Audit all generated kernels. Check the fused and control bodies below.
ROWS = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16}
# kernel: versions for each row count
BY_ROWS = {"Inputs": 2, "Outputs": 1, "DenseActivated": 1, "DenseDown": 1, "HeadRows": 1, "Alone": 3}
OTHERS = ["NativeUpdate", "NativeShared", "NativeWideMx", "ExpertProjection", "ExpertFirstKernel", "SparseSecondKernel", "Q4BlockKernel"]


def control_flow(code):
    # A conditional branch has two successors. Follow both, including assembler
    # fallthrough between blocks and cold paths laid out after the main loop.
    labels = {m[1]: m.start() for m in re.finditer(r"^(\.LBB\d+_\d+):", code, re.M)}
    # LLVM can omit a label on the fallthrough edge. A fence after the loop's
    # conditional back edge belongs to a new block even when no label precedes it.
    transfers = re.finditer(r"^\s*s_(?:cbranch_\w+|branch|endpgm)\b[^\n]*\n", code, re.M)
    starts = sorted({0, *labels.values(), *(m.end() for m in transfers), len(code)})
    next_pc = {}
    blocks = {}
    for lo, hi in zip(starts, starts[1:]):
        block = blocks[lo] = code[lo:hi]
        edges = {labels[t] for t in re.findall(r"\bs_(?:cbranch_\w+|branch)\s+(\.LBB\d+_\d+)", block)}
        if not re.search(r"\bs_(?:branch|endpgm)\b", block) and hi < len(code):
            edges.add(hi)
        next_pc[lo] = edges
    return blocks, next_pc, labels


def check_queue_paths(code, splits=64):
    """Check all six sites for *each* dispatch and reject any cross-path route work."""
    blocks, edges, labels = control_flow(code)
    assert code.count("s_barrier") == 9, "expected three attention and two sets of three route sites"
    assert re.search(rf"s_cmp_lg_u32 s\d+, {splits}\s+s_cbranch_scc0 ", blocks[0]) and len(edges[0]) == 2
    # ROCm 10.2 predicates the flat queue after a common exit from attention.
    # Recognize its flag by data flow. It must start at zero and the only
    # nonzero definition must be exclusive to the 64-split dispatch.
    flag, guard, exit_pc = None, None, None
    for pc, block in blocks.items():
        m = re.search(r"s_and_b32 vcc_lo, exec_lo, (s\d+)\s+s_cbranch_vccz (\.LBB\d+_\d+)", block)
        if m and "s_endpgm" in blocks[labels[m[2]]]:
            assert flag is None
            flag, guard, exit_pc = m[1], pc, labels[m[2]]
    assert flag and f"s_mov_b32 {flag}, 0" in blocks[0] and exit_pc in edges[guard], "flat queue guard"
    uses = [line.strip() for line in code.splitlines() if re.search(rf"\b{flag}\b", line)]
    assert sorted(uses) == sorted([f"s_mov_b32 {flag}, 0"] * 2 + [f"s_mov_b32 {flag}, -1",
                                                               f"s_and_b32 vcc_lo, exec_lo, {flag}"])
    assert all(not int(lo) <= int(flag[1:]) <= int(hi) for lo, hi in re.findall(r"s\[(\d+):(\d+)\]", code))
    [enable] = [pc for pc, b in blocks.items() if f"s_mov_b32 {flag}, -1" in b]

    def reachable(start, flat):
        seen, todo = set(), [start]
        while todo:
            pc = todo.pop()
            if pc in seen:
                continue
            seen.add(pc)
            # With no reachable definition of -1, exec & 0 always takes vccz.
            todo.extend([exit_pc] if pc == guard and not flat else edges[pc])
        assert (enable in seen) == flat and guard in seen and exit_pc in seen
        body = "".join(blocks[pc] for pc in sorted(seen))
        assert body.count("s_barrier") == 6, "attention or queue barrier count changed"
        assert body.count("global_load_b32") == 3 and body.count("global_store_b32") == 2
        return seen

    short, full = sorted(edges[0])
    assert full == labels[re.search(r"s_cbranch_scc0 (\.LBB\d+_\d+)", blocks[0])[1]]
    a, b = reachable(short, False), reachable(full, True)
    for region in (a & b, a - b, b - a):
        body = "".join(blocks[pc] for pc in sorted(region))
        assert body.count("s_barrier") == 3 and body.count("global_store_b32") == 1
    assert sum(blocks[pc].count("s_barrier") for pc in a | b) == code.count("s_barrier")


def check_barriers(name, code):
    """The LUT load and dense activation can synchronize, the strand loop cannot."""
    blocks, next_pc, _ = control_flow(code)
    barriers = {pc for pc, block in blocks.items() if "s_barrier" in block}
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
        assert meta["uses_dynamic_stack"] == "0", f"{name} requires dynamic stack"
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

    if (w7, w8, W9, W10, W11) == (239, 255, 255, 255, 255):
        expected = 934 + 4 + 28 + (3 if W16 & 1 else 0) - (4 if W16 & 2 else 0)
        # RaBitQ: the two build kernels, and sixteen widths of stage 1 with the five other kernels of a pass.
        expected += 2 + (21 if W17 & 1 else 0)
        if W18 == 255:
            expected += 40
        assert len(found) == expected, f"unexpected release kernel inventory: {len(found)} != {expected}"

    def matching(part):
        hits = [(code, int(meta["group_segment_fixed_size"]))
                for name, (_, code, meta) in zip(names, found) if part in name]
        assert hits, part
        return hits

    def shape(part):
        [(code, meta)] = [(code, meta) for name, (_, code, meta) in zip(names, found) if part in name]
        return code, int(meta["next_free_vgpr"]), int(meta["group_segment_fixed_size"])

    if (w7, w8, W9, W10, W11, W12) == (239, 255, 255, 255, 255, 255):
        # Do not silently substitute the eight-query-tile scorer. It can
        # also compile without any scratch or spills.
        score, used, lds = shape("dsa_detail::CachedIndexScores(")
        assert (used, lds, score.count("v_wmma_f32_16x16x16_f16")) == (116, 16640, 8)
        drafts = matching("dsa_detail::mqa<crucible::nemochonk::kernels::DsaDraftRow,")
        draft_bytes = 9248 if W15 & 8 else 17440
        assert len(drafts) == 2 and all(size == draft_bytes for _, size in drafts)
        _, merge_regs, merge_lds = shape("::TopKMergeKernel(")
        if W15 & 32:
            assert merge_lds == 12864 and merge_regs <= 24
        print(f"TEST OK draft attention {draft_bytes} B LDS, DFlash merge {merge_regs} VGPRs, {merge_lds} B LDS")
        outputs = {}
        for width, cap, control in ((4, 97, 136), (5, 107, 145)):
            body, used, lds = shape(f"native_decode::Outputs<{width}>")
            assert lds == 8192 and body.count("s_barrier") == 2
            assert used <= (cap if W15 & 4 else control), (width, used)
            outputs[width] = used
        for width, compact, control in ((6, 116, 169), (8, 144, 157), (10, 165, 174),
                                        (12, 183, 189), (16, 214, 225)):
            body, used, lds = shape(f"native_decode::Outputs<{width}>")
            assert used <= (compact if W13 & 1 else control), (width, used)
            assert lds == (12288 if width == 10 else 8192) and body.count("s_barrier") == 2
            outputs[width] = used
        print("TEST OK four query tiles, 116 VGPRs, 16640 B LDS. Outputs VGPRs", outputs)
        assert score.count("s_barrier") == 1
        assert score.count("global_store_b32") == (17 if W14 & 16 else 16)
        # One extra live address on the 16K path stays in the same
        # allocation granule. Charge every byte of the replicated bins.
        extra = 3 * 257 * 4 if W14 & 128 else 0
        merge, merge_regs, merge_lds = shape("dsa_detail::RegisterMerge(")
        assert merge_lds == 1064 + 18 * 32 + extra and merge.count("s_barrier") == (12 if W16 & 32 else 9)
        if extra:
            assert merge_regs <= (157 if W18 & 32 else 126), merge_regs
        print(f"TEST OK RegisterMerge {merge_regs} VGPRs, {merge_lds} B LDS")
        for blocks, limit in ((16, 104 if extra else 103), (32, 198)):
            body, used, lds = shape(f"native_select::detail::SelectRow<{blocks}>")
            assert used <= limit and body.count("global_load_b128") == blocks, (blocks, used)
            assert lds == 1064 + (32 * blocks if W13 & 64 else 0) + extra
            assert body.count("s_barrier") == (9 if W13 & 64 else 7)
            print(f"TEST OK SelectRow<{blocks}> {used} VGPRs, {lds} B LDS")
        if W16 & 2:
            _, fast_init_regs, fast_init_lds = shape("dsa_detail::select_mwg_init_fast(")
            assert fast_init_lds == 0 and fast_init_regs <= 12
            coarse = matching("dsa_detail::select_mwg_coarse<")
            assert len(coarse) == 2 and all(lds == 16384 and body.count("s_barrier") == 7 for body, lds in coarse)
            finish = matching("dsa_detail::select_mwg_compact_finish<")
            assert len(finish) == 2 and all(lds == 4096 for _, lds in finish)
            assert not any("dsa_detail::select_mwg_radix<" in n or "dsa_detail::select_mwg_scatter<" in n for n in names)
        else:
            init, _, _ = shape("dsa_detail::select_mwg_init(")
            assert init.count("global_store_b128") == (2 if W13 & 2 else 0)
            for stage in range(3):
                passes = matching(f"dsa_detail::select_mwg_radix<{stage},")
                assert len(passes) == 2
                for body, lds in passes:
                    bins = 1024 if stage == 2 else 2048
                    assert lds == 4 * bins + 36
                    hist = bins // 1024 if W13 & 32 else 0
                    assert body.count("global_load_b128") == hist + int(bool(W13 & 2))
                    if W13 & 32:
                        assert body.count("s_barrier") == 6
            scatter = matching("dsa_detail::select_mwg_scatter<")
            assert len(scatter) == 2
            for body, lds in scatter:
                assert lds == 36 and body.count("s_barrier") == 6
                assert body.count("global_load_b128") == int(bool(W13 & 2))
                if W14 & 32 and W13 & 2:
                    assert body.count("ds_bpermute_b32") == 13
        rescore, head_regs, head_lds = shape("screen::Rescore<crucible::nemochonk::kernels::screen::NativeHead>")
        assert head_lds == (4112 if W14 & 8 else 4096)
        assert rescore.count("s_barrier") == (2 if W14 & 8 else 1)
        if W14 & 8:
            assert head_regs <= 62 and rescore.count("global_store_b32") == 2
        print(f"TEST OK native rescore {head_regs} VGPRs, {head_lds} B LDS")
        if W17 & 1:
            used = []
            for width in range(1, 17):
                body, regs, lds = shape(f"screen::rabitq::ScreenKernel<{width}, ")
                assert lds == 64 * width and body.count("v_dot8_i32_iu4") == body.count("v_bcnt_u32_b32") * 4, width
                assert "v_writelane_b32" not in body, f"stage 1 at {width} rows spills scalar registers"
                used.append(regs)
            assert max(used) <= (104 if W18 & 1 else 96), used
            exact, exact_regs, exact_lds = shape("screen::rabitq::ScreenExact<")
            assert exact_lds == 4096 and exact_regs <= 96 and "v_dot2_f32_bf16" in exact
            print(f"TEST OK RaBitQ stage 1 {min(used)}..{max(used)} VGPRs at 1..16 rows, exact stage {exact_regs} VGPRs")
        if not (W16 & 1):
            runs, _, _ = shape("gpu::IndexRuns, false>")
            assert len(re.findall(r"\bs_load_b32\b", runs)) == (2 if W13 & 128 else 3)
        _, mx8_regs, mx8_lds = shape("native_prefill::ExpandMx8AttentionTile(")
        assert mx8_lds == 8192 and mx8_regs <= 32
        _, pair_regs, pair_lds = shape("huffman::ExpandRowsPairKernel(")
        assert pair_lds == 4096 and pair_regs <= 72
        _, route_bf16_regs, route_bf16_lds = shape("native_route::RouteRows<true>(")
        assert route_bf16_lds == 0 and route_bf16_regs <= 72
        if W16 & 8:
            q2n_c, q2n_v, q2n_lds = shape("draft_q2::FusedQ2ScreenTopKChunkKernel<true>(")
            q2w_c, q2w_v, q2w_lds = shape("draft_q2::FusedQ2ScreenTopKChunkKernel<false>(")
            _, rsn_v, rsn_lds = shape("draft_q2::RescoreTopK32NativeKernel(")
            assert q2n_lds == 8192 and q2w_lds == 8192 and rsn_lds == 4096
            assert q2n_v <= 96 and q2w_v <= 96 and rsn_v <= 128
            assert q2n_c.count("v_wmma_f32_16x16x16_bf16") == 8 and q2w_c.count("v_wmma_f32_16x16x16_bf16") == 8
            print(f"TEST OK Wave 16 Q2 Screen Narrow={q2n_v}/Wide={q2w_v} VGPR (8192B), NativeRescore={rsn_v} VGPR (4096B)")
        if W16 & 32:
            _, sw_v, sw_lds = shape("draft_q4::Q4BlockSwiGLUKernel<1, unsigned short>(")
            assert sw_v <= 176 and sw_lds == 32768
        if W16 & 64:
            _, bsb_v, bsb_lds = shape("BlockAttnSplitBf16Kernel(")
            _, bmb_v, bmb_lds = shape("BlockAttnMergeBf16Kernel(")
            assert bsb_v <= 52 and bsb_lds == 8192 and bmb_v <= 24 and bmb_lds == 0
        if W16 & 128:
            _, bas_v, bas_lds = shape("BlockAttnSplitKernel(")
            _, bam_v, bam_lds = shape("BlockAttnMergeKernel(")
            assert bas_v <= 52 and bas_lds == 8192 and bam_v <= 24 and bam_lds == 0
            _, sp4_v, sp4_lds = shape("draft_q4::Q4BlockSplitKernel<4, unsigned short>(")
            _, sp8_v, sp8_lds = shape("draft_q4::Q4BlockSplitKernel<8, unsigned short>(")
            _, sr_v, sr_lds = shape("draft_q4::Q4SplitReduceKernel<unsigned short>(")
            assert sp4_v <= 176 and sp4_lds == 16384 and sp8_v <= 176 and sp8_lds == 32768 and sr_v <= 24 and sr_lds == 0
            print(f"TEST OK Wave 16 Split-K Attn={bas_v}/{bam_v} VGPR, 40-CU SplitK W4={sp4_v}/W8={sp8_v}/Red={sr_v} VGPR")
        print("TEST OK split top-k, Wave 16 fused prefill & drafter kernels, ragged position loads")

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
                    if W9 == W10 == 255:
                        assert code.count("global_load_b128") == (36 if W11 & 32 else 52), symbol
                if bit == 16:
                    assert "global_load_b128" in code, symbol
    # W8 gates ragged instantiation. The C1 kernel is always emitted.
    if W16 & 1:
        for scan, size, shift in (("IndexRuns", 4160 if W18 & 1 else 4096, "false"),
                                  ("IndexPairs", 8320 if W18 & 1 else 8192, "false"),
                                  ("DraftPairs", 2080 if W18 & 1 else 2048, "true")):
            if scan == "IndexRuns" and not w8 & 32:
                continue
            part = f"index_scores_f16<6, crucible::nemochonk::gpu::{scan}, {shift}>"
            code, used, lds = shape(part)
            assert lds == size and used <= 64 and code.count("s_barrier") == 1, (scan, used, lds)
            assert len(re.findall(r"dot2acc_f32_f16", code)) == 32 and "v_mad_i64_i32" not in code, scan
            print(f"TEST OK {scan} fdot2 next_free_vgpr={used}, {lds} B LDS, 32 dot2acc_f32_f16")
    else:
        for scan, size, limit in (("IndexRuns", 8192 if W14 & 64 else 8256, 73),
                                  ("IndexPairs", 16384 if W14 & 64 else 16512, 169 if W14 & 64 else 193)):
            if scan == "IndexRuns" and not w8 & 32:
                continue
            part = f"gpu::{scan}, false>"
            [(code, lds)] = matching(part)
            assert lds == (size if W12 & 1 else 0), (scan, lds)
            assert code.count("buffer_load_b128") == 2 and "v_mad_i64_i32" in code, scan
            if W12 & 1:
                [used] = [int(meta["next_free_vgpr"]) for name, (_, _, meta) in zip(names, found) if part in name]
                assert used <= limit and code.count("s_barrier") == 1, (scan, used)
                assert code.count("ds_load_b128") >= 16, scan
                assert code.count("v_cvt_i32_f32") == 32 and code.count("v_mad_i64_i32") == 64, scan
                # LDS can raise the allocation directive above the last register operand.
                regs = [int(x) for x in re.findall(r"\bv(\d+)\b", code)]
                regs += [int(x) for x in re.findall(r"\bv\[\d+:(\d+)\]", code)]
                last = max(regs)
                assert last < used and last < (73 if scan == "IndexRuns" else 69)
                print(f"TEST OK {scan} next_free_vgpr={used}, last v{last}, {lds} B LDS, one barrier, shared key conversion")
            elif (w7, w8, W9, W10) == (239, 255, 255, 255):
                assert code.count("v_cvt_i32_f32") == (144 if W11 & 4 else 160), scan
                assert code.count("v_mad_i64_i32") == 128, scan
    if W11 & 64:
        queues = [(name, code, meta) for name, (_, code, meta) in zip(names, found)
                  if "dsa_detail::mqa<" in name and "gpu::AttentionQueue>" in name]
        assert len(queues) == 2, "missing C1 or batched attention queue"
        assert sum("DsaBatch" in name for name, _, _ in queues) == 1
        for name, code, meta in queues:
            assert int(meta["group_segment_fixed_size"]) == 17440
            assert int(meta["next_free_vgpr"]) <= (96 if W16 & 4 else 97)
            if W12 & 64 and "DsaBatch" in name:
                check_queue_paths(code, 32 if W16 & 4 else 64)
                print("TEST OK C1 short and flat grids each reach 6 barrier sites, 3 shared and 3 exclusive")
            else:
                assert code.count("s_barrier") == 6
        print("TEST OK C1 and batched attention route queues share the original LDS and VGPR budget")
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
    print(f"TEST OK panel, gather, expert and decode shapes for masks {w7}/{w8}/{W9}/{W10}/{W11}/{W12}/{W13}/{W14}/{W15}/{W16}")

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
