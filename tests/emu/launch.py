#!/usr/bin/env python3
"""Copy HIP sources and turn `kernel<<<grid, threads>>>(args)` into a call of the CPU emulator.

Only the launches, the unroll hints and the inline assembly change. The kernel bodies are compiled as written.
usage: launch.py SOURCE_ROOT OUTPUT_ROOT DIR_OR_FILE...
"""
import pathlib
import re
import sys

PAIRS = {")": "(", "]": "[", "}": "{"}


def close(text, i):
    """Index after the bracket group that opens at text[i]."""
    depth = 0
    while True:
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if not depth:
                return i + 1
        i += 1


def name_start(text, end):
    """Start of the kernel name that ends before the launch at text[end]."""
    i = end
    while text[i - 1].isspace():
        i -= 1
    if text[i - 1] == ">":
        depth = 0
        while True:
            i -= 1
            if text[i] in PAIRS:  # Skip a group: it can hold a comparison.
                inner = 1
                while inner:
                    i -= 1
                    inner += (text[i] in PAIRS) - (text[i] in "([{")
            elif text[i] == ">" and text[i - 1] != "-":
                depth += 1
            elif text[i] == "<":
                depth -= 1
                if not depth:
                    break
    while re.match(r"[\w:]", text[i - 1]):
        i -= 1
    return i


def assembly(text):
    """Replace each inline assembly statement."""
    out, done = [], 0
    for match in re.finditer(r"\basm\b\s*(?:volatile\b\s*)?(?=\()", text):
        if "//" in text[text.rfind("\n", 0, match.start()) + 1 : match.start()]:
            continue
        end = close(text, match.end())
        body = text[match.end() + 1 : end - 1].strip()
        if body.startswith('""'):  # Only pins a value to a register.
            new = "((void)0)"
        elif body == '"v_wmma_f32_16x16x16_bf16 %0, %1, %2, 0" : "=&v"(d) : "v"(a), "v"(b)':
            new = "d = ::hipemu::WmmaBf16(a, b, decltype(d){})"
        elif found := re.match(r'"v_cndmask_b32_e64_dpp [^"]*row_xmask:(\d)', body):
            # Every lane is a source, so each one must take part in the exchange.
            new = f"{{ const auto peer = Peer<{found[1]}>(theirs); out = lanes >> ::hipemu::Lane() & 1 ? mine : peer; }}"
        elif found := re.match(r'"v_mad_i64_i32 [^"]*" : "\+v"\((.*)\) : "v"\((.*)\), "v"\((.*)\)$', body):
            new = f"{found[1]} += int64_t(int({found[2]})) * int({found[3]})"
        elif found := re.match(r'"v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:\[([01]),1\]" : "=v"\((\w+)\) : "v"\((\w+)\), "s"\((\w+)\)$', body):
            high = f"({found[3]} >> {16 * int(found[1])}) * ({found[4]} >> 16)"
            new = f"{found[2]} = {high} << 16 | ({found[3]} * {found[4]} & 0xffff)"
        elif found := re.match(r'"v_mad_u32_u16 %0, %1\.([lh]), (0x\w+), %2" : "=v"\((\w+)\) : "v"\((\w+)\), "v"\((\w+)\)$', body):
            new = f"{found[3]} = ({found[4]} >> {16 * (found[1] == 'h')} & 0xffff) * {found[2]} + {found[5]}"
        elif body.startswith('"v_and_b32_e32 %1, %2, %3\\n\\tv_bcnt_u32_b32 %0, %1, %0"'):
            new = "n += __builtin_popcount(both = x & plane)"
        elif body.startswith('"v_dot8_i32_iu4 %0, %1, %2, %0 neg_lo:[0,1,0]"'):  # Unsigned nibbles of x, signed ones of y.
            new = "for (int i = 0; i < 32; i += 4) n += int(x >> i & 15) * (int(y << (28 - i)) >> 28)"
        elif body.startswith('"s_waitcnt') or body.startswith('"buffer_gl0_inv'):
            new = "((void)0)"
        else:
            new = '::hipemu::Fail("inline assembly")'
        out += [text[done : match.start()], new]
        done = end
    return "".join(out) + text[done:]


def rewrite(text):
    out, done, at = [], 0, 0
    while (at := text.find("<<<", at)) >= 0:
        line = text.rfind("\n", 0, at) + 1
        if "//" in text[line:at]:  # A comment about the syntax.
            at += 3
            continue
        begin, i = name_start(text, at), at + 3
        while text[i : i + 3] != ">>>":
            i = close(text, i) if text[i] in "([{" else i + 1
        args = i + 3
        while text[args].isspace():
            args += 1
        end = close(text, args)
        rest = text[args + 1 : end]
        # All units of one GDP head must be able to publish keys while their peers wait.
        peers = ".WithPeers(ScanRing::kUnits)" if text[begin:at].startswith("ring_detail::ScanUnits<") else ""
        out += [text[done:begin], "::hipemu::Launch(HIPEMU_CONFIG(", text[at + 3 : i], ")", peers, ", "]
        if re.search(r"(^|,)\s*\{", rest):  # A braced argument has a type only in the call.
            out += ["[&] { ", text[begin:at], "(", rest, "; })"]
        else:
            out += ["HIPEMU_KERNEL(", text[begin:at], ")", "" if rest.strip() == ")" else ", ", rest]
        done = at = end
    text = assembly("".join(out) + text[done:])
    text = re.sub(r"^[ \t]*#pragma (clang loop )?unroll.*$", "", text, flags=re.M)
    # A builtin declared by its LLVM name.
    text = re.sub(r'(LoadIndexed\(__amdgpu_buffer_rsrc_t) *, *int *, *int *, *int *, *int\) __asm\([^)]*\);',
                  r"\1 r, int i, int, int, int) { return ::hipemu::LoadIndexed(r, i); }", text)
    text = re.sub(r'extern "C" __device__ float MulZero\(float, float\) __asm__\([^)]*\);',
                  "inline float MulZero(float a, float b) { return a == 0 || b == 0 ? 0.f : a * b; }", text)
    # A dynamic LDS array has no size in the source.
    return re.sub(r"extern __shared__(?: __attribute__\(\(aligned\(\d+\)\)\))? (\w+) (\w+)\[\];",
                  r"auto* const \2 = static_cast<\1*>(::hipemu::DynamicShared());", text)


def main(source, output, *paths):
    source, output = pathlib.Path(source), pathlib.Path(output)
    for path in paths:
        root = source / path
        for file in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if file.suffix not in {".h", ".hip", ".cuh", ".inl", ".cc", ".cpp"}:
                continue
            target = output / file.relative_to(source)
            text = rewrite(file.read_text())
            if not target.exists() or target.read_text() != text:  # Keep the build incremental.
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
