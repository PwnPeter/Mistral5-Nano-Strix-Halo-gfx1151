#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Copy the engine sources with a network of 9 sublayers in place of 72, for native_model.cc.

The short pattern has each kind of sublayer and each transition between two kinds of the full one. Its kernels, buffers
and schedule are the same. Each edit must match once: a change of the engine cannot make this test silently different.
usage: short_model.py CRUCIBLE_ROOT OUTPUT_ROOT
"""
import pathlib
import re
import shutil
import sys

PATTERN = "M-M*EMEM-"
VOCAB, DRAFT_HEAD = 16384, 8192
EXPERTS = 24  # In the checkpoint. The 512 router outputs of a layer share them.
MODEL = "engine/model/nemochonk/"

EDITS = {
    MODEL + "schema.h": [
        (r'"M-M-M\*[^"]*"', f'"{PATTERN}"'),
        (r"kVocab = 262144", f"kVocab = {VOCAB}"),
        (r"kGdp = 32, kDsa = 8, kMoe = 28",
         f"kGdp = {PATTERN.count('M')}, kDsa = {PATTERN.count('*')}, kMoe = {PATTERN.count('E')}"),
        (r"kResident = 59944695040ULL", "kResident = 8ULL << 30"),
        (r"for \(int i = 0; i < kExperts; \+\+i\)", f"for (int i = 0; i < {EXPERTS}; ++i)"),
    ],
    MODEL + "weights.h": [
        (r'std::to_string\(i\) \+ name', f"std::to_string(i%{EXPERTS}) + name"),
        (r"constexpr int batch=32;\n    static_assert\(kExperts%batch==0\);", f"constexpr int batch={EXPERTS};"),
        (r"for \(int i=0;i<kExperts;i\+=batch\)", "for (int i=0;i<batch;i+=batch)"),
    ],
    # The GPU scans keep FP32 between the convolution and the recurrence. The reference rounds to BF16 there, like PyTorch.
    # All modes of the engine share those scans, so this test compares with their definition.
    MODEL + "gdp.h": [(r"return round_bf16\(silu\(sum\)\);", "return silu(sum);")],
    # The checkpoint is synthetic.
    MODEL + "loader.h": [(r"(inline void ValidateParams\(std::string_view text\) \{)", r"\1\n  return;")],
    # These lines check the numbers of the full pattern.
    MODEL + "ablation.h": [(r"static_assert\(kNemoBlocks == 40\);[\s\S]*?\n\}\(\)\);\n", "")],
    MODEL + "router_bias.h": [(r"static_assert\(kRouterBiasFloats == 14336\);\n.*57344\);\n", "")],
    MODEL + "dflash2_geometry.h": [
        (r"(static_assert\(FirstSublayerOfBlock\(\d+\) == \d+\);\n)+", ""),
        (r"static_assert\(kNemoDFlashTlwu.IsValid\(\)\);\n.*IsValid\(\)\);\n", ""),
    ],
    MODEL + "gpu_forward.h": [(r"static_assert\(kUnifiedPageBytes == 411904\);", "")],
    MODEL + "forward.h": [
        (r" && kBank == 31653888", ""),
        (r"static_assert\(kDsa\*dsa_row_bytes\(false\) \+ dsa_row_bytes\(true\) == 6436\);", ""),
        (r"Screen\(\)->scales,16384,", f"Screen()->scales,{DRAFT_HEAD},"),
    ],
    MODEL + "kernels/head_screen.h": [(r"(#define NEMOCHONK_SCREEN_VOCAB) 262144", rf"\1 {VOCAB}")],
    # The draft weights only need valid codes here. The fit of their scales takes minutes on the CPU emulator.
    MODEL + "kernels/g32.h": [(r"(  if \(a\.bits == 4\)) (PackLowGroups<4><<<grid, 256>>>\(src, a, bad, extra\);)",
                               r"""#ifdef HIPEMU_SITE
\1 for (int i = 0; i < a.n * a.k; i += 8) {
    float peak = 0;
    for (int j = 0; j < 32; ++j) peak = fmaxf(peak, fabsf(format::Expand(src[(i & ~31) + j])));
    const uint16_t scale = a.scales[i / 32] = format::Bfloat(peak / 7);
    uint32_t word = 0;
    for (int j = 0; j < 8 && peak; ++j)
      word |= uint32_t(int(rintf(format::Expand(src[i + j]) / format::Expand(scale))) & 15) << (4 * j);
    reinterpret_cast<uint32_t*>(a.values)[(a.row_major ? i : LowOffset(i / a.k, i % a.k, a.k)) / 8] = word;
  }
#else
\1 \2
#endif""")],
    # The scalar projections of the reference: the same sums, on all cores.
    MODEL + "linear.h": [
        (r"#include <stdexcept>\n", "#include <stdexcept>\n#include <thread>\n#include <vector>\n"),
        (r"template <class Weight>\ninline void project", """inline void Parallel(size_t n, auto body) {
  const size_t count = std::max(1u, std::thread::hardware_concurrency()), step = (n / 16 + count) / count * 16;
  std::vector<std::thread> threads;
  for (size_t first = 0; first < n; first += step)
    threads.emplace_back([=] { for (size_t col = first; col < std::min(n, first + step); col += 16) body(col); });
  for (auto& thread : threads) thread.join();
}
template <class Weight>
inline void project"""),
        (r"  for \(size_t col = 0; col < size_t\(n\); col \+= 16\) \{([\s\S]*?)\n  \}\n\}\n\n\}  // namespace linear_detail",
         r"  Parallel(n, [&](size_t col) {\1\n  });\n}\n\n}  // namespace linear_detail"),
    ],
}


def main(source, output):
    source, output = pathlib.Path(source), pathlib.Path(output)
    for file in sorted((source / "engine").rglob("*")) + [source / "tests/nemochonk/native_model.cc"]:
        if file.suffix not in {".h", ".cc", ".hip", ".inl"}:
            continue
        name = file.relative_to(source).as_posix()
        text = file.read_text()
        for pattern, new in EDITS.get(name, []):
            text, count = re.subn(pattern, new, text)
            if count != 1:
                sys.exit(f"{name}: expected one match of {pattern!r}, found {count}")
        target = output / name
        if not target.exists() or target.read_text() != text:  # Keep the build incremental.
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
            shutil.copymode(file, target)


if __name__ == "__main__":
    main(*sys.argv[1:])
