#!/bin/bash
# The complete offline test suite, on macOS. It needs no network, no GPU and no model, and it builds in tests/build.
# usage: tests/run.sh [STAGE ...]        default: all stages, in this order
#   delivery    the Dockerfile, the build script and the documents
#   structure   upstream's rules for the source tree
#   host        the engine's host tests, and the scalar reference against recorded PyTorch results
#   kernels     the GPU kernels, executed on the CPU (tests/emu), against the scalar reference
#   network     a short network through the whole engine (tests/emu) against the scalar reference
#   isa         the whole plugin compiled for gfx1151 with the ROCm 10.2 headers, and the rules of the container build
#   server      the Rust server: unit and contract tests, then the real binary with bench.py
# environment: LLVM (default: Homebrew's), JOBS (compilers at a time, default 3), WORKERS (emulator processes, default 8)
# A test that is skipped, ignored or filtered out is a failure.
set -uo pipefail
all="delivery structure host kernels network isa server"
for stage in "$@"; do [[ " $all " = *" $stage "* ]] || { sed -n 2,12p "$0"; exit 2; }; done

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export build=$root/tests/build LLVM=${LLVM:-/opt/homebrew/opt/llvm} JOBS=${JOBS:-3}
export HIPEMU_WORKERS=${WORKERS:-8} PYTHONDONTWRITEBYTECODE=1
TMPDIR=$(cd "${TMPDIR:-/tmp}" && pwd -P) && export TMPDIR  # The engine follows no link, and /var is one on macOS.

# iCloud can move the files of ~/Documents off the disk at any time. So the suite works on a copy, in a folder that
# iCloud ignores. The first copy_sources only lists what is new. To read many files at once is much faster when they
# are offloaded.
mkdir -p "$build/logs" "$build/src"
xattr -w 'com.apple.fileprovider.ignore#P' 1 "$build"
copy_sources() {
  rsync -a --delete --exclude /tests/build "$@" "$root"/{crucible,tests,docs,Dockerfile,.containerignore,SHA256SUMS} "$root"/*.{md,sh} "$build/src/"
}
copy_sources -n --out-format=%n | (cd "$root" && tr '\n' '\0' | xargs -0 -n 4 -P 48 cat > /dev/null 2>&1)
copy_sources || exit 1
export crucible=$build/src/crucible tests=$build/src/tests

delivery() {
  python3 "$tests/check_delivery.py"
}

structure() {
  cd "$crucible"
  python3 -m unittest tests.test_{layering,layout_symbols,model_geometry,maintainability_ratchet,layer_loops,near_copies,no_copies} \
    tests.test_{quoted_includes,switch_lists,switch_ratchet,switch_registry,dead_kernels,format_seam,hip_schedule_flags,nemochonk_trunk_tools}
}

build_host() {  # PATTERN: build the targets that match. HIPCC only checks the sources: see isa.
  cmake -S "$crucible" -B "$build/host" -DCMAKE_BUILD_TYPE=Release -DGPU_ARCH=gfx1151 -DNEMOCHONK_PREFILL_16K=ON \
    -DROCM_PATH="$build/core-10.2" -DHIPCC="$tests/isa/hipcc" -DCMAKE_PROJECT_INCLUDE="$tests/compat/macos.cmake"
  cmake --build "$build/host" -j "$JOBS" --target $(cmake --build "$build/host" --target help | grep -oE "\b($1)\$")
}

host() {
  # nemochonk_parity_test needs PyTorch. Its driver reads a recording of the same input and results instead.
  build_host 'nemochonk_[a-z0-9_]+_test'
  ctest --test-dir "$build/host" -R '^nemochonk_' -E nemochonk_parity_test -j "$JOBS" --timeout 7200 --output-on-failure
  gunzip -c "$tests/deps/parity/nemochonk_parity.bin.gz" | "$build/host/nemochonk_parity_test"
  echo "TEST OK PyTorch recording"
}

source "$tests/emu/build.sh"

kernels() {
  local names="test_native_decode test_native_fused test_native_head test_native_select test_huffman test_linear kernel_mx8 test_gdp test_dsa test_ops test_dflash2_gpu"
  python3 "$tests/emu/launch.py" "$crucible" "$build/emu" engine tests/nemochonk
  cp "$tests/weights_test.hip" "$build/emu/tests/nemochonk/"
  printf '%s\n' $names test_native_experts weights_test | xargs -P "$JOBS" -I NAME bash -ec 'compile_kernel_test NAME'
  for name in $names; do
    echo "== $name"
    "$build/emu/$name"
    echo "TEST OK $name"
  done
  "$build/emu/weights_test" "$tests/deps/weights/sample.safetensors"
  echo "TEST OK weights_test"
  "$build/emu/test_native_experts" 1  # The kernels of a long pass, on few routes. The GPU test has the long passes.
  echo "TEST OK test_native_experts"
}

network() {
  local short=$build/short
  python3 "$crucible/tests/nemochonk/short_model.py" "$crucible" "$short"
  rm -rf "$short/model"  # The reference makes its folder.
  (cd "$short" && "$LLVM/bin/clang++" -std=c++20 -O2 -w -include "$tests/compat/compat.h" -isystem "$tests/compat/macos" -iquote . \
    -o reference tests/nemochonk/native_model.cc)
  "$short/reference" reference "$short/model"
  python3 "$tests/emu/launch.py" "$short" "$build/short-emu" engine tests/nemochonk
  emulated "$build/short-emu" native_model "$build/short-emu/tests/nemochonk/native_model.cc" \
    "$build/short-emu/engine/model/nemochonk/dflash2_kernels.hip"
  "$build/short-emu/native_model" check "$short/model"
  echo "TEST OK short network"
}

gfx1151() {  # SOURCE OUTPUT: compile the GPU code of a source to assembly
  local rocm=$build/core-10.2
  "$LLVM/bin/clang++" -x hip --cuda-device-only --offload-arch=gfx1151 --no-gpu-bundle-output -std=c++20 -O3 -w -S -mcode-object-version=6 \
    --rocm-path="$rocm" --hip-path="$rocm" --hip-version=10.2.0 --rocm-device-lib-path="$rocm/lib/llvm/amdgcn/bitcode" \
    -D__HIP_PLATFORM_AMD__ -DMODULAR_BUILD=1 -DNEMOCHONK_PREFILL_16K=1 -DNEMOCHONK_WAVE16="${NEMOCHONK_WAVE16:-255}" -DNEMOCHONK_WAVE17="${NEMOCHONK_WAVE17:-255}" -DNEMOCHONK_WAVE18="${NEMOCHONK_WAVE18:-255}" -isystem "$rocm/include" -isystem "$tests/compat/macos" \
    -include "$tests/compat/compat.h" -include hip/hip_runtime.h -include "$tests/isa/prelude.h" \
    -o "$2" "$1"
}

isa() {
  tar -xzf "$tests/deps/rocm.tar.gz" -C "$build"
  gfx1151 "$crucible/engine/model/nemochonk/dflash2_kernels.hip" "$build/drafter.s" & local drafter=$!
  gfx1151 "$crucible/engine/ffi/nemochonk_backend.cc" "$build/plugin.s"
  wait $drafter
  python3 "$tests/isa/check.py" "$build/plugin.s" "$build/drafter.s"
  # The targets of the Dockerfile, with isa/hipcc as the compiler.
  rm -rf "$build/host/hip_objs" "$build/host/bin"
  build_host "$(grep 'ninja -C' "$build/src/Dockerfile" | grep -oE '\b(crucible_plugin_nemochonk|nemochonk_[a-z0-9_]+)' | paste -sd '|' -)"
}

server() {
  local short
  short=$(mktemp -d /private/tmp/nano.XXXXXX)  # The path of a Unix socket has at most 104 bytes.
  trap "rm -rf '$short'" EXIT  # The variable is gone at the exit.
  chgrp "$(id -gn)" "$short"
  build_host 'nemochonk_(mock|scripted)_plugin'
  python3 "$tests/checkpoint.py" "$short/model"
  python3 "$tests/compat/rust_macos.py" "$crucible" "$build/rust"
  mkdir -p "$build/cargo" "$build/rust-lib"
  tar -xzf "$tests/deps/cargo.tar.gz" -C "$build/cargo"
  ln -sfn "$(xcrun --show-sdk-path)/usr/lib/libc++.tbd" "$build/rust-lib/libstdc++.tbd"
  export CARGO_HOME=$build/cargo CARGO_TARGET_DIR=$build/rust-target CARGO_BUILD_JOBS=$JOBS CARGO_INCREMENTAL=0
  # Without optimization, two tests need more than the 2 MiB stack of a test thread on arm64, and the time limits of two
  # others are close. The debug assertions stay on.
  export CARGO_PROFILE_DEV_OPT_LEVEL=1 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
  export CC=$tests/compat/cxx CXX=$tests/compat/cxx CFLAGS=-I/opt/homebrew/include
  export RUSTFLAGS="-L native=$build/rust-lib -L native=/opt/homebrew/lib"
  export NEMOCHONK_CHECKPOINT=$short/model NEMOCHONK_MOCK_PLUGIN=$build/host/libnemochonk_mock_plugin.dylib
  (cd "$build/rust/rust" && TMPDIR=$short cargo test --locked --offline --no-fail-fast -p crucible-server -p crucible-chat -- --include-ignored)
  python3 "$tests/live/test_bench.py" "$build/rust-target/debug/crucible" "$build/host/libnemochonk_scripted_plugin.dylib"
  echo "TEST OK bench.py"
}

main() {
  local total=0 failed=0 stage log start status count
  for stage in "$@"; do
    log=$build/logs/$stage.log start=$SECONDS
    (set -e; "$stage") > "$log" 2>&1
    status=$?
    grep -nE '\*\*\*Skipped|skipped=|[1-9][0-9]* (ignored|filtered out)' "$log" && status=1
    count=$(awk '/^test result: ok\. /{n+=$4} /^Ran [0-9]+ tests? in/{n+=$2} /^100% tests passed.* out of/{n+=$NF}
      /^TEST OK /{n++} END{print n+0}' "$log")
    [ "$count" -gt 0 ] || status=1
    total=$((total + count))
    printf '%s %-10s %5d tests %6d s   %s\n' "$([ $status = 0 ] && echo PASS || echo FAIL)" "$stage" "$count" \
      $((SECONDS - start)) "tests/build/logs/$stage.log"
    [ $status = 0 ] || { failed=1; tail -25 "$log"; }
  done
  [ $failed = 0 ] && echo "ALL PASS: $total tests, 0 skipped" || echo FAILED
  exit $failed
}

main ${*:-$all}
