#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Inside the rootless ROCm compiler container only. No driver, model, network or GPU execution.
# Usage: tests/offline_fedora.sh host | host-all | isa | compile | network | hybrid | c1 | c1-wave9 | c4-wave9 | c1-wave10 | c4-wave10 | c1-wave11 | c4-wave11 | c1-wave12 | c4-wave12 | c1-wave13 | c4-wave13 | c1-wave14 | c4-wave14 | c1-wave15 | c4-wave15 | c1-wave16 | c4-wave16 | scales | encode | head | kernels [TEST ...]
set -euo pipefail
if [[ ! -f /run/.containerenv || -e /dev/kfd || -e /dev/dri ]]; then
  echo "Use a Podman compiler container without GPU devices" >&2
  exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export NEMOCHONK_WAVE7=${NEMOCHONK_WAVE7-239}
[[ $NEMOCHONK_WAVE7 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE7 <= 255 )) || exit 2
export NEMOCHONK_WAVE8=${NEMOCHONK_WAVE8-255}
[[ $NEMOCHONK_WAVE8 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE8 <= 255 )) || exit 2
export NEMOCHONK_WAVE9=${NEMOCHONK_WAVE9-255}
[[ $NEMOCHONK_WAVE9 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE9 <= 255 )) || exit 2
export NEMOCHONK_WAVE10=${NEMOCHONK_WAVE10-255}
[[ $NEMOCHONK_WAVE10 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE10 <= 255 )) || exit 2
export NEMOCHONK_WAVE11=${NEMOCHONK_WAVE11-255}
[[ $NEMOCHONK_WAVE11 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE11 <= 255 )) || exit 2
export NEMOCHONK_WAVE12=${NEMOCHONK_WAVE12-255}
[[ $NEMOCHONK_WAVE12 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE12 <= 255 )) || exit 2
export NEMOCHONK_WAVE13=${NEMOCHONK_WAVE13-255}
[[ $NEMOCHONK_WAVE13 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE13 <= 255 )) || exit 2
export NEMOCHONK_WAVE14=${NEMOCHONK_WAVE14-255}
[[ $NEMOCHONK_WAVE14 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE14 <= 255 )) || exit 2
export NEMOCHONK_WAVE15=${NEMOCHONK_WAVE15-255}
[[ $NEMOCHONK_WAVE15 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE15 <= 255 )) || exit 2
export NEMOCHONK_WAVE16=${NEMOCHONK_WAVE16-255}
[[ $NEMOCHONK_WAVE16 =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] && (( NEMOCHONK_WAVE16 <= 255 )) || exit 2
export build=${BUILD_DIR:-/work} tests=$root/tests crucible=$root/crucible
export ROCM_PATH=${ASTRA_ROCM_PATH:-/opt/rocm/core-10.2} JOBS=${JOBS:-2}
[[ $JOBS =~ ^[1-4]$ ]] || exit 2
export LLVM=$ROCM_PATH/lib/llvm PYTHONDONTWRITEBYTECODE=1 HIPEMU_WORKERS=${WORKERS:-2}
export PATH="$ROCM_PATH/bin:$LLVM/bin:$PATH"
mkdir -p "$build"
configure() {
  cmake -S "$crucible" -B "$build/cmake" -G Ninja -DGPU_ARCH=gfx1151 -DROCM_PATH="$ROCM_PATH" -DHIPCC="$ROCM_PATH/bin/hipcc" \
    -DQWEN4_MODEL_TARGET=OFF -DCRUCIBLE_EMBED_RPATH=OFF -DNEMOCHONK_PREFILL_16K=ON -DNEMOCHONK_WAVE7="$NEMOCHONK_WAVE7" -DNEMOCHONK_WAVE8="$NEMOCHONK_WAVE8" -DNEMOCHONK_WAVE9="$NEMOCHONK_WAVE9" -DNEMOCHONK_WAVE10="$NEMOCHONK_WAVE10" -DNEMOCHONK_WAVE11="$NEMOCHONK_WAVE11" -DNEMOCHONK_WAVE12="$NEMOCHONK_WAVE12" -DNEMOCHONK_WAVE13="$NEMOCHONK_WAVE13" -DNEMOCHONK_WAVE14="$NEMOCHONK_WAVE14" -DNEMOCHONK_WAVE15="$NEMOCHONK_WAVE15" -DNEMOCHONK_WAVE16="$NEMOCHONK_WAVE16"
}
gfx1151() {
  "$LLVM/bin/clang++" -x hip --cuda-device-only --offload-arch=gfx1151 --no-gpu-bundle-output \
    -std=c++20 -O3 -fPIC -S -mcode-object-version=6 --rocm-path="$ROCM_PATH" --hip-path="$ROCM_PATH" \
    --rocm-device-lib-path="$LLVM/amdgcn/bitcode" -D__HIP_PLATFORM_AMD__ -DMODULAR_BUILD=1 \
    -DNEMOCHONK_PREFILL_16K=1 -DNEMOCHONK_WAVE7="$NEMOCHONK_WAVE7" -DNEMOCHONK_WAVE8="$NEMOCHONK_WAVE8" -DNEMOCHONK_WAVE9="$NEMOCHONK_WAVE9" -DNEMOCHONK_WAVE10="$NEMOCHONK_WAVE10" -DNEMOCHONK_WAVE11="$NEMOCHONK_WAVE11" -DNEMOCHONK_WAVE12="$NEMOCHONK_WAVE12" -DNEMOCHONK_WAVE13="$NEMOCHONK_WAVE13" -DNEMOCHONK_WAVE14="$NEMOCHONK_WAVE14" -DNEMOCHONK_WAVE15="$NEMOCHONK_WAVE15" -DNEMOCHONK_WAVE16="$NEMOCHONK_WAVE16" -include hip/hip_runtime.h -o "$2" "$1"
}
case ${1:-} in
  host|host-all)
    configure
    mapfile -t units < <(ninja -C "$build/cmake" -t targets all |
      sed -n 's/^\(nemochonk_[a-z0-9_]*_test\): CXX_EXECUTABLE.*/\1/p')
    filter='^nemochonk_'
    if [[ $1 == host-all ]]; then
      # Build only registered host tests and their host ABI fixtures. The
      # lookup-stats registration runs the existing session executable.
      filter='.*'
      mapfile -t units < <(ctest --test-dir "$build/cmake" --show-only=json-v1 |
        python3 -c 'import json,sys
for test in json.load(sys.stdin)["tests"]:
    if test["name"] != "nemochonk_lookup_stats_test": print(test["name"])')
      (( ${#units[@]} > 0 ))
      units+=(crucible_plugin_{deepseekv41,glm5next,inkling2,muse_glimmer,nemochonk}_host)
    fi
    (( ${#units[@]} > 0 ))
    ninja -C "$build/cmake" -j "$JOBS" "${units[@]}"
    export NEMOCHONK_PARITY_RECORD="$tests/deps/parity/nemochonk_parity.bin.gz"
    ctest --test-dir "$build/cmake" -R "$filter" \
      --no-tests=error -j "$JOBS" --timeout "${CTEST_TIMEOUT:-120}" --output-on-failure | tee "$build/host.log"
    if grep -Eq 'Skipped|Not Run' "$build/host.log"; then exit 1; fi
    if [[ -n ${DFLASH_CHECK_DIR:-} ]]; then
      "$build/cmake/nemochonk_dflash2_test" "$DFLASH_CHECK_DIR"
    fi
    ;;
  isa)
    gfx1151 "$crucible/engine/ffi/nemochonk_backend.cc" "$build/plugin.s"
    gfx1151 "$crucible/engine/model/nemochonk/dflash2_kernels.hip" "$build/drafter.s"
    python3 "$tests/isa/check.py" "$build/plugin.s" "$build/drafter.s"
    ;;
  compile)
    configure
    ninja -C "$build/cmake" -j "$JOBS" crucible_plugin_nemochonk nemochonk_gpu_tests \
      nemochonk_dflash2_gpu nemochonk_native_model_gpu nemochonk_kld_long_gpu nemochonk_rollback_gpu
    ;;
  network|hybrid|c1|c1-wave9|c4-wave9|c1-wave10|c4-wave10|c1-wave11|c4-wave11|c1-wave12|c4-wave12|c1-wave13|c4-wave13|c1-wave14|c4-wave14|c1-wave15|c4-wave15|c1-wave16|c4-wave16)
    # A generated short pattern and synthetic weights. Run only the host
    # reference and translated kernels. Never load the device plugin.
    source "$tests/emu/build.sh"
    short=$build/short
    python3 "$crucible/tests/nemochonk/short_model.py" "$crucible" "$short"
    if [[ -n ${REFERENCE_DIR:-} ]]; then
      model=$REFERENCE_DIR
      test -s "$model/reference.bin"
    else
      model=$(mktemp -d "$build/synthetic.XXXXXXXX")/model
      (cd "$short" && "$LLVM/bin/clang++" -std=c++20 -O2 -pthread -DNEMOCHONK_PREFILL_16K=1 -DNEMOCHONK_WAVE7="$NEMOCHONK_WAVE7" -DNEMOCHONK_WAVE8="$NEMOCHONK_WAVE8" -DNEMOCHONK_WAVE9="$NEMOCHONK_WAVE9" -DNEMOCHONK_WAVE10="$NEMOCHONK_WAVE10" -DNEMOCHONK_WAVE11="$NEMOCHONK_WAVE11" -DNEMOCHONK_WAVE12="$NEMOCHONK_WAVE12" -DNEMOCHONK_WAVE13="$NEMOCHONK_WAVE13" -DNEMOCHONK_WAVE14="$NEMOCHONK_WAVE14" -DNEMOCHONK_WAVE15="$NEMOCHONK_WAVE15" -DNEMOCHONK_WAVE16="$NEMOCHONK_WAVE16" -iquote . -iquote "$crucible/include" \
        -iquote "$crucible" -o reference tests/nemochonk/native_model.cc)
      "$short/reference" reference "$model"
    fi
    python3 "$tests/emu/launch.py" "$short" "$build/short-emu" engine tests/nemochonk
    if [[ $1 == hybrid ]]; then
      emulated "$build/short-emu" hybrid_compare "$tests/emu/hybrid_compare.cc" -DNEMOCHONK_PREFILL_16K=1 \
        "$build/short-emu/engine/model/nemochonk/dflash2_kernels.hip"
      "$build/short-emu/hybrid_compare" "$model"
    elif [[ $1 != network ]]; then
      tree=$build/short-emu
      mode=c1
      flag=NEMOCHONK_WAVE8
      control=253
      if [[ $1 == c1-wave16 || $1 == c4-wave16 ]]; then
        flag=NEMOCHONK_WAVE16
        control=0
        mode=${1%-wave16}
      elif [[ $1 == c1-wave15 || $1 == c4-wave15 ]]; then
        flag=NEMOCHONK_WAVE15
        control=0
        mode=${1%-wave15}
      elif [[ $1 == c1-wave14 || $1 == c4-wave14 ]]; then
        flag=NEMOCHONK_WAVE14
        control=0
        mode=${1%-wave14}
      elif [[ $1 == c1-wave13 || $1 == c4-wave13 ]]; then
        flag=NEMOCHONK_WAVE13
        control=0
        mode=${1%-wave13}
      elif [[ $1 == c1-wave12 || $1 == c4-wave12 ]]; then
        flag=NEMOCHONK_WAVE12
        control=0
        mode=${1%-wave12}
      elif [[ $1 == c1-wave11 || $1 == c4-wave11 ]]; then
        flag=NEMOCHONK_WAVE11
        control=0
        if [[ $1 == c4-wave11 ]]; then
          mode=c4
          control=1  # Hold the per-slot policy fixed.
        fi
      elif [[ $1 == c1-wave10 || $1 == c4-wave10 ]]; then
        flag=NEMOCHONK_WAVE10
        control=0
        if [[ $1 == c4-wave10 ]]; then
          mode=c4
          control=1  # Hold the lead policy fixed.
        fi
      elif [[ $1 == c1-wave9 ]]; then
        flag=NEMOCHONK_WAVE9
        control=0
      elif [[ $1 == c4-wave9 ]]; then
        mode=c4
        flag=NEMOCHONK_WAVE9
        control=1
      fi
      for mask in 255 "$control"; do
        (
          export "$flag=$mask"
          emulated "$tree" "$mode-$mask" "$tests/emu/${mode}_compare.cc" -DNEMOCHONK_PREFILL_16K=1 \
            "$tree/engine/model/nemochonk/dflash2_kernels.hip"
        )
      done
      for mask in 255 "$control"; do
        "$tree/$mode-$mask" "$model" "$tree/$mode-$mask.bin"
      done
      python3 -c 'import filecmp,sys; sys.exit(not filecmp.cmp(*sys.argv[1:],shallow=False))' \
        "$tree/$mode-255.bin" "$tree/$mode-$control.bin"
      echo "PASS ${mode^^} $flag 255 vs $control proposals and full target logits bit-identical"
    else
      emulated "$build/short-emu" native_model "$build/short-emu/tests/nemochonk/native_model.cc" -DNEMOCHONK_PREFILL_16K=1 \
        "$build/short-emu/engine/model/nemochonk/dflash2_kernels.hip"
      "$build/short-emu/native_model" check "$model"
    fi
    ;;
  head)
    "$LLVM/bin/clang++" -std=c++20 -O3 -pthread -iquote "$crucible" -iquote "$crucible/include" \
      "$tests/emu/head_load.cc" -o "$build/head_load"
    "$build/head_load"
    ;;
  encode)
    "$LLVM/bin/clang++" -std=c++20 -O3 -pthread -DNEMOCHONK_WAVE13="$NEMOCHONK_WAVE13" -DNEMOCHONK_WAVE14="$NEMOCHONK_WAVE14" -DNEMOCHONK_WAVE15="$NEMOCHONK_WAVE15" -DNEMOCHONK_WAVE16="$NEMOCHONK_WAVE16" \
      -iquote "$crucible" -iquote "$crucible/include" "$tests/emu/strand_load.cc" -o "$build/strand_load"
    "$build/strand_load"
    ;;
  scales)
    "$LLVM/bin/clang++" -std=c++20 -O3 -pthread -iquote "$crucible" -iquote "$crucible/include" \
      "$tests/emu/staged_scales.cc" -o "$build/staged_scales"
    (cd "$build" && ./staged_scales)
    ;;
  kernels)
    shift
    source "$tests/emu/build.sh"
    python3 "$tests/emu/launch.py" "$crucible" "$build/emu" engine tests/nemochonk
    cp "$tests/weights_test.hip" "$build/emu/tests/nemochonk/"
    if (( !$# )); then
      set -- vision_arena weights_test test_native_decode test_native_fused test_native_head test_native_select \
        test_native_experts test_native_wide test_native_scan test_native_tile test_native_gather \
        test_ops test_dflash2_gpu test_huffman test_linear kernel_mx8 test_gdp test_dsa
    fi
    for name; do
      [[ $name =~ ^[a-z0-9_]+$ ]]
      if [[ $name == vision_arena ]]; then
        emulated "$build/emu" "$name" "$tests/emu/vision_arena.cc" -DNEMOCHONK_PREFILL_16K=1
      else
        compile_kernel_test "$name"
      fi
    done
    # Finish compilation before timing or executing any CPU translation.
    for name; do
      case $name in
        weights_test) "$build/emu/$name" "$tests/deps/weights/sample.safetensors" ;;
        test_native_tile) "$build/emu/$name" --activated ;;
        test_native_wide|test_native_scan|test_native_gather) "$build/emu/$name" --tails ;;
        test_native_experts) "$build/emu/$name" 1 ;;
        *) "$build/emu/$name" ;;
      esac
      echo "PASS translated HIP $name"
    done
    ;;
  *) sed -n '3,4p' "$0" >&2; exit 2 ;;
esac
