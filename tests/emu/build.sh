# SPDX-License-Identifier: Apache-2.0
# Shared by the macOS and Linux CPU-only runners.
emulated() {  # TREE NAME SOURCE [FLAG...]: compile a HIP source for the CPU
  local tree=$1 name=$2 source=$3
  shift 3
  "$LLVM/bin/clang++" -x c++ -std=c++20 -O2 -g1 -w -ffp-contract=off -fno-strict-aliasing -DNEMOCHONK_WAVE7="${NEMOCHONK_WAVE7:-239}" -DNEMOCHONK_WAVE8="${NEMOCHONK_WAVE8:-255}" -DNEMOCHONK_WAVE9="${NEMOCHONK_WAVE9:-255}" -DNEMOCHONK_WAVE10="${NEMOCHONK_WAVE10:-255}" -DNEMOCHONK_WAVE11="${NEMOCHONK_WAVE11:-255}" -DNEMOCHONK_WAVE12="${NEMOCHONK_WAVE12:-255}" -DNEMOCHONK_WAVE13="${NEMOCHONK_WAVE13:-255}" -DNEMOCHONK_WAVE14="${NEMOCHONK_WAVE14:-255}" -DNEMOCHONK_WAVE15="${NEMOCHONK_WAVE15:-255}" -DNEMOCHONK_WAVE16="${NEMOCHONK_WAVE16:-255}" -DNEMOCHONK_WAVE17="${NEMOCHONK_WAVE17:-255}" -DNEMOCHONK_WAVE18="${NEMOCHONK_WAVE18:-255}" -D__HIPCC__ -D__HIP__ -D__HIP_DEVICE_COMPILE__ \
    -include "$tests/compat/compat.h" -isystem "$tests/compat" -isystem "$tests/emu/include" -include hip/hip_runtime.h \
    -iquote "$tree" -iquote "$tree/include" -iquote "$crucible/include" -iquote "$crucible" -o "$tree/$name" "$source" "$@"
  echo "compiled $name"
}
export -f emulated

compile_kernel_test() {  # NAME: test_linear, test_gdp, test_dsa and test_dflash2_gpu call a second source file
  local extra=${1#test_}
  extra=$build/emu/engine/model/nemochonk/${extra/%_gpu/_kernels}.hip
  [ -f "$extra" ] || extra=
  emulated "$build/emu" "$1" "$build/emu/tests/nemochonk/$1.hip" ${extra:+"$extra"}
}
export -f compile_kernel_test
