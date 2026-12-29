#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# For trusted build products only. Resolve relocations in a device-free test
# container after checking every static ELF and AMDGPU record.
set -euo pipefail
if [[ ! -f /run/.containerenv || -e /dev/kfd || -e /dev/dri ]]; then
  echo "Use a Podman compiler container without GPU devices" >&2
  exit 2
fi
build=${1:-/build}
python3 -B "$(dirname "$0")/linked.py" "$build"
files=("$build/lib/libcrucible_nemochonk.so" "$build/bin/nemochonk_native_model" "$build"/bin/nemochonk_*_gpu)
(( ${#files[@]} == 30 ))
for elf in "${files[@]}"; do
  report=$(LC_ALL=C ldd -r "$elf" 2>&1) || { echo "$elf $report" >&2; exit 1; }
  if grep -Eq 'not found|undefined symbol|relocation error' <<<"$report"; then
    echo "$elf $report" >&2
    exit 1
  fi
done
sha256sum "${files[0]}"
echo "Verified dynamic linkage of all ${#files[@]} ELF files"
