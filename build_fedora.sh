#!/bin/bash
# Build the image on Fedora x86_64 with rootless Podman. It starts no server and stops nothing.
# usage: ./build_fedora.sh [--plan] [--tests] | --sums
#   --plan   checks the source and prints the commands, but runs none
#   --tests  also builds $TAG-tests with the device tests and the PPL gate
#   --sums   only writes SHA256SUMS, after an intended change of the source
# environment: TAG (default localhost/mistral5-nano-astra:wave10), BUILD_JOBS (default 4), NEMOCHONK_WAVE7 (239), NEMOCHONK_WAVE8 (255), NEMOCHONK_WAVE9 (255), NEMOCHONK_WAVE10 (255)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
TAG=${TAG:-localhost/mistral5-nano-astra:wave10}
mask=${NEMOCHONK_WAVE7-239}
if ! [[ "$mask" =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] || (( mask > 255 )); then
  echo "NEMOCHONK_WAVE7 must be a decimal integer in 0..255" >&2
  exit 2
fi
wave8=${NEMOCHONK_WAVE8-255}
if ! [[ "$wave8" =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] || (( wave8 > 255 )); then
  echo "NEMOCHONK_WAVE8 must be a decimal integer in 0..255" >&2
  exit 2
fi
wave9=${NEMOCHONK_WAVE9-255}
if ! [[ "$wave9" =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] || (( wave9 > 255 )); then
  echo "NEMOCHONK_WAVE9 must be a decimal integer in 0..255" >&2
  exit 2
fi
wave10=${NEMOCHONK_WAVE10-255}
if ! [[ "$wave10" =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] || (( wave10 > 255 )); then
  echo "NEMOCHONK_WAVE10 must be a decimal integer in 0..255" >&2
  exit 2
fi
run=
if [ "${1:-}" = --plan ]; then run=echo; shift; fi
case $run$* in "" | --tests | --sums | echo | echo--tests) ;; *) sed -n 2,7p "$0" >&2; exit 2 ;; esac

sums() { find crucible tests/live -type f ! -name '*.pyc' ! -name .DS_Store -print0 | LC_ALL=C sort -z | xargs -0 sha256sum; }
if [ "${1:-}" = --sums ]; then sums > SHA256SUMS; exit; fi
# Verify source completeness before handing the context to the builder.
if ! diff SHA256SUMS <(sums) >&2; then
  echo "The source is not the one of SHA256SUMS. Copy it again. After an intended change: $0 --sums" >&2
  exit 1
fi

# The dry run must work on machines without a container runtime.
rootless=(podman info --format '{{.Host.Security.Rootless}}')
if [ -n "$run" ]; then
  echo "${rootless[@]}"
elif [ "$("${rootless[@]}")" != true ]; then
  echo "Rootless Podman is required" >&2
  exit 1
fi

# Identify the build by the exact engine source copied into both stages.
source_id=$(grep '  crucible/' SHA256SUMS | sha256sum | cut -c1-40)
args=(--build-arg "SOURCE_ID=$source_id" --build-arg "BUILD_JOBS=${BUILD_JOBS:-4}" --build-arg "NEMOCHONK_WAVE7=$mask" --build-arg "NEMOCHONK_WAVE8=$wave8" --build-arg "NEMOCHONK_WAVE9=$wave9" --build-arg "NEMOCHONK_WAVE10=$wave10")

$run podman build "${args[@]}" -t "$TAG" .
if [ "${1:-}" = --tests ]; then $run podman build "${args[@]}" --target gpu-tests -t "$TAG-tests" .; fi
[ -n "$run" ] || echo "built $TAG from source $source_id"
