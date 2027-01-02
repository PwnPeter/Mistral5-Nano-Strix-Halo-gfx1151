#!/bin/bash
# Build the container image on Linux x86_64 with Podman (default, rootless) or Docker. Starts no server and stops nothing.
# usage: ./build_fedora.sh [--plan] [--tests] | --sums
#   --plan   checks the source and prints the commands, without running them
#   --tests  also builds $TAG-tests with the GPU kernel tests and exact 262K PPL gate
#   --sums   writes SHA256SUMS after an intended change under crucible/ or tests/live/
# environment: CONTAINER_ENGINE (podman|docker, default podman), TAG (default localhost/mistral5-nano-gfx1151:v1.8.0), BUILD_JOBS (default 4)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
CONTAINER_ENGINE=${CONTAINER_ENGINE:-podman}
if [[ "$CONTAINER_ENGINE" != "podman" && "$CONTAINER_ENGINE" != "docker" ]]; then
  echo "CONTAINER_ENGINE must be podman or docker" >&2
  exit 2
fi
TAG=${TAG:-localhost/mistral5-nano-gfx1151:v1.8.0}
BUILD_JOBS=${BUILD_JOBS:-4}
if ! [[ "$BUILD_JOBS" =~ ^[1-9][0-9]?$ ]]; then
  echo "BUILD_JOBS must be a positive integer (1..99)" >&2
  exit 2
fi

masks=()
for idx in 7 8 9 10 11 12 13 14 15 16 17 18; do
  name=NEMOCHONK_WAVE$idx
  default=255
  if [[ $idx == 7 ]]; then default=239; fi
  value=${!name-$default}
  if ! [[ "$value" =~ ^(0|[1-9][0-9]?[0-9]?)$ ]] || (( value > 255 )); then
    echo "$name must be a decimal integer in 0..255" >&2
    exit 2
  fi
  masks+=(--build-arg "$name=$value")
done

run=
if [ "${1:-}" = --plan ]; then run=echo; shift; fi
case $run$* in "" | --tests | --sums | echo | echo--tests) ;; *) sed -n 2,7p "$0" >&2; exit 2 ;; esac

hash_cmd() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@"
  else
    shasum -a 256 "$@"
  fi
}

sums() {
  find crucible tests/live -type f ! -name '*.pyc' ! -name .DS_Store -print0 \
    | LC_ALL=C sort -z \
    | xargs -0 bash -c 'if command -v sha256sum >/dev/null 2>&1; then sha256sum "$@"; else shasum -a 256 "$@"; fi' _
}

if [ "${1:-}" = --sums ]; then sums > SHA256SUMS; exit; fi
# Verify source completeness before handing the context to the builder.
if ! diff SHA256SUMS <(sums) >&2; then
  echo "The source does not match SHA256SUMS. After an intended change run: $0 --sums" >&2
  exit 1
fi

# Dry-run mode works on hosts without a container runtime.
if [ "$CONTAINER_ENGINE" = "podman" ]; then
  rootless=(podman info --format '{{.Host.Security.Rootless}}')
  if [ -n "$run" ]; then
    echo "${rootless[@]}"
  elif [ "$("${rootless[@]}")" != true ]; then
    echo "Rootless Podman is required (or pass CONTAINER_ENGINE=docker)" >&2
    exit 1
  fi
else
  docker_check=(docker info --format '{{.ServerVersion}}')
  if [ -n "$run" ]; then
    echo "${docker_check[@]}"
  else
    "${docker_check[@]}" >/dev/null
  fi
fi

# Identify the build by the exact engine source copied into both stages.
source_id=$(grep '  crucible/' SHA256SUMS | hash_cmd | cut -c1-40)
args=(--build-arg "SOURCE_ID=$source_id" --build-arg "BUILD_JOBS=$BUILD_JOBS" "${masks[@]}")

$run "$CONTAINER_ENGINE" build "${args[@]}" -t "$TAG" .
if [ "${1:-}" = --tests ]; then
  $run "$CONTAINER_ENGINE" build "${args[@]}" --target gpu-tests -t "$TAG-tests" .
fi
[ -n "$run" ] || echo "built $TAG from source $source_id ($CONTAINER_ENGINE)"
