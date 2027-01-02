# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) for Radeon 8060S (gfx1151), ROCm 10.2.
# Built on Crucible v0.58.0 with the native server and NemoChonk plugin from ./crucible.
# The image holds no model weights. Build it with ./build_fedora.sh.
ARG BASE_IMAGE=ghcr.io/jaedync/crucible-strix-halo@sha256:119946e46ce0dce7ed2844d7228cf4fa955cc0c1abccb931be9e808277d1641c
ARG RUST_IMAGE=docker.io/library/rust@sha256:8514999d4786ef12efe89239e86b3d0a021b94b9d35108c8efe6c79ca7dc1a65

ARG NEMOCHONK_WAVE7=239
ARG NEMOCHONK_WAVE8=255
ARG NEMOCHONK_WAVE9=255
ARG NEMOCHONK_WAVE10=255
ARG NEMOCHONK_WAVE11=255
ARG NEMOCHONK_WAVE12=255
ARG NEMOCHONK_WAVE13=255
ARG NEMOCHONK_WAVE14=255
ARG NEMOCHONK_WAVE15=255
ARG NEMOCHONK_WAVE16=255
ARG NEMOCHONK_WAVE17=255
ARG NEMOCHONK_WAVE18=255

FROM ${BASE_IMAGE} AS engine-build
ARG NEMOCHONK_WAVE7
ARG NEMOCHONK_WAVE8
ARG NEMOCHONK_WAVE9
ARG NEMOCHONK_WAVE10
ARG NEMOCHONK_WAVE11
ARG NEMOCHONK_WAVE12
ARG NEMOCHONK_WAVE13
ARG NEMOCHONK_WAVE14
ARG NEMOCHONK_WAVE15
ARG NEMOCHONK_WAVE16
ARG NEMOCHONK_WAVE17
ARG NEMOCHONK_WAVE18
ARG BUILD_JOBS=4
# The HIP runtime package of the base image has clang, lld and the device libraries. This adds the HIP headers.
RUN set -eu \
 && export DEBIAN_FRONTEND=noninteractive \
 && apt-get update \
 && apt-get install -y --no-install-recommends amdrocm-runtime-dev10.2 cmake g++ ninja-build patchelf python3 \
 && rm -rf /var/lib/apt/lists/*
COPY crucible /src
RUN cmake -S /src -B /build -G Ninja -DGPU_ARCH=gfx1151 -DROCM_PATH=/opt/rocm/core-10.2 \
      -DQWEN4_MODEL_TARGET=OFF -DCRUCIBLE_EMBED_RPATH=OFF -DNEMOCHONK_PREFILL_16K=ON \
      -DNEMOCHONK_WAVE7="${NEMOCHONK_WAVE7}" \
      -DNEMOCHONK_WAVE8="${NEMOCHONK_WAVE8}" \
      -DNEMOCHONK_WAVE9="${NEMOCHONK_WAVE9}" \
      -DNEMOCHONK_WAVE10="${NEMOCHONK_WAVE10}" \
      -DNEMOCHONK_WAVE11="${NEMOCHONK_WAVE11}" \
      -DNEMOCHONK_WAVE12="${NEMOCHONK_WAVE12}" \
      -DNEMOCHONK_WAVE13="${NEMOCHONK_WAVE13}" \
      -DNEMOCHONK_WAVE14="${NEMOCHONK_WAVE14}" \
      -DNEMOCHONK_WAVE15="${NEMOCHONK_WAVE15}" \
      -DNEMOCHONK_WAVE16="${NEMOCHONK_WAVE16}" \
      -DNEMOCHONK_WAVE17="${NEMOCHONK_WAVE17}" \
      -DNEMOCHONK_WAVE18="${NEMOCHONK_WAVE18}" \
 && ninja -C /build -j "${BUILD_JOBS}" crucible_plugin_nemochonk \
 && patchelf --remove-rpath /build/lib/libcrucible_nemochonk.so

# Device test suite and exact 262,144-vocab PPL gate (optional target: ./build_fedora.sh --tests).
FROM engine-build AS gpu-tests
ARG SOURCE_ID=""
LABEL org.opencontainers.image.title="mistral5-nano-gfx1151-tests" \
      org.opencontainers.image.version="1.9.0" \
      org.opencontainers.image.revision="${SOURCE_ID}"
ARG BUILD_JOBS=4
RUN ninja -C /build -j "${BUILD_JOBS}" nemochonk_gpu_tests nemochonk_dflash2_gpu nemochonk_native_model_gpu nemochonk_kld_long_gpu nemochonk_rollback_gpu
WORKDIR /build/bin
ENTRYPOINT []

FROM ${RUST_IMAGE} AS server-build
ARG SOURCE_ID=""
ARG BUILD_JOBS=4
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ pkg-config libjpeg62-turbo-dev zlib1g-dev libwebp-dev \
 && rm -rf /var/lib/apt/lists/*
COPY crucible /src
# The server reports SOURCE_ID as its commit: a hash of the files in ./crucible (build_fedora.sh).
# NEMOCHONK_PREFILL_16K must match the plugin: the server reserves the memory for its prompt passes.
RUN CRUCIBLE_GIT_SHA="${SOURCE_ID}" CRUCIBLE_STATIC_CODECS=1 NEMOCHONK_PREFILL_16K=1 \
    cargo build -j "${BUILD_JOBS}" --manifest-path /src/rust/Cargo.toml --locked --release -p crucible-server --bin crucible

FROM ${BASE_IMAGE}
ARG SOURCE_ID=""
LABEL org.opencontainers.image.title="mistral5-nano-gfx1151" \
      org.opencontainers.image.version="1.9.0" \
      org.opencontainers.image.description="100%-native Mistral 5 Nano 95B A7B engine for AMD Strix Halo (gfx1151) with zero-latency MTP/DFlash-2 hybrid, ragged per-request DFlash-2 verify packing, rename-aware CopySuffix, grammar-forced 0-ULP XGrammar drafting, completion-aligned prefill tail-flush, mid-prefill cache breakpoints, conflict-free ds_load_b128 Pixtral vision, and 0-spill kernels" \
      org.opencontainers.image.revision="${SOURCE_ID}"
COPY --from=engine-build /build/lib/libcrucible_nemochonk.so /opt/crucible/lib/crucible/libcrucible_nemochonk.so
COPY --from=server-build /src/rust/target/release/crucible /opt/crucible/bin/crucible
RUN set -eu \
 && ldd /opt/crucible/bin/crucible /opt/crucible/lib/crucible/libcrucible_nemochonk.so >/dev/null \
 && ! ldd /opt/crucible/bin/crucible /opt/crucible/lib/crucible/libcrucible_nemochonk.so | grep 'not found'
