# Build from quant-rs/ for linux/amd64. The config image contains no source.
FROM scratch AS config
COPY verification/antithesis/container/docker-compose.yaml /docker-compose.yaml

FROM rust:1.93.1-slim-bookworm@sha256:5b9332190bb3b9ece73b810cd1f1e9f06343b294ce184bcb067f0747d7d333ea AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    binutils cmake g++ libssl-dev pkg-config python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /build
ENV CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_OPT_LEVEL=0 CARGO_INCREMENTAL=0 \
    CARGO_TARGET_DIR=/build/target CARGO_BUILD_JOBS=6
COPY . .
# Cargo compares local source mtimes with the cached build. Checkouts may
# restore older timestamps, so refresh project crates inside this build
# step while retaining the expensive bundled DuckDB and other dependencies.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target,sharing=locked \
    find quant-* verification/antithesis/src -type f -name '*.rs' -exec touch {} + && \
    python3 -B verification/antithesis/build.py /out && \
    nm /out/quant-test | grep -E ' T antithesis_load_libvoidstar$' && \
    readelf -SW /out/quant-test | grep '__sancov_guards' && \
    readelf -SW /out/quant-test | grep '__sancov_pcs' && \
    readelf -n /out/quant-test | grep 'Build ID'

FROM debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c AS workload
RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl3 libstdc++6 && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/ /usr/local/bin/
COPY --chmod=755 verification/antithesis/container/singleton_driver_recovery.sh /opt/antithesis/test/v1/quant/
USER 65534:65534
CMD ["/bin/sh", "-ec", "/usr/local/bin/quant-antithesis --setup-only && exec sleep infinity"]
