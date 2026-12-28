# Build on the runner's Mac and update only the relevant runner's pinned digest.
# The deploy target retains the original Debian bookworm environment. Proof
# tools and their extra Rust compilers are only in the quant-ci target.
#
#   container build --platform linux/arm64 --target checks -t quant-ci:2026-12-27 .nerudo/ci
#   container build --platform linux/arm64 --target deploy -t quant-deploy:bookworm .nerudo/ci
#
# It must stay on Debian bookworm: the binaries built here run on debian:bookworm-slim.
FROM node:22-bookworm-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS node

FROM rust:1.93.1-slim-bookworm@sha256:5b9332190bb3b9ece73b810cd1f1e9f06343b294ce184bcb067f0747d7d333ea AS deploy
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates cmake curl g++ git libssl-dev openssh-client pkg-config \
 && rm -rf /var/lib/apt/lists/* \
 && rustup component add rustfmt clippy

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx

# crane assembles and pushes images without Docker, which a job machine cannot run.
RUN curl -fsSL --retry 3 -o /tmp/crane.tgz \
      https://github.com/google/go-containerregistry/releases/download/v0.22.1/go-containerregistry_Linux_arm64.tar.gz \
 && echo "898c0cff975f898a33e8c4580bdafb0e7c02c7faa33374e946762f97c4ab7110  /tmp/crane.tgz" | sha256sum -c - \
 && tar -xzf /tmp/crane.tgz -C /usr/local/bin crane \
 && rm /tmp/crane.tgz

# The Verus launcher and Z3 release require a newer loader than bookworm.
# Copy only their private runtime. Do not replace the system libc, set global
# LD_LIBRARY_PATH or change which libc the trading binaries link against.
FROM rust:1.93.1-slim-trixie@sha256:c0a38f5662afdb298898da1d70b909af4bda4e0acff2dc52aea6360a9b9c6956 AS solver-runtime
RUN mkdir /runtime && cd /usr/lib/aarch64-linux-gnu && \
    cp -L ld-linux-aarch64.so.1 libc.so.6 libm.so.6 libgcc_s.so.1 libstdc++.so.6 /runtime/

FROM deploy AS checks
ENV KANI_HOME=/opt/kani \
    TLA2TOOLS_JAR=/opt/tla2tools.jar \
    VERUS_BIN=/opt/verus-arm64-linux/verus
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 openjdk-17-jre-headless unzip patchelf \
 && rm -rf /var/lib/apt/lists/* \
 && curl --retry 3 -fsSL -o "$TLA2TOOLS_JAR" \
      https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar \
 && echo "660e7b331afbf57249801377f8352d12d953c838bf94e1dedd6b4c42bc6766c8  $TLA2TOOLS_JAR" | sha256sum -c -

RUN cargo install --locked kani-verifier --version '=0.69.0' \
 && curl --retry 3 -fsSL -o /tmp/kani.tgz \
      https://github.com/model-checking/kani/releases/download/kani-0.69.0/kani-0.69.0-aarch64-unknown-linux-gnu.tar.gz \
 && echo "dbf9545e7a4d9c0daeb0e66ac095c3d9dd42aeb89acb976ccf942d41ea6925ec  /tmp/kani.tgz" | sha256sum -c - \
 && cargo kani setup --use-local-bundle /tmp/kani.tgz \
 && rm /tmp/kani.tgz && cargo kani --version

COPY --from=solver-runtime /runtime /opt/solver-runtime
RUN rustup toolchain install 1.100.1 --profile minimal --no-self-update \
 && curl --retry 3 -fsSL -o /tmp/verus.zip \
      https://github.com/verus-lang/verus/releases/download/release/0.2026.12.20.7c69201/verus-0.2026.12.20.7c69201-arm64-linux.zip \
 && echo "56a7e8e065e86b8fb0532f5543c7290061f8c86b0788d15df8b6a8b1f22bb8aa  /tmp/verus.zip" | sha256sum -c - \
 && unzip -q /tmp/verus.zip -d /opt && rm /tmp/verus.zip \
 && patchelf --set-interpreter /opt/solver-runtime/ld-linux-aarch64.so.1 \
      --set-rpath /opt/solver-runtime "$VERUS_BIN" /opt/verus-arm64-linux/z3 \
 && /opt/verus-arm64-linux/z3 --version \
 && RUSTUP_TOOLCHAIN=1.100.1 "$VERUS_BIN" --version
