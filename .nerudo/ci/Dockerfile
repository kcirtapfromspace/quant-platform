# The machine every quant job runs in. Build it on the runner's Mac, then give the
# runners the new digest:
#
#   container build --platform linux/arm64 -t quant-ci:2026-12-26-2 .nerudo/ci
#
# It must stay on Debian bookworm: the binaries built here run on debian:bookworm-slim.
FROM node:22-bookworm-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS node

FROM rust:1.93.1-slim-bookworm@sha256:5b9332190bb3b9ece73b810cd1f1e9f06343b294ce184bcb067f0747d7d333ea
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
