#!/usr/bin/env bash
# build-images.sh <binaries> <out> [wallet]
#
# Assemble the quant images from files already built in this job, without Docker.
# Each result is an OCI layout in $OUT/<image>, ready for `crane push`. Needs no secrets.
#
# These replace the final stages of quant-rs/Dockerfile, quant-rs/quant-api/Dockerfile,
# frontend/Dockerfile and demo/Dockerfile. Keep them in step, except that quant-api gets no
# default QUANT_API_KEY here: a public placeholder is no key. quant-wallet has no Dockerfile.
set -euo pipefail

BIN=$1     # folder with the release binaries
OUT=$2     # where to write the images
ONLY=${3:-}  # "wallet": only quant-wallet, which has a job of its own. Otherwise all the others.
ROOT=$(git rev-parse --show-toplevel)
WORK=$(mktemp -d "$ROOT/.cache/images.XXXXXX")
REG=localhost:5005

DEBIAN=debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c
NGINX=nginx:alpine@sha256:25a0ee122bb000ec1286aa01f6dd34c8e01fb1a2c730e723398c513093cdc2c8
NODE=node:20-alpine@sha256:fb4cd12c85ee03686f6af5362a0b0d56d50c58a04632e6c0fb8363f609372293

mkdir -p "$OUT" "$WORK/registry"
crane registry serve --address "$REG" --disk "$WORK/registry" > "$WORK/registry.log" 2>&1 &
REGISTRY_PID=$!
trap 'kill "$REGISTRY_PID"' EXIT
for _ in $(seq 1 50); do crane catalog "$REG" > /dev/null 2>&1 && break; sleep 0.1; done

# layer <name>: pack $WORK/<name>/ as a layer owned by root that every user can read, the
# same bytes every time. The workspace is a shared folder that can lose file modes.
layer() {
  tar --sort=name --owner=0 --group=0 --numeric-owner --mode=u+rwX,go+rX,go-w --mtime=@0 -C "$WORK/$1" -cf "$WORK/$1.tar" .
}

# image <name> <base> <layers,comma-separated> [crane mutate options]
image() {
  local name=$1 base=$2 layers=$3; shift 3
  crane append --platform linux/arm64 -b "$base" -f "$layers" -t "$REG/$name:build" > /dev/null
  crane mutate "$REG/$name:build" -t "$REG/$name:build" "$@" \
    --label "org.opencontainers.image.revision=$GITHUB_SHA" \
    --label "org.opencontainers.image.source=https://nerudo.dev/$GITHUB_REPOSITORY" > /dev/null
  crane pull --format=oci "$REG/$name:build" "$OUT/$name"
  echo "built $name"
}

# Debian files the slim base lacks: CA certificates and OpenSSL. This job's own image is
# also bookworm, so they are the packages apt would have installed.
# OpenSSL finds the certificates through the links in /usr/lib/ssl.
mkdir -p "$WORK/debian"
(cd / && cp -a --parents etc/ssl/certs etc/ssl/openssl.cnf usr/lib/ssl usr/share/ca-certificates \
  usr/lib/aarch64-linux-gnu/lib{ssl,crypto}.so.3 "$WORK/debian")
layer debian

# The quant user, 999:999 as in the Dockerfiles.
mkdir -p "$WORK/user/etc"
crane export --platform linux/arm64 "$DEBIAN" - | tar -xf - -C "$WORK/user" etc/passwd etc/group
echo 'quant:x:999:999::/nonexistent:/usr/sbin/nologin' >> "$WORK/user/etc/passwd"
echo 'quant:x:999:' >> "$WORK/user/etc/group"
layer user

# binary <name>: pack one of the release binaries as a layer.
binary() {
  install -D -m 0755 "$BIN/$1" "$WORK/$1/usr/local/bin/$1"
  layer "$1"
}

if [ "$ONLY" = wallet ]; then
  binary quant-wallet
  image quant-wallet "$DEBIAN" "$WORK/debian.tar,$WORK/user.tar,$WORK/quant-wallet.tar" \
    --user 999:999 --entrypoint /usr/local/bin/quant-wallet --exposed-ports 8081/tcp
  exit
fi

binary quant
binary quant-api
image quant-rs "$DEBIAN" "$WORK/debian.tar,$WORK/user.tar,$WORK/quant.tar" \
  --user quant --entrypoint /usr/local/bin/quant --cmd=--help
image quant-api "$DEBIAN" "$WORK/debian.tar,$WORK/quant-api.tar" \
  --cmd /usr/local/bin/quant-api --exposed-ports 8080/tcp \
  --env QUANT_DB_PATH=/data/quant.duckdb --env OMS_DB_PATH=/data/oms.db \
  --env METRICS_PATH=/data/metrics.prom \
  --env BACKTEST_RESULTS_DIR=/data/backtest-results --env PORT=8080

mkdir -p "$WORK/frontend/usr/share/nginx/html" "$WORK/frontend/etc/nginx/conf.d"
cp -R "$ROOT/frontend/dist/." "$WORK/frontend/usr/share/nginx/html/"
cp "$ROOT/frontend/nginx.conf" "$WORK/frontend/etc/nginx/conf.d/default.conf"
layer frontend
image quant-frontend "$NGINX" "$WORK/frontend.tar" --exposed-ports 8080/tcp

mkdir -p "$WORK/dashboard/app"
cp -R "$ROOT/demo/package.json" "$ROOT/demo/package-lock.json" "$ROOT/demo/server" "$ROOT/demo/dist" "$WORK/dashboard/app/"
(cd "$WORK/dashboard/app" && npm ci --omit=dev --no-audit --no-fund --silent)
layer dashboard
image quant-dashboard "$NODE" "$WORK/dashboard.tar" \
  --workdir /app --env NODE_ENV=production --env PORT=3001 --exposed-ports 3001/tcp \
  --cmd node,--import=tsx/esm,server/index.ts
