#!/usr/bin/env bash
# Builds the image for the cluster in target/image, without Docker, secrets or a server.
# The program is static and brings its own certificates, so nothing else is in the image.
set -euo pipefail
cd "$(dirname "$0")"
triple=aarch64-unknown-linux-musl
tools=$PWD/target/tools
mkdir -p "$tools"
# cc-rs names the target in a way that zig does not know.
cat > "$tools/cc" <<'EOF'
#!/usr/bin/env bash
args=(); for arg in "$@"; do case $arg in --target=*) ;; *) args+=("$arg") ;; esac; done
exec zig cc -target aarch64-linux-musl "${args[@]}"
EOF
printf '#!/bin/sh\nexec zig ar "$@"\n' > "$tools/ar"
chmod +x "$tools/cc" "$tools/ar"

# Without the names of folders on this computer.
RUSTFLAGS="--remap-path-prefix $HOME=/build" \
CC_aarch64_unknown_linux_musl=$tools/cc AR_aarch64_unknown_linux_musl=$tools/ar \
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld CARGO_INCREMENTAL=0 \
  cargo build --release --offline --locked --target "$triple" --target-dir target

rm -rf target/image target/layer
mkdir -p target/layer
install -m 0755 "target/$triple/release/etrade-view" target/layer/etrade-view
touch -t 200001010000 target/layer/etrade-view
COPYFILE_DISABLE=1 tar --format ustar --uid 0 --gid 0 --uname '' --gname '' -C target/layer -cf target/layer.tar etrade-view

# A registry on this computer for a moment: crane can only change an image in a registry.
port=5077
crane registry serve --address "127.0.0.1:$port" > target/registry.log 2>&1 &
registry=$!
trap 'kill $registry' EXIT
for _ in $(seq 50); do crane catalog "localhost:$port" > /dev/null 2>&1 && break; sleep 0.1; done
image=localhost:$port/quant-etrade:build
crane append --oci-empty-base --platform linux/arm64 -f target/layer.tar -t "$image" > /dev/null
crane mutate "$image" -t "$image" --set-platform linux/arm64 --user 999:999 \
  --entrypoint /etrade-view --exposed-ports 8099/tcp \
  --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" > /dev/null
crane pull --format=oci "$image" target/image
echo "built $(crane digest "$image")"
