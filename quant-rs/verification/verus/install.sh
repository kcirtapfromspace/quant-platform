#!/usr/bin/env bash
# Fetch a pinned, verified Verus distribution into a new directory.
# Requires curl, Python 3, unzip and rustup. Linux releases need a recent libc.
set -euo pipefail
if [[ $# != 1 || -e "$1" ]]; then
    echo 'usage: bash verification/verus/install.sh NEW_DIRECTORY' >&2
    exit 2
fi
version=0.2026.12.20.7c69201
case "$(uname -m)-$(uname -s)" in
    arm64-Darwin)
        platform=arm64-macos
        digest=2b4d17369c8e8e19d20455cda8ac057685c0f0735483ea964f99f4c7ba56627c ;;
    x86_64-Darwin)
        platform=x86-macos
        digest=0b9bceedafd35b5965216d9f4fa5e488e4e2fa2c9048e2c5293add2d9e68843a ;;
    aarch64-Linux)
        platform=arm64-linux
        digest=56a7e8e065e86b8fb0532f5543c7290061f8c86b0788d15df8b6a8b1f22bb8aa ;;
    x86_64-Linux)
        platform=x86-linux
        digest=eadaef1792343e7bb8c220d63411d228d898085f5a66bca79e15754cf443b365 ;;
    *) echo 'No pinned Verus distribution for this host' >&2; exit 2 ;;
esac
mkdir "$1"
cd "$1"
curl --proto '=https' --proto-redir '=https' --retry 3 -fLsS -o verus.zip \
    "https://github.com/verus-lang/verus/releases/download/release/$version/verus-$version-$platform.zip"
python3 - "$digest" <<'PY'
import hashlib, pathlib, sys
if hashlib.sha256(pathlib.Path("verus.zip").read_bytes()).hexdigest() != sys.argv[1]:
    raise SystemExit("Verus distribution failed SHA-256 validation")
PY
unzip -q verus.zip
rustup toolchain install 1.100.1 --profile minimal --no-self-update
# The launcher finds its compiler relative to its actual directory. A
# relative symlink can point it at the caller's working directory instead.
mv "verus-$platform" distribution
RUSTUP_TOOLCHAIN=1.100.1 ./distribution/verus --version
printf 'export VERUS_BIN=%q\n' "$PWD/distribution/verus"
