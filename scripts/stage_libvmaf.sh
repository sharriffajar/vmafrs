#!/usr/bin/env bash
set -euo pipefail

# Build and stage drop-in libvmaf.so.3 from vmafrs-capi (release profile).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

cargo build --release -p vmafrs-capi

SRC="$ROOT/target/release/libvmafrs_capi.so"
DST="$ROOT/target/release/libvmaf.so.3"

if [[ ! -f "$SRC" ]]; then
    echo "error: expected $SRC not found" >&2
    exit 1
fi

cp -f "$SRC" "$DST"
ln -sf "libvmaf.so.3" "$ROOT/target/release/libvmaf.so"

echo "Staged $DST"
if command -v readelf >/dev/null 2>&1; then
    echo "--- SONAME & NEEDED ---"
    readelf -d "$DST" | grep -E "SONAME|NEEDED" || true
fi
