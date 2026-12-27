#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true

if command -v wasm-pack >/dev/null 2>&1; then
    wasm-pack build crates/vmafrs-web --target web --release --out-dir "$ROOT/web/pkg"
else
    cargo build --manifest-path crates/vmafrs-web/Cargo.toml \
        --target wasm32-unknown-unknown --release
    if command -v wasm-bindgen >/dev/null 2>&1; then
        mkdir -p "$ROOT/web/pkg"
        wasm-bindgen --target web --out-dir "$ROOT/web/pkg" \
            crates/vmafrs-web/target/wasm32-unknown-unknown/release/vmafrs_web.wasm
    else
        echo "Built raw WASM: crates/vmafrs-web/target/wasm32-unknown-unknown/release/vmafrs_web.wasm"
        echo "Install wasm-pack or wasm-bindgen-cli to generate web/pkg/ JS bindings."
    fi
fi
