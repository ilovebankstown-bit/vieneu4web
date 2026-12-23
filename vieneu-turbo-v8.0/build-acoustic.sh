#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${ZIG:-zig}" cc -target wasm32-freestanding -msimd128 -O3 -fno-builtin -nostdlib -c acoustic.c -o "$tmp/acoustic.o"
"${ZIG:-zig}" wasm-ld --no-entry --allow-undefined --export-memory --strip-all "$tmp/acoustic.o" -o acoustic-kernel83.wasm
