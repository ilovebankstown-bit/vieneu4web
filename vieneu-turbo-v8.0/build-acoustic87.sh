#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ccbin="${ZIG:-zig}"
"$ccbin" cc -target wasm32-freestanding -msimd128 -O3 -fno-builtin -nostdlib -c acoustic87.c -o "$tmp/acoustic87.o"
"$ccbin" wasm-ld --no-entry --allow-undefined --export-memory --export=__heap_base --strip-all "$tmp/acoustic87.o" -o acoustic87.wasm
ls -l acoustic87.wasm
