#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${ZIG:-zig}" cc -target wasm32-freestanding -msimd128 -O3 -fno-builtin -nostdlib -c cpu.c -o "$tmp/cpu.o"
"${ZIG:-zig}" wasm-ld --no-entry --allow-undefined --export-memory --export=__heap_base --strip-all "$tmp/cpu.o" -o "$tmp/cpu.wasm"
python3 -c 'import base64,sys;print("const SIMD_BINARY="+repr(base64.b64encode(open(sys.argv[1],"rb").read()).decode())+";")' "$tmp/cpu.wasm" > simd.js
