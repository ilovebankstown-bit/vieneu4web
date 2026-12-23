#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ccbin="${ZIG:-zig}"
flags="${V81_CFLAGS:--target wasm32-freestanding -msimd128 -O3 -fno-builtin -nostdlib}"
set -- $flags
"$ccbin" cc "$@" -c cpu.c -o "$tmp/cpu.o"
"$ccbin" wasm-ld --no-entry --allow-undefined --export-memory --export=__heap_base --strip-all "$tmp/cpu.o" -o "$tmp/cpu.wasm"
cp "$tmp/cpu.wasm" cpu81.wasm
node -e 'const fs=require("fs");const b=fs.readFileSync(process.argv[1]);console.log("const SIMD_BINARY="+JSON.stringify(b.toString("base64"))+";");' "$tmp/cpu.wasm" > simd.js
