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
"$ccbin" cc "$@" -matomics -mbulk-memory -DV85_SHARED -c cpu.c -o "$tmp/cpu85.o"
"$ccbin" wasm-ld --no-entry --allow-undefined --import-memory --shared-memory --max-memory=536870912 --export-memory --export=__heap_base --export=__stack_pointer --strip-all "$tmp/cpu85.o" -o "$tmp/cpu85.wasm"
cp "$tmp/cpu85.wasm" cpu85.wasm
node -e 'const fs=require("fs");const plain=fs.readFileSync(process.argv[1]);const shared=fs.readFileSync(process.argv[2]);const m=new WebAssembly.Module(shared);const mem=new WebAssembly.Memory({initial:1024,maximum:8192,shared:true});const env={memory:mem,powf:Math.pow,expf:Math.exp,cosf:Math.cos,sinf:Math.sin,v85Wait(){return 0},v85Notify(){return 0}};const api=new WebAssembly.Instance(m,{env}).exports;const initial=Math.ceil(api.__heap_base.value/65536);console.log("const SIMD_BINARY="+JSON.stringify(plain.toString("base64"))+";\nconst THREAD_BINARY="+JSON.stringify(shared.toString("base64"))+";\nconst THREAD_MEMORY_INITIAL="+initial+";");' "$tmp/cpu.wasm" "$tmp/cpu85.wasm" > simd.js
