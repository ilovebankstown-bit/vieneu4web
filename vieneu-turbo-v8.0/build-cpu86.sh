#!/bin/sh
# Reproducible V8.6 builds from cpu86.c with plain Zig 0.17.1.
# Each variant gets a plain serial binary and a shared-memory threaded binary.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
ccbin="${ZIG:-zig}"
base="-target wasm32-freestanding -msimd128 -O3 -fno-builtin -nostdlib"
build_variant(){
 name=$1
 shift
 "$ccbin" cc $base "$@" -c cpu86.c -o "$tmp/$name.o"
 "$ccbin" wasm-ld --no-entry --allow-undefined --export-memory --export=__heap_base --strip-all "$tmp/$name.o" -o "$name.wasm"
 "$ccbin" cc $base "$@" -matomics -mbulk-memory -DV85_SHARED -c cpu86.c -o "$tmp/$name-s.o"
 "$ccbin" wasm-ld --no-entry --allow-undefined --import-memory --shared-memory --max-memory=536870912 --export-memory --export=__heap_base --export=__stack_pointer --strip-all "$tmp/$name-s.o" -o "$name-shared.wasm"
 node -e '
 const fs=require("fs");
 const plain=fs.readFileSync(process.argv[1]),shared=fs.readFileSync(process.argv[2]);
 const m=new WebAssembly.Module(shared);
 const mem=new WebAssembly.Memory({initial:1024,maximum:8192,shared:true});
 const env={memory:mem,powf:Math.pow,expf:Math.exp,cosf:Math.cos,sinf:Math.sin,v85Wait(){return 0},v85Notify(){return 0}};
 const api=new WebAssembly.Instance(m,{env}).exports;
 const initial=Math.ceil(api.__heap_base.value/65536);
 fs.writeFileSync(process.argv[3],
  "const SIMD_BINARY="+JSON.stringify(plain.toString("base64"))+";\n"+
  "const THREAD_BINARY="+JSON.stringify(shared.toString("base64"))+";\n"+
  "const THREAD_MEMORY_INITIAL="+initial+";\n");
 ' "$name.wasm" "$name-shared.wasm" "simd86-$name.js"
}
build_variant cpu86-base
build_variant cpu86-relaxed -mrelaxed-simd
build_variant cpu86-fixed -DV86_FIXED
build_variant cpu86-fixed-lto -DV86_FIXED -flto
if build_variant cpu86-lto -flto; then :; else echo "LTO build unavailable" >&2; rm -f cpu86-lto.wasm cpu86-lto-shared.wasm simd86-cpu86-lto.js; fi
ls -l cpu86-base.wasm cpu86-base-shared.wasm simd86-cpu86-base.js
