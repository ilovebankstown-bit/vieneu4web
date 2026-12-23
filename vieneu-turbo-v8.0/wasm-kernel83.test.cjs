'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const context = { globalThis: {} };
context.globalThis.globalThis = context.globalThis;
vm.runInNewContext(fs.readFileSync(path.join(__dirname, 'acoustic-kernel83.js'), 'utf8'), context);
const ref = context.globalThis.V83AcousticKernel;

const wasmBytes = fs.readFileSync(path.join(__dirname, 'acoustic-kernel83.wasm'));
const instance = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {});
const wasm = instance.exports;

function near(actual, expected, tolerance = 1e-4) {
  assert.ok(Number.isFinite(actual), `non-finite result: ${actual}`);
  assert.ok(Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)),
    `expected ${expected}, got ${actual}`);
}

const base = 1024;
const xPtr = base, wPtr = base + 32768, outPtr = base + 65536, maxBytes = base + 65536 + 16384;
if (wasm.memory.buffer.byteLength < maxBytes) {
  wasm.memory.grow(Math.ceil((maxBytes - wasm.memory.buffer.byteLength) / 65536));
}

// INT8 dot product: cover empty, scalar tail, and SIMD-width inputs.
for (const n of [0, 1, 5, 16, 17, 37, 128]) {
  const x = new Int8Array(n), w = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = ((i * 37 + 13) % 255) - 127;
    w[i] = ((i * 53 + 7) % 255) - 127;
  }
  const xs = new Int8Array(wasm.memory.buffer, xPtr, n);
  const ws = new Int8Array(wasm.memory.buffer, wPtr, n);
  xs.set(x); ws.set(w);
  for (const [scale, zero] of [[0.75, 0], [0.03125, 3], [1, -2]]) {
    const expected = ref.dotInt8(x, w, scale, zero);
    const actual = wasm.dotInt8(xPtr, wPtr, n, scale, zero);
    near(actual, expected);
  }
}

// RMSNorm: cover scalar-only and SIMD+tail lengths.
for (const n of [1, 3, 4, 5, 8, 15, 16, 17, 64, 65]) {
  const input = new Float32Array(n), weight = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    input[i] = Math.sin(i * 0.37 + 0.2) * 2;
    weight[i] = Math.cos(i * 0.21) * 0.5 + 1;
  }
  new Float32Array(wasm.memory.buffer, xPtr, n).set(input);
  new Float32Array(wasm.memory.buffer, wPtr, n).set(weight);
  wasm.rmsNorm(xPtr, wPtr, outPtr, n, 1e-6);
  const actual = new Float32Array(wasm.memory.buffer, outPtr, n).slice();
  const expected = ref.rmsNorm(input, weight, 1e-6);
  for (let i = 0; i < n; i++) near(actual[i], expected[i], 2e-5);
}

console.log('PASS: V8.3 acoustic WASM kernels match JS reference');
