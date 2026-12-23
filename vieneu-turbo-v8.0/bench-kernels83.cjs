'use strict';

/* V8.3 acoustic kernel microbenchmark: JS reference vs native WASM SIMD.
 * Correctness is checked before a timing row is accepted. This does not
 * replace end-to-end audio benchmarks; it measures only the standalone
 * kernels in acoustic.c. */
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');

const root = __dirname;
const context = { globalThis: {} };
context.globalThis.globalThis = context.globalThis;
vm.runInNewContext(fs.readFileSync(path.join(root, 'acoustic-kernel83.js'), 'utf8'), context);
const ref = context.globalThis.V83AcousticKernel;

const wasmBytes = fs.readFileSync(path.join(root, 'acoustic-kernel83.wasm'));
const instance = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {});
const wasm = instance.exports;

const xPtr = 1024, wPtr = 1024 + 32768, outPtr = 1024 + 65536;
const maxBytes = 1024 + 65536 + 16384;
if (wasm.memory.buffer.byteLength < maxBytes) {
  wasm.memory.grow(Math.ceil((maxBytes - wasm.memory.buffer.byteLength) / 65536));
}

function near(actual, expected, tolerance = 1e-4) {
  return Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected));
}

function timeRuns(fn, runs) {
  for (let i = 0; i < 5; i++) fn();
  const start = process.hrtime.bigint();
  let sink = 0;
  for (let i = 0; i < runs; i++) sink += fn();
  const ns = Number(process.hrtime.bigint() - start);
  return { ns: ns / runs, sink };
}

const rows = [];

for (const n of [64, 256, 1024, 4096]) {
  const x = new Int8Array(n), w = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = ((i * 37 + 13) % 255) - 127;
    w[i] = ((i * 53 + 7) % 255) - 127;
  }
  new Int8Array(wasm.memory.buffer, xPtr, n).set(x);
  new Int8Array(wasm.memory.buffer, wPtr, n).set(w);
  const expected = ref.dotInt8(x, w, 0.03125, 3);
  const actual = wasm.dotInt8(xPtr, wPtr, n, 0.03125, 3);
  const matched = near(actual, expected);
  const runs = n <= 256 ? 40000 : 12000;
  const js = timeRuns(() => ref.dotInt8(x, w, 0.03125, 3), runs);
  const native = timeRuns(() => wasm.dotInt8(xPtr, wPtr, n, 0.03125, 3), runs);
  rows.push({
    kernel: 'dotInt8', n, matched, expected, actual,
    jsMS: js.ns / 1e6, wasmMS: native.ns / 1e6,
    speedup: js.ns / native.ns, accepted: matched && js.ns > native.ns,
  });
}

for (const n of [64, 768, 3072]) {
  const input = new Float32Array(n), weight = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    input[i] = Math.sin(i * 0.37 + 0.2) * 2;
    weight[i] = Math.cos(i * 0.21) * 0.5 + 1;
  }
  new Float32Array(wasm.memory.buffer, xPtr, n).set(input);
  new Float32Array(wasm.memory.buffer, wPtr, n).set(weight);
  const expected = ref.rmsNorm(input, weight, 1e-6);
  wasm.rmsNorm(xPtr, wPtr, outPtr, n, 1e-6);
  const actual = new Float32Array(wasm.memory.buffer, outPtr, n).slice();
  let matched = true;
  for (let i = 0; i < n; i++) matched &&= near(actual[i], expected[i], 2e-5);
  const runs = n <= 768 ? 8000 : 3000;
  const js = timeRuns(() => { ref.rmsNorm(input, weight, 1e-6); return 1; }, runs);
  const native = timeRuns(() => { wasm.rmsNorm(xPtr, wPtr, outPtr, n, 1e-6); return 1; }, runs);
  rows.push({
    kernel: 'rmsNorm', n, matched,
    jsMS: js.ns / 1e6, wasmMS: native.ns / 1e6,
    speedup: js.ns / native.ns, accepted: matched && js.ns > native.ns,
  });
}

const report = {
  format: 'v83-kernel-microbenchmark-v1',
  timestamp: new Date().toISOString(),
  node: process.version,
  platform: process.platform,
  arch: process.arch,
  note: 'Standalone kernels only; ONNX acoustic path is unchanged until end-to-end parity is proven.',
  rows,
  matchedCount: rows.filter(r => r.matched).length,
  acceptedCount: rows.filter(r => r.accepted).length,
  total: rows.length,
  sha256: crypto.createHash('sha256').update(JSON.stringify(rows)).digest('hex'),
};
const output = process.env.V83_OUT || path.join(root, 'V8.3-Kernel-Benchmark.json');
fs.writeFileSync(output, JSON.stringify(report, null, 2));
console.log(JSON.stringify({ output, matchedCount: report.matchedCount, acceptedCount: report.acceptedCount, total: report.total, rows: rows.map(r => ({ kernel: r.kernel, n: r.n, matched: r.matched, speedup: r.speedup, accepted: r.accepted })) }, null, 2));
