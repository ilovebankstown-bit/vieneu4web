'use strict';
/* V8.5 shared-memory backbone worker-pool parity test.
 * Builds the real model into a shared WebAssembly.Memory, runs the sequential
 * path, then runs the same prompt + decode-step sequence with helper workers
 * and requires bit-exact hidden states plus identical operation counters. */
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const assert = require('node:assert/strict');
const { Worker, isMainThread, parentPort, workerData } = require('node:worker_threads');

if (!isMainThread) {
  const { memory, bytes, slot, threads, stackTop } = workerData;
  (async () => {
    const module = new WebAssembly.Module(Uint8Array.from(bytes));
    const env = {
      memory,
      powf: Math.pow, expf: Math.exp, cosf: Math.cos, sinf: Math.sin,
      v85Wait(addr, expected) {
        return Atomics.wait(new Int32Array(memory.buffer), addr >> 2, expected | 0);
      },
      v85Notify(addr, count) {
        return Atomics.notify(new Int32Array(memory.buffer), addr >> 2, count | 0);
      },
    };
    const instance = new WebAssembly.Instance(module, { env });
    instance.exports.__stack_pointer.value = stackTop;
    parentPort.postMessage({ ready: slot });
    instance.exports.workerLoop(slot, threads);
  })().catch(error => parentPort.postMessage({ error: error.stack || String(error) }));
  return;
}

function decodePayload(file) {
  const source = fs.readFileSync(file, 'utf8');
  const rhs = source.slice(source.indexOf('=') + 1);
  const quote = rhs.indexOf("'");
  const payload = Function(`return (${rhs.slice(0, quote - 1)}])`)();
  const encoded = rhs.slice(quote + 1, rhs.lastIndexOf("'"));
  const packed = Buffer.from(encoded, 'base64');
  const data = packed[0] === 31 && packed[1] === 139 ? zlib.gunzipSync(packed) : packed;
  return { meta: payload[0], data };
}

const root = path.resolve(__dirname, '..');
const headsPayload = decodePayload(path.join(root, 'Turbo-B-GPU-V6.1', 'heads.js'));
const mixedPayload = decodePayload(path.join(root, 'Turbo-B-GPU-V6.1', 'mixed.js'));
const wasmModule = new WebAssembly.Module(fs.readFileSync(path.join(__dirname, 'cpu85.wasm')));
const pages = Math.ceil(50593792 / 65536);
const maxPages = 8192;
const memory = new WebAssembly.Memory({ initial: pages, maximum: maxPages, shared: true });
const wait = (addr, expected) => Atomics.wait(new Int32Array(memory.buffer), addr >> 2, expected | 0);
const notify = (addr, count) => Atomics.notify(new Int32Array(memory.buffer), addr >> 2, count | 0);
const env = { memory, powf: Math.pow, expf: Math.exp, cosf: Math.cos, sinf: Math.sin, v85Wait: wait, v85Notify: notify };
const instance = new WebAssembly.Instance(wasmModule, { env });
const api = instance.exports;
const heads = api.__heap_base.value;
const outPtr = heads + headsPayload.data.length;
const weightsBase = outPtr + 4096;
const needed = weightsBase + mixedPayload.data.length;
if (needed > memory.buffer.byteLength) memory.grow(Math.ceil((needed - memory.buffer.byteLength) / 65536));
new Uint8Array(memory.buffer, heads, headsPayload.data.length).set(headsPayload.data);
new Uint8Array(memory.buffer, weightsBase, mixedPayload.data.length).set(mixedPayload.data);
const metaPtr = api.setup(weightsBase, 4);
new Uint32Array(memory.buffer, metaPtr, 336).set(mixedPayload.meta.flat());
api.prepare(1);

const H = 768, SLICE_STACK = 131072;
const stackBase = (weightsBase + mixedPayload.data.length + 65535) & ~65535;
const threads = 4;
const stackNeed = stackBase + threads * SLICE_STACK;
if (stackNeed > memory.buffer.byteLength) memory.grow(Math.ceil((stackNeed - memory.buffer.byteLength) / 65536));

const prompt = new Float32Array(4 * H);
for (let i = 0; i < prompt.length; i++) prompt[i] = Math.sin(i * 0.017 + 0.25) * 2 + Math.cos(i * 0.003) * 0.5;
const step = new Float32Array(H);
for (let i = 0; i < H; i++) step[i] = Math.cos(i * 0.031 + 0.4) * 1.5;

function runSequence() {
  api.resetStats();
  const results = [];
  for (const [data, rows, start] of [[prompt, 4, 0], [step, 1, 4]]) {
    new Float32Array(memory.buffer, api.input(), data.length).set(data);
    const ptr = api.forward(rows, start);
    results.push(new Float32Array(memory.buffer, ptr, H));
  }
  const statsPtr = api.stats();
  const stats = Array.from(new Uint32Array(memory.buffer, statsPtr, 8));
  return { outputs: results.map(x => x.slice()), stats };
}

api.setThreads(1);
const sequential = runSequence();

const workerList = [];
const readyPromises = [];
for (let slot = 1; slot < threads; slot++) {
  const bytes = new Uint8Array(fs.readFileSync(path.join(__dirname, 'cpu85.wasm')));
  const stackTop = stackBase + (slot + 1) * SLICE_STACK - 16;
  const worker = new Worker(__filename, { workerData: { memory, bytes, slot, threads, stackTop } });
  workerList.push(worker);
  readyPromises.push(new Promise((resolve, reject) => {
    worker.once('message', message => {
      if (message.error) reject(Error(message.error));
      else if (message.ready === slot) resolve(worker);
      else reject(Error(`unexpected ready message: ${JSON.stringify(message)}`));
    });
    worker.once('error', reject);
    worker.once('exit', code => { if (code) reject(Error(`worker exited ${code}`)); });
  }));
}

(async () => {
  try {
    await Promise.all(readyPromises);
    api.setThreads(threads);
    const parallel = runSequence();
    for (let i = 0; i < sequential.outputs.length; i++) {
      const a = sequential.outputs[i], b = parallel.outputs[i];
      assert.equal(b.length, a.length);
      for (let j = 0; j < a.length; j++) {
        assert.ok(Object.is(a[j], b[j]), `output ${i} differs at ${j}: ${a[j]} vs ${b[j]}`);
      }
    }
    assert.deepEqual(parallel.stats.slice(0, 6), sequential.stats.slice(0, 6));
    assert.equal(api.threads(), threads);
    console.log('PASS: V8.5 native backbone threaded output is bit-exact with sequential fallback');
  } finally {
    api.setThreads(1);
    for (const worker of workerList) worker.terminate();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
