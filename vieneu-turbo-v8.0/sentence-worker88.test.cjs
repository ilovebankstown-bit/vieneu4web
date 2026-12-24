'use strict';
const assert = require('node:assert/strict');
const { install } = require('./sentence-worker88.js');

function harness(loadModule, fetchAsset, options = {}) {
  const listeners = new Map(), sent = [];
  const scope = {
    addEventListener(type, fn) { listeners.set(type, fn); },
    postMessage(message, transfer) { sent.push({ message, transfer: transfer || [] }); },
    performance: options.performance,
    setInterval: options.setInterval,
    clearInterval: options.clearInterval,
  };
  scope.location = { href: 'https://app.example.test/worker.js', origin: 'https://app.example.test' };
  install(scope, loadModule, fetchAsset);
  return { sent, message(data) { listeners.get('message')({ data }); } };
}
const tick = () => new Promise(resolve => setImmediate(resolve));
const result = (h, type, jobId) => h.sent.find(x => x.message.type === type && (jobId == null || x.message.jobId === jobId))?.message;
async function until(test, label) { for (let i = 0; i < 100; i++) { if (test()) return; await tick(); } throw Error(`timed out waiting for ${label}`); }

(async () => {
  let made = 0, closed = 0, active = 0, maxActive = 0;
  const fetched = [];
  const h = harness(async url => {
    assert.equal(url, 'https://app.example.test/sentence-state.js');
    return { createSentenceState: async (_config, assets) => {
      made++;
      assert.deepEqual(Object.keys(assets), ['weights']);
      assert.equal(assets.weights.byteLength, 3);
      return { async run(job, control) {
        active++; maxActive = Math.max(maxActive, active);
        await new Promise(resolve => setImmediate(resolve));
        active--;
        if (control.cancelled()) return { codes: [], ended: false, pcm: new Float32Array() };
        return { codes: Int32Array.from([job.value, control.index]), ended: true, pcm: Float32Array.from([job.value / 10]) };
      }, close() { closed++; } };
    } };
  }, async url => { fetched.push(url); return { ok: true, arrayBuffer: async () => Uint8Array.of(2, 4, 6).buffer }; });
  h.message({ type: 'INIT', moduleUrl: './sentence-state.js', assets: { weights: './weights.bin' } });
  h.message({ type: 'INIT', moduleUrl: './sentence-state.js', assets: { weights: './weights.bin' } });
  await until(() => h.sent.filter(x => x.message.type === 'READY').length === 2 || h.sent.some(x => x.message.type === 'ERROR'), 'worker ready');
  assert.equal(h.sent.some(x => x.message.type === 'ERROR'), false, JSON.stringify(h.sent));
  assert.equal(made, 1, 'initialization is idempotent');
  assert.deepEqual(fetched, ['https://app.example.test/weights.bin'], 'worker fetched model asset once in its own realm');
  assert.equal(result(h, 'READY')?.type, 'READY');
  h.message({ type: 'RUN', jobId: 'a', index: 4, job: { value: 17 } });
  h.message({ type: 'RUN', jobId: 'b', index: 2, job: { value: 29 } });
  await until(() => h.sent.filter(x => x.message.type === 'RESULT').length === 2, 'indexed results');
  assert.deepEqual(Array.from(result(h, 'RESULT', 'a').codes), [17, 4]);
  assert.deepEqual(Array.from(result(h, 'RESULT', 'b').codes), [29, 2]);
  assert.equal(maxActive, 1, 'one worker serializes its owned mutable state');
  assert.deepEqual(h.sent.filter(x => x.message.type === 'RESULT').map(x => x.message.index), [4, 2]);
  assert.equal(h.sent.filter(x => x.message.type === 'RESULT').every(x => x.transfer.length === 2), true);

  let release;
  const hc = harness(async () => ({ createSentenceState: async () => ({
    run: async (_job, control) => new Promise(resolve => { release = () => resolve(control.cancelled()
      ? { codes: [], ended: false, pcm: new Float32Array() }
      : { codes: [1], ended: true, pcm: Float32Array.of(0.1) }); }),
    close() { closed++; },
  }) }));
  hc.message({ type: 'INIT', moduleUrl: './state.js' }); await until(() => result(hc, 'READY'), 'cancel worker ready');
  hc.message({ type: 'RUN', jobId: 'cancel-me', index: 0, job: {} }); await until(() => release, 'cancel run started');
  hc.message({ type: 'CANCEL', jobId: 'cancel-me' }); release(); await tick(); await tick();
  await until(() => result(hc, 'CANCELLED', 'cancel-me'), 'cancel acknowledgement');
  assert.equal(result(hc, 'CANCELLED', 'cancel-me')?.index, 0, 'cancel suppresses late output');
  assert.equal(result(hc, 'RESULT', 'cancel-me'), undefined);
  hc.message({ type: 'CLOSE' }); await until(() => closed === 1, 'state cleanup');
  assert.equal(closed, 1, 'close releases worker-owned state once');

  const hf = harness(async () => ({ createSentenceState: async () => { throw Error('init failed'); } }));
  hf.message({ type: 'INIT', moduleUrl: './state.js' }); await until(() => result(hf, 'ERROR', undefined), 'init error');
  hf.message({ type: 'RUN', jobId: 'failed-init', index: 0, job: {} }); await until(() => result(hf, 'ERROR', 'failed-init'), 'job init error');
  assert.equal(result(hf, 'ERROR', 'failed-init')?.error, 'init failed');
  const ho = harness(async () => ({ createSentenceState: async () => ({ run() {}, close() {} }) }), async () => ({ ok: true, arrayBuffer: async () => new ArrayBuffer(0) }));
  ho.message({ type: 'INIT', moduleUrl: './state.js', assets: { weights: 'https://other.example/weights.bin' } });
  await until(() => ho.sent.some(x => x.message.type === 'ERROR' && x.message.phase === 'init'), 'origin rejection');
  assert.match(result(ho, 'ERROR')?.error ?? '', /cross-origin/);
  let sampleTick, timerCleared = false, heap = 120;
  const hm = harness(async () => ({ createSentenceState: async () => ({ run: async () => ({ codes: [8], ended: true, pcm: Float32Array.of(.2) }), resourceSnapshot: () => ({ wasmBytes: 64 }), close() {} }) }),
    async () => ({ ok: true, arrayBuffer: async () => new ArrayBuffer(0) }), {
      performance: { memory: { get usedJSHeapSize() { return heap; } } },
      setInterval(fn) { sampleTick = fn; return 7; }, clearInterval(id) { timerCleared = id === 7; },
    });
  hm.message({ type: 'INIT', moduleUrl: './state.js' }); await until(() => result(hm, 'READY'), 'memory worker ready');
  sampleTick(); heap = 240; sampleTick();
  hm.message({ type: 'RUN', jobId: 'heap', index: 3, job: {} }); await until(() => result(hm, 'RESULT', 'heap'), 'resource result');
  assert.deepEqual(result(hm, 'RESULT', 'heap').resources.workerHeap, { supported: true, currentBytes: 240, peakBytes: 240, samples: 3 });
  assert.equal(result(hm, 'RESULT', 'heap').resources.wasmBytes, 64, 'state-owned memory telemetry is preserved beside worker heap data');
  hm.message({ type: 'CLOSE' }); await until(() => timerCleared, 'resource sampler cleanup');
  console.log(JSON.stringify({ tests: 14, passed: 14, initIdempotent: true, workerAssetFetch: true, sameOriginEnforced: true, indexedResults: true, serializedMutableState: maxActive === 1, transferables: true, cooperativeCancellation: true, closeCleanup: true, initFailureReported: true, workerHeapSampling: true, workerHeapSamplerCleanup: true, stateResourceTelemetryPreserved: true }));
})().catch(error => { console.error(error); process.exitCode = 1; });
