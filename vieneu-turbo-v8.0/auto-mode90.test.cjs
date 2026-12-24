'use strict';
const assert = require('node:assert/strict');
require('./auto-mode90.js');
const A = globalThis.V90AutoMode;
const store = () => { const m = new Map(); return { getItem: k => m.get(k) ?? null, setItem: (k, v) => m.set(k, v) }; };
const gpuWith = (info, extra = {}) => ({ requestAdapter: async () => ({ info, ...extra }) });
const desktop = { userAgent: 'Windows Chrome' }, card = { vendor: 'nvidia', architecture: 'pascal' };
const DAY = 86400000, now = 1e12;
(async () => {
  const mode = async (gpu, nav = desktop, more) => (await A.probe({ gpu, nav, ...more })).mode;
  assert.equal(await mode(gpuWith(card)), 'gpu');
  assert.equal(await mode(gpuWith({ vendor: 'intel', architecture: 'gen-12lp' })), 'gpu');
  assert.equal(await mode(null), 'cpu');
  assert.equal(await mode({ requestAdapter: async () => null }), 'cpu');
  assert.equal(await mode({ requestAdapter: async () => { throw Error('x'); } }), 'cpu');
  assert.equal(await mode({ requestAdapter: () => new Promise(() => {}) }, desktop, { timeoutMS: 20 }), 'cpu');
  assert.equal(await mode(gpuWith({ vendor: 'google', architecture: 'swiftshader' })), 'cpu');
  assert.equal(await mode(gpuWith({ ...card, isFallbackAdapter: true })), 'cpu');
  assert.equal(await mode(gpuWith(card, { isFallbackAdapter: true })), 'cpu');
  assert.equal(await mode(gpuWith({ vendor: 'qualcomm' }), { userAgent: 'Android Mobile' }), 'mixed');
  assert.equal(await mode(gpuWith({ vendor: 'apple' }), { userAgent: 'Macintosh Safari', maxTouchPoints: 5 }), 'mixed');

  const found = await A.probe({ gpu: gpuWith(card), nav: desktop }), storage = store();
  const pick = (at = now) => A.choose(found, A.read(storage, found.key, at)).mode;
  assert.equal(pick(), 'gpu');
  A.recordFailure(storage, found, Error('device lost'), now);
  assert.equal(pick(), 'cpu');
  assert.equal(pick(now + DAY + 1), 'gpu', 'a failure is retried after a day');
  assert.equal((await A.probe({ gpu: gpuWith({ vendor: 'amd' }), nav: desktop })).key === found.key, false, 'records belong to one graphics card');

  const slow = store(), at = (time = now) => A.choose(found, A.read(slow, found.key, time)).mode;
  A.recordSpeed(slow, found, 'gpu', 0.6, now); assert.equal(at(), 'gpu', 'one slow run is not enough');
  A.recordSpeed(slow, found, 'gpu', 0.7, now); assert.equal(at(), 'cpu');
  A.recordSpeed(slow, found, 'cpu', 0.5, now); assert.equal(at(), 'gpu', 'GPU still beats a slower CPU');
  A.recordSpeed(slow, found, 'cpu', 0.9, now); assert.equal(at(), 'cpu');
  assert.equal(at(now + 8 * DAY), 'gpu', 'measurements expire');
  A.recordSpeed(slow, found, 'gpu', 2.5, now); assert.equal(at(), 'gpu');

  const blocked = { getItem() { throw Error('blocked'); }, setItem() { throw Error('blocked'); } };
  A.recordFailure(blocked, found, 'x'); A.recordSpeed(null, found, 'gpu', 1);
  assert.equal(A.choose(found, A.read(blocked, found.key)).mode, 'gpu');
  assert.equal(A.choose(found, A.read({ getItem: () => '{bad' }, found.key)).mode, 'gpu');
  console.log('auto-mode90 pass');
})().catch(error => { console.error(error); process.exitCode = 1; });
