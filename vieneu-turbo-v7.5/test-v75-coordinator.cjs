'use strict';

const assert = require('node:assert/strict');
const { SessionCoordinator, GPUFirstInitializer75 } = require('./sessionCoordinator75.js');

const delay = (ms) => new Promise((r) => setTimeout(r, ms));

function makeMockSession(name, releasedList) {
  return {
    name,
    released: false,
    async release() {
      this.released = true;
      releasedList.push(name);
    },
  };
}

async function testSerializationAndDedup() {
  const released = [];
  const coordinator = new SessionCoordinator({ defaultTimeoutMs: 5000 });
  const order = [];

  const slowFactory = (name, ms) => async () => {
    order.push(`start:${name}`);
    await delay(ms);
    order.push(`end:${name}`);
    return makeMockSession(name, released);
  };

  // Acquire GPU decoder + CPU acoustic + CPU decoder concurrently,
  // plus duplicate callers for the same keys.
  const [g1, g2, ca, cd] = await Promise.all([
    coordinator.acquire('gpu-decoder', slowFactory('gpu-decoder', 30)),
    coordinator.acquire('gpu-decoder', slowFactory('gpu-decoder-dup', 30)),
    coordinator.acquire('cpu-acoustic', slowFactory('cpu-acoustic', 25)),
    coordinator.acquire('cpu-decoder', slowFactory('cpu-decoder', 20)),
  ]);

  assert.equal(g1, g2, 'Duplicate acquire must return same session');
  assert.equal(coordinator.peakCreations, 1, 'ONNX session creations must never overlap');
  assert.deepEqual(order, [
    'start:gpu-decoder',
    'end:gpu-decoder',
    'start:cpu-acoustic',
    'end:cpu-acoustic',
    'start:cpu-decoder',
    'end:cpu-decoder',
  ]);
  assert.notEqual(ca, cd);

  await coordinator.disposeAll();
  assert.equal(released.length, 3, 'All created sessions must be released on disposeAll');
  return 'PASS: serialization, dedup, and cleanup';
}

async function testGPUFirstConcurrencyAndDeferredCPU() {
  const released = [];
  const events = [];
  const coordinator = new SessionCoordinator({ defaultTimeoutMs: 5000 });
  let cpuAcousticCreated = 0;
  let cpuDecoderCreated = 0;
  let backboneStartedAt = 0;
  let decoderStartedAt = 0;
  let acousticSawBackbone = false;

  const init = new GPUFirstInitializer75({
    coordinator,
    onEvent: (e) => events.push(e),
    initBackbone: async () => {
      backboneStartedAt = performance.now();
      await delay(30);
      return { name: 'gpu-backbone' };
    },
    createGPUDecoder: async () => {
      decoderStartedAt = performance.now();
      await delay(40);
      return makeMockSession('gpu-decoder', released);
    },
    initGPUAcoustic: async ({ backbone }) => {
      acousticSawBackbone = backbone?.name === 'gpu-backbone';
      await delay(15);
      return { name: 'gpu-acoustic' };
    },
    createCPUAcoustic: async () => {
      cpuAcousticCreated++;
      return makeMockSession('cpu-acoustic', released);
    },
    createCPUDecoder: async () => {
      cpuDecoderCreated++;
      return makeMockSession('cpu-decoder', released);
    },
  });

  const res = await init.initialize({ arm: 'B' });
  assert.equal(res.mode, 'gpu');
  assert.equal(acousticSawBackbone, true, 'GPU acoustic must wait for backbone');
  assert.ok(Math.abs(backboneStartedAt - decoderStartedAt) < 20, 'Backbone and GPU decoder must start concurrently');
  assert.equal(cpuAcousticCreated, 0, 'Standalone CPU acoustic must be deferred');
  assert.equal(cpuDecoderCreated, 0, 'Standalone CPU decoder must be deferred');
  assert.equal(coordinator.peakCreations, 1);

  await init.dispose();
  assert.deepEqual(released, ['gpu-decoder']);
  return 'PASS: GPU-first concurrency & deferred CPU sessions (Arm B)';
}

async function testArmCAndArmD() {
  const released = [];
  let warmed = false;
  const initC = new GPUFirstInitializer75({
    coordinator: new SessionCoordinator(),
    initBackbone: async () => ({ name: 'bb' }),
    createGPUDecoder: async () => makeMockSession('gpu-dec-C', released),
    warmupGPUDecoder: async () => {
      await delay(20);
      warmed = true;
    },
    initGPUAcoustic: async () => ({ name: 'ac' }),
    createCPUAcoustic: async () => makeMockSession('cpu-ac', released),
    createCPUDecoder: async () => makeMockSession('cpu-dec', released),
  });
  const resC = await initC.initialize({ arm: 'C' });
  assert.equal(resC.mode, 'gpu');
  assert.equal(warmed, true, 'Arm C must run decoder warmup');
  assert.ok(resC.timings.decoderWarmupMS >= resC.timings.decoderReadyMS);
  await initC.dispose();

  const initD = new GPUFirstInitializer75({
    coordinator: new SessionCoordinator(),
    initBackbone: async () => {
      await delay(10);
      return { name: 'bb' };
    },
    createGPUDecoder: async () => {
      await delay(60);
      return makeMockSession('gpu-dec-D', released);
    },
    initGPUAcoustic: async () => {
      await delay(10);
      return { name: 'ac' };
    },
    createCPUAcoustic: async () => makeMockSession('cpu-ac', released),
    createCPUDecoder: async () => makeMockSession('cpu-dec', released),
  });
  const resD = await initD.initialize({ arm: 'D' });
  assert.equal(resD.canGenerateEarly, true, 'Arm D must allow early token generation');
  assert.equal(resD.decoder, null, 'Decoder may still be initializing when early gen begins');
  const dec = await resD.waitForDecoder();
  assert.equal(dec.name, 'gpu-dec-D');
  await initD.dispose();
  return 'PASS: Arm C warmup and Arm D early token generation';
}

async function testForcedFailuresAndDeviceLoss() {
  const released = [];
  let gpuCleaned = 0;

  // 1. Forced GPU backbone init failure
  const init1 = new GPUFirstInitializer75({
    coordinator: new SessionCoordinator(),
    initBackbone: async () => {
      throw new Error('Forced GPU init failure');
    },
    createGPUDecoder: async () => makeMockSession('gpu-dec', released),
    initGPUAcoustic: async () => ({ name: 'gpu-ac' }),
    cleanupGPU: async () => { gpuCleaned++; },
    createCPUAcoustic: async () => makeMockSession('cpu-ac', released),
    createCPUDecoder: async () => makeMockSession('cpu-dec', released),
  });
  const r1 = await init1.initialize({ arm: 'B' });
  assert.equal(r1.mode, 'cpu');
  assert.match(r1.fallbackReason, /Forced GPU init failure/);
  assert.ok(gpuCleaned >= 1);
  await init1.dispose();

  // 2. Forced GPU decoder failure
  const init2 = new GPUFirstInitializer75({
    coordinator: new SessionCoordinator(),
    initBackbone: async () => ({ name: 'gpu-bb' }),
    createGPUDecoder: async () => {
      throw new Error('Forced decoder failure');
    },
    initGPUAcoustic: async () => ({ name: 'gpu-ac' }),
    cleanupGPU: async () => { gpuCleaned++; },
    createCPUAcoustic: async () => makeMockSession('cpu-ac2', released),
    createCPUDecoder: async () => makeMockSession('cpu-dec2', released),
  });
  const r2 = await init2.initialize({ arm: 'B' });
  assert.equal(r2.mode, 'cpu');
  assert.match(r2.fallbackReason, /Forced decoder failure/);

  // 3. Simulated runtime GPU device loss
  const init3 = new GPUFirstInitializer75({
    coordinator: new SessionCoordinator(),
    initBackbone: async () => ({ name: 'gpu-bb' }),
    createGPUDecoder: async () => makeMockSession('gpu-dec3', released),
    initGPUAcoustic: async () => ({ name: 'gpu-ac' }),
    cleanupGPU: async () => { gpuCleaned++; },
    createCPUAcoustic: async () => makeMockSession('cpu-ac3', released),
    createCPUDecoder: async () => makeMockSession('cpu-dec3', released),
  });
  const r3 = await init3.initialize({ arm: 'B' });
  assert.equal(r3.mode, 'gpu');
  const r3Loss = await init3.handleDeviceLoss('device.lost fired');
  assert.equal(r3Loss.mode, 'cpu');
  assert.match(r3Loss.fallbackReason, /device\.lost/);
  await init2.dispose();
  await init3.dispose();
  return 'PASS: forced GPU init failure, decoder failure, and device loss fallback';
}

async function testWorkerStallRecovery() {
  const released = [];
  let workerTerminated = 0;
  const freshCoordinator = new SessionCoordinator({ defaultTimeoutMs: 5000 });

  const stalledCoordinator = new SessionCoordinator({
    defaultTimeoutMs: 60,
    onStall: () => { workerTerminated++; },
  });

  const init = new GPUFirstInitializer75({
    coordinator: stalledCoordinator,
    initBackbone: async () => ({ name: 'bb' }),
    createGPUDecoder: async () => {
      // Simulate a hung ONNX Runtime creation that never resolves.
      await new Promise(() => {});
    },
    initGPUAcoustic: async () => ({ name: 'ac' }),
    createCPUAcoustic: async () => {
      throw new Error('Should not run on stalled worker');
    },
    createCPUDecoder: async () => {
      throw new Error('Should not run on stalled worker');
    },
    recoverWorker: async () => {
      workerTerminated++;
      return {
        coordinator: freshCoordinator,
        createCPUAcoustic: async () => makeMockSession('fresh-cpu-ac', released),
        createCPUDecoder: async () => makeMockSession('fresh-cpu-dec', released),
      };
    },
  });

  const res = await init.initialize({ arm: 'B', decoderTimeoutMs: 60 });
  assert.equal(res.mode, 'cpu');
  assert.ok(workerTerminated >= 1, 'Stalled worker must be terminated before CPU recovery');
  assert.equal(res.acoustic.name, 'fresh-cpu-ac');
  assert.equal(res.decoder.name, 'fresh-cpu-dec');
  assert.equal(freshCoordinator.peakCreations, 1);

  await init.dispose();
  await stalledCoordinator.disposeAll();
  return 'PASS: stalled session timeout, worker termination, and fresh-worker CPU recovery';
}

async function testCancellationDuringStartup() {
  const released = [];
  const ac = new AbortController();
  const coordinator = new SessionCoordinator({ defaultTimeoutMs: 5000 });

  const init = new GPUFirstInitializer75({
    coordinator,
    initBackbone: async () => {
      await delay(50);
      return { name: 'bb' };
    },
    createGPUDecoder: async () => {
      await delay(80);
      return makeMockSession('late-gpu-dec', released);
    },
    initGPUAcoustic: async () => ({ name: 'ac' }),
    createCPUAcoustic: async () => makeMockSession('cpu-ac', released),
    createCPUDecoder: async () => makeMockSession('cpu-dec', released),
  });

  setTimeout(() => ac.abort(new Error('User cancelled startup')), 20);
  await assert.rejects(() => init.initialize({ arm: 'B', signal: ac.signal }));
  // Give the late mock factory time to finish and verify it gets released.
  await delay(100);
  assert.ok(released.includes('late-gpu-dec'), 'Late session resolved after cancel must be released');
  return 'PASS: cancellation during startup and late-session disposal';
}

async function main() {
  const results = [];
  results.push(await testSerializationAndDedup());
  results.push(await testGPUFirstConcurrencyAndDeferredCPU());
  results.push(await testArmCAndArmD());
  results.push(await testForcedFailuresAndDeviceLoss());
  results.push(await testWorkerStallRecovery());
  results.push(await testCancellationDuringStartup());

  for (const line of results) console.log(line);
  console.log(`\nAll ${results.length}/${results.length} V7.5 SessionCoordinator tests passed.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
