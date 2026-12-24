'use strict';
/*
 * V8.6 layout and compiler probe.
 * Loads real compact weights, derives optional in-memory layouts (downloads
 * stay compressed), and checks output parity against the unchanged baseline.
 * Times 5 warm runs after 2 warm-ups; records preparation time and memory.
 */
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const crypto = require('node:crypto');
const root = __dirname;
const repo = path.resolve(root, '..');

function decodePayload(file) {
  const s = fs.readFileSync(file, 'utf8');
  const marker = 'globalThis.PAYLOAD=';
  const start = s.indexOf(marker);
  if (start < 0) throw Error(`PAYLOAD assignment missing in ${file}`);
  const rhs = s.slice(start + marker.length).trim().replace(/;\s*$/, '');
  const outer = Function('return (' + rhs + ')')();
  const meta = outer[0];
  const p = Buffer.from(outer[1], 'base64');
  const data = p[0] === 31 && p[1] === 139 ? zlib.gunzipSync(p) : p;
  return { meta, data };
}
const heads = decodePayload(path.join(repo, 'Turbo-B-GPU-V6.1', 'heads.js'));
const mixed = decodePayload(path.join(repo, 'Turbo-B-GPU-V6.1', 'mixed.js'));
const H = 768;
const prompt = new Float32Array(81 * H);
for (let i = 0; i < prompt.length; i++) prompt[i] = Math.sin(i * 0.013 + 0.2) * 0.8 + Math.cos(i * 0.007) * 0.3;
const steps = [];
for (let k = 0; k < 24; k++) {
  const a = new Float32Array(H);
  for (let i = 0; i < H; i++) a[i] = Math.sin(i * 0.03 + k * 0.7) * 0.9;
  steps.push(a);
}

function load(wasmPath, flags) {
  const mod = new WebAssembly.Module(fs.readFileSync(wasmPath));
  const inst = new WebAssembly.Instance(mod, { env: { powf: Math.pow, expf: Math.exp, cosf: Math.cos, sinf: Math.sin } });
  const api = inst.exports;
  const headsPtr = api.__heap_base.value, outPtr = headsPtr + heads.data.length, weightsBase = outPtr + 4096;
  let need = weightsBase + mixed.data.length - api.memory.buffer.byteLength;
  if (need > 0) api.memory.grow(Math.ceil(need / 65536));
  new Uint8Array(api.memory.buffer, headsPtr, heads.data.length).set(heads.data);
  new Uint8Array(api.memory.buffer, weightsBase, mixed.data.length).set(mixed.data);
  const metaPtr = api.setup(weightsBase, 4);
  new Uint32Array(api.memory.buffer, metaPtr, 336).set(mixed.meta.flat());
  const prepStart = performance.now();
  api.prepare(1);
  const expandMS = performance.now() - prepStart;
  let extraBytes = 0, layoutMS = 0;
  if (api.prepare86) {
    const extra = api.extraBytes(flags);
    if (extra > 0) {
      const extraStart = weightsBase + mixed.data.length;
      const grow = extraStart + extra + 4096 - api.memory.buffer.byteLength;
      if (grow > 0) api.memory.grow(Math.ceil(grow / 65536));
      const prep86Start = performance.now();
      extraBytes = api.prepare86(extraStart, flags);
      layoutMS = performance.now() - prep86Start;
      if (extraBytes !== extra) throw Error(`prepare86 returned ${extraBytes}, expected ${extra}`);
    } else {
      api.prepare86(weightsBase + mixed.data.length, flags);
    }
  } else if (flags !== 0) throw Error('prepare86 missing for nonzero layout flags');
  return { api, memory: api.memory, expandMS, layoutMS, extraBytes };
}
function forward(api, m, input, pos) {
  new Float32Array(m.buffer, api.input(), input.length).set(input);
  return new Float32Array(m.buffer, api.forward(input.length / H, pos), H).slice();
}
function runOnce(api, m) {
  const hash = crypto.createHash('sha256');
  const t0 = performance.now();
  let out = forward(api, m, prompt, 0);
  hash.update(new Uint8Array(out.buffer, out.byteOffset, out.byteLength));
  const tp = performance.now();
  for (let i = 0; i < 24; i++) {
    out = forward(api, m, steps[i], 81 + i);
    hash.update(new Uint8Array(out.buffer, out.byteOffset, out.byteLength));
  }
  const t1 = performance.now();
  return { promptMS: tp - t0, genMS: t1 - tp, totalMS: t1 - t0, digest: hash.digest('hex'), last: out };
}
function compareFloats(a, b) {
  if (a.length !== b.length) return { same: false, maxAbsDiff: Infinity, mismatchCount: a.length };
  const va = new Float32Array(a.buffer ?? a), vb = new Float32Array(b.buffer ?? b);
  let maxAbsDiff = 0, mismatchCount = 0;
  for (let i = 0; i < va.length; i++) {
    if (!Object.is(va[i], vb[i])) {
      mismatchCount++;
      const d = Math.abs(va[i] - vb[i]);
      if (d > maxAbsDiff) maxAbsDiff = d;
    }
  }
  return { same: mismatchCount === 0, maxAbsDiff, mismatchCount };
}
const median = values => { const s = values.slice().sort((a, b) => a - b); return s[(s.length - 1) >> 1]; };
const spread = values => Math.max(...values) - Math.min(...values);

const REFERENCE = process.env.V86_REF_WASM || 'cpu81.wasm';
const variants = [REFERENCE, ...(process.env.V86_WASMS || 'cpu86-base.wasm,cpu86-lto.wasm,cpu86-relaxed.wasm,cpu86-fixed.wasm')
  .split(',').map(x => x.trim()).filter(Boolean)];
const layoutsFor = wasmName => {
  if (wasmName === REFERENCE) return [0];
  if (wasmName === 'cpu86-base.wasm') return [
    0, 1,
    0x11, 0x21, 0x31, 0x41, 0x51, 0x61,
    0x111, 0x121, 0x161,
    0x211, 0x221, 0x261,
    0x311, 0x321, 0x341,
  ];
  return [0, 1, 0x11, 0x21, 0x41, 0x121, 0x221, 0x321];
};
const rows = [];
let reference = null;
const errors = [];
for (const wasmName of variants) {
  const wasmPath = path.join(root, wasmName);
  if (!fs.existsSync(wasmPath)) { errors.push({ wasm: wasmName, error: 'missing binary' }); continue; }
  const list = process.env.V86_LAYOUTS && wasmName !== REFERENCE ? process.env.V86_LAYOUTS.split(',').map(Number) : layoutsFor(wasmName);
  for (const flags of list) {
    try {
      const loaded = load(wasmPath, flags);
      const { api, memory } = loaded;
      const first = runOnce(api, memory);
      if (!reference) reference = first;
      const cmp = compareFloats(first.last, reference.last);
      const matched = cmp.same && first.digest === reference.digest;
      for (let i = 0; i < 2; i++) runOnce(api, memory);
      const runs = [];
      for (let i = 0; i < 5; i++) runs.push(runOnce(api, memory));
      const totals = runs.map(r => r.totalMS), prompts = runs.map(r => r.promptMS), gens = runs.map(r => r.genMS);
      const fmt = (flags >> 8) & 3, group = (flags >> 4) & 7;
      const fmtName = ['fp32', 'fp16', 'int8', 'hybrid'][fmt];
      const row = {
        wasm: wasmName,
        reference: wasmName === REFERENCE,
        wasmBytes: fs.statSync(wasmPath).size,
        flags,
        layout: flags & 1 ? 'predecode3' + (group ? `+${fmtName}-g${group}` : '') : (group ? `${fmtName}-g${group}` : 'packed'),
        matched,
        maxAbsDiff: cmp.maxAbsDiff,
        mismatchCount: cmp.mismatchCount,
        digest: first.digest,
        prepareExpandMS: loaded.expandMS,
        prepareLayoutMS: loaded.layoutMS,
        extraBytes: loaded.extraBytes,
        memoryBytes: memory.buffer.byteLength,
        promptMedianMS: median(prompts), promptSpreadMS: spread(prompts),
        genMedianMS: median(gens), genSpreadMS: spread(gens),
        totalMedianMS: median(totals), totalSpreadMS: spread(totals),
        runs: runs.map(r => ({ promptMS: r.promptMS, genMS: r.genMS, totalMS: r.totalMS })),
      };
      rows.push(row);
      console.error(`[V8.6 probe] ${wasmName} flags=${flags} matched=${matched} diff=${cmp.maxAbsDiff} total=${row.totalMedianMS.toFixed(1)}ms spread=${row.totalSpreadMS.toFixed(1)} extra=${row.extraBytes}`);
    } catch (error) {
      errors.push({ wasm: wasmName, flags, error: error.stack || String(error) });
      console.error(`[V8.6 probe] ${wasmName} flags=${flags} FAILED ${error.message}`);
    }
  }
}
const report = {
  format: 'v86-layout-compiler-probe-v1',
  timestamp: new Date().toISOString(),
  note: 'Real compact weights derived in memory; downloads remain compressed. Node probe only; browser end-to-end gate required before adoption.',
  referenceWasm: REFERENCE,
  rows,
  errors,
  matchedCount: rows.filter(r => r.matched).length,
  total: rows.length,
};
if (process.env.V86_PAIRED === '1') {
  const candidateWasm = process.env.V86_PAIR_WASM || 'cpu86-base.wasm';
  const candidateFlags = Number(process.env.V86_PAIR_FLAGS || 0x61);
  const makeArm = (wasmName, flags) => {
    const loaded = load(path.join(root, wasmName), flags);
    return { ...loaded, wasmName, flags };
  };
  try {
    const packed = makeArm(REFERENCE, 0), selective = makeArm(candidateWasm, candidateFlags);
    for (let i = 0; i < 2; i++) { runOnce(packed.api, packed.memory); runOnce(selective.api, selective.memory); }
    const pairedRuns = [];
    for (let i = 0; i < 5; i++) {
      const order = i % 2 ? [selective, packed] : [packed, selective];
      const measured = order.map(arm => ({ arm: arm === packed ? 'packed' : 'selective', result: runOnce(arm.api, arm.memory) }));
      const p = measured.find(x => x.arm === 'packed').result, s = measured.find(x => x.arm === 'selective').result;
      const last = compareFloats(p.last, s.last);
      pairedRuns.push({ pair: i + 1, order: order.map(x => x === packed ? 'packed' : 'selective'),
        packed: { promptMS: p.promptMS, genMS: p.genMS, totalMS: p.totalMS, digest: p.digest },
        selective: { promptMS: s.promptMS, genMS: s.genMS, totalMS: s.totalMS, digest: s.digest },
        exact: p.digest === s.digest && last.same, lastOutput: last });
    }
    const packedTimes = pairedRuns.map(x => x.packed.totalMS), selectiveTimes = pairedRuns.map(x => x.selective.totalMS);
    report.paired = { candidateWasm, candidateFlags, candidateLayout: 'predecode3+fp32-g6', warmupsPerArm: 2,
      pairs: pairedRuns, exactAll: pairedRuns.every(x => x.exact),
      packedMedianMS: median(packedTimes), selectiveMedianMS: median(selectiveTimes),
      packedSpreadMS: spread(packedTimes), selectiveSpreadMS: spread(selectiveTimes),
      speedup: median(packedTimes) / median(selectiveTimes),
      packedMemoryBytes: packed.memory.buffer.byteLength, selectiveMemoryBytes: selective.memory.buffer.byteLength,
      packedExtraBytes: packed.extraBytes, selectiveExtraBytes: selective.extraBytes,
      extraMemoryBytes: selective.memory.buffer.byteLength - packed.memory.buffer.byteLength,
      note: 'Five paired warm runs in alternating AB/BA order; exact full-sequence SHA-256 and final-vector parity required. Memory includes WASM linear memory after optional layout preparation.' };
  } catch (error) {
    report.paired = { error: error.stack || String(error) };
    errors.push({ paired: true, error: error.stack || String(error) });
  }
}
const outFile = process.env.V86_PROBE_OUT ? path.resolve(process.env.V86_PROBE_OUT) : path.join(root, 'V8.6-Probe.json');
fs.writeFileSync(outFile, JSON.stringify(report, null, 2));
console.log(JSON.stringify({ output: outFile, matched: report.matchedCount, total: report.total, errors: errors.length, rows: rows.map(r => ({ wasm: r.wasm, layout: r.layout, matched: r.matched, maxAbsDiff: r.maxAbsDiff, mismatchCount: r.mismatchCount, totalMS: +r.totalMedianMS.toFixed(1), spreadMS: +r.totalSpreadMS.toFixed(1), prepMS: +(r.prepareExpandMS + r.prepareLayoutMS).toFixed(1), extraMB: +(r.extraBytes / 1048576).toFixed(1), memoryMB: +(r.memoryBytes / 1048576).toFixed(1) })) }, null, 2));
if (errors.length) process.exitCode = 1;
