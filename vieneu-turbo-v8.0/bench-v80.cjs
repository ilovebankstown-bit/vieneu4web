'use strict';

/*
 * V8.0-V8.5 correctness-gated CPU progress benchmark.
 *
 * Serves the assembled V7.5/V7.3 application, overlays the V8.0 files, and runs
 * each caption in a fresh browser context. Each context records one cold run
 * (page load -> initialization -> first generation), one untimed warm-up, then
 * at least five warm timed runs on the same page. A speedup is accepted only
 * when every sample count and PCM SHA-256 hash matches the baseline and the
 * median wall and synthesis times both drop.
 *
 * Set BASE_DIR to an assembled deployment directory if needed. Otherwise the
 * repository version folders are searched for shared model assets.
 */
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { chromium } = require('playwright-core');

const ROOT = __dirname;
const BASE_DIR = process.env.BASE_DIR || path.resolve(ROOT, '..', 'vieneu-turbo-v7.5');
const SOURCE_ROOTS = [
  BASE_DIR,
  ...fs.readdirSync(path.resolve(ROOT, '..'), { withFileTypes: true })
    .filter(entry => entry.isDirectory() && /^vieneu-turbo-v\d/.test(entry.name))
    .filter(entry => path.resolve(ROOT, '..', entry.name) !== ROOT)
    .sort((a, b) => b.name.localeCompare(a.name, undefined, { numeric: true }))
    .map(entry => path.resolve(ROOT, '..', entry.name)),
  path.resolve(ROOT, '..', 'Turbo-B-GPU-V6.1'),
];
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const OUT_FILE = process.env.V80_OUT_FILE ? path.resolve(process.env.V80_OUT_FILE) : path.join(ROOT, 'V8.0-Benchmark.json');
// V80_PAIR_DEFAULT_VS_SERIAL=1 (interleaved only): both arms serve V8.0. The
// 'baseline' arm forces one thread and the 'v8.0' arm gets the app's default.
const PAIR_DEFAULT = process.env.V80_PAIR_DEFAULT_VS_SERIAL === '1';
if (PAIR_DEFAULT && process.env.V80_INTERLEAVED !== '1') throw Error('V80_PAIR_DEFAULT_VS_SERIAL needs V80_INTERLEAVED=1');
// V80_CPU_THREADS=app (interleaved only): supply no counts, so each app picks its own.
const APP_THREADS = process.env.V80_CPU_THREADS === 'app';
if (APP_THREADS && process.env.V80_INTERLEAVED !== '1') throw Error('V80_CPU_THREADS=app needs V80_INTERLEAVED=1');
const THREADS = Math.max(1, Math.floor(Number(process.env.V80_CPU_THREADS) || 1));
const BACKBONE_THREADS = Math.max(1, Math.floor(Number(process.env.V85_BACKBONE_THREADS) || 1));
const V86_LAYOUT_FLAGS = Math.max(0, Math.floor(Number(process.env.V86_LAYOUT_FLAGS) || 0));
const VOICE = 'Adam';
const RUNS = Math.max(1, Math.floor(Number(process.env.V80_RUNS) || 5));
const WARMUPS = Math.max(0, Math.floor(Number(process.env.V80_WARMUPS ?? 1)));
const CASE_LIMIT = Math.max(1, Math.floor(Number(process.env.V80_CASE_LIMIT) || 3));
const GENERATION_TIMEOUT = Math.max(1000, Number(process.env.V80_GENERATION_TIMEOUT) || 300000);
const DEFAULT_CASES = [
  { name: 'short', text: 'Xin chào, hôm nay trời đẹp quá.' },
  { name: 'medium', text: 'Xin chào, hôm nay trời đẹp quá. Tôi đang kiểm tra tốc độ tạo giọng nói tiếng Việt.' },
  { name: 'long', text: 'Xin chào, hôm nay trời đẹp quá. Tôi đang kiểm tra tốc độ tạo giọng nói tiếng Việt trực tiếp trên máy tính bằng WebAssembly và muốn đo từng giai đoạn xử lý.' },
  // Outside the default first three; select with V80_CASE_NAMES.
  { name: 'long-first', text: 'Tôi đang kiểm tra tốc độ tạo giọng nói tiếng Việt trực tiếp trên máy tính bằng WebAssembly và muốn đo từng giai đoạn xử lý. Xin chào, hôm nay trời đẹp quá.' },
];
const sentenceText84 = count => Array.from({ length: count }, (_, i) => `Câu thử nghiệm số ${i + 1}, hôm nay trời đẹp quá.`).join(' ');
const requestedSentenceCounts = (process.env.V84_SENTENCES || '').split(',').map(Number).filter(Number.isInteger).filter(x => x > 0);
const requestedCaseNames = (process.env.V80_CASE_NAMES || '').split(',').map(x => x.trim()).filter(Boolean);
const allCases = requestedSentenceCounts.length
  ? requestedSentenceCounts.map(count => ({ name: `sentences-${count}`, text: sentenceText84(count), sentenceCount: count }))
  : DEFAULT_CASES;
const CASES = (requestedCaseNames.length ? allCases.filter(item => requestedCaseNames.includes(item.name)) : allCases).slice(0, CASE_LIMIT);
if (!CASES.length) throw Error('No benchmark cases selected');

const MIME = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8', '.bin': 'application/octet-stream',
};
const OVERLAY_FILES = new Set([
  'engine.js', 'studio.js', 'assets70.js', 'index.html', 'simd.js', 'playback72.js',
  'adaptive-cpu84.js', 'acoustic-kernel83.js',
  'adaptive-settings89.js', 'auto-mode90.js',
  'sentence-lanes88.js', 'sentence-worker88.js', 'sentence-state-worker88.mjs', 'engine.js',
]);
const REQUIRED_SCRIPTS_V85 = ['adaptive-cpu84.js', 'acoustic-kernel83.js', 'adaptive-settings89.js', 'sentence-lanes88.js', 'sentence-worker88.js', 'sentence-state-worker88.mjs'];
const V87_STABLE_TOPK = process.env.V87_STABLE_TOPK === '1';
const V87_REUSE_ACOUSTIC_INPUTS = process.env.V87_REUSE_ACOUSTIC_INPUTS === '1';
const V87_REUSE_POSITION_IDS = process.env.V87_REUSE_POSITION_IDS === '1';
const V87_REUSE_INPUT_SHAPES = process.env.V87_REUSE_INPUT_SHAPES === '1';
const V87_REUSE_POSITION_ARRAYS = process.env.V87_REUSE_POSITION_ARRAYS === '1';
const V87_HEAP_TOPK = process.env.V87_HEAP_TOPK === '1';
const V87_NATIVE_SORT_TOPK = process.env.V87_NATIVE_SORT_TOPK === '1';
const V87_REUSE_FEED_OBJECT = process.env.V87_REUSE_FEED_OBJECT === '1';
const V87_STOP_MAX_LOOP = process.env.V87_STOP_MAX_LOOP === '1';
const V87_HISTORY_MARKS = process.env.V87_HISTORY_MARKS === '1';
const V87_DIRECT_CODEC_PACK = process.env.V87_DIRECT_CODEC_PACK === '1';
const V87_SAMPLING_PROB_BUFFER = process.env.V87_SAMPLING_PROB_BUFFER === '1';
const V87_ACOUSTIC_MEM_PATTERN_OFF = process.env.V87_ACOUSTIC_MEM_PATTERN_OFF === '1';
const V87_ACOUSTIC_MEM_ARENA_OFF = process.env.V87_ACOUSTIC_MEM_ARENA_OFF === '1';
const V87_ACOUSTIC_INTRAOP_TWO = process.env.V87_ACOUSTIC_INTRAOP_TWO === '1';
const V87_ACOUSTIC_PARALLEL_GRAPH = process.env.V87_ACOUSTIC_PARALLEL_GRAPH === '1';
const V87_DECODER_PARALLEL_GRAPH = process.env.V87_DECODER_PARALLEL_GRAPH === '1';
const REVERSE_MODE_ORDER = process.env.V80_REVERSE_MODE_ORDER === '1';
  if (V87_STABLE_TOPK || V87_REUSE_ACOUSTIC_INPUTS || V87_REUSE_POSITION_IDS || V87_REUSE_INPUT_SHAPES || V87_REUSE_POSITION_ARRAYS || V87_HEAP_TOPK || V87_NATIVE_SORT_TOPK || V87_REUSE_FEED_OBJECT || V87_STOP_MAX_LOOP || V87_HISTORY_MARKS || V87_DIRECT_CODEC_PACK || V87_SAMPLING_PROB_BUFFER || V87_ACOUSTIC_MEM_PATTERN_OFF || V87_ACOUSTIC_MEM_ARENA_OFF || V87_ACOUSTIC_INTRAOP_TWO || V87_ACOUSTIC_PARALLEL_GRAPH || V87_DECODER_PARALLEL_GRAPH || process.env.V88_PRODUCTION_WORKER==='1') { OVERLAY_FILES.add('engine.js'); OVERLAY_FILES.add('sentence-worker88.js'); OVERLAY_FILES.add('sentence-state-worker88.mjs'); }
const V86_SIMD_JS = process.env.V86_SIMD_JS ? path.resolve(process.env.V86_SIMD_JS) : null;

function overlaySource(name) {
  if (name === 'simd.js' && V86_SIMD_JS) return fs.readFileSync(V86_SIMD_JS);
  return fs.readFileSync(path.join(ROOT, name));
}

// Benchmark-only telemetry for the unmodified baseline application. It records
// the acoustic codes and stop flag from every sentence segment so multi-sentence
// captions can be compared against V8.0's accumulated telemetry.
function instrumentBaselineSource(rel, source) {
  if (rel === 'engine.js') {
    const marker = 'lastCodes=feed;';
    if (!source.includes(marker)) throw Error('Baseline engine capture marker missing');
    source = source.replace(marker, marker + 'if(Array.isArray(globalThis.__v80BaselineDecoderFrames))globalThis.__v80BaselineDecoderFrames.push(n);if(Array.isArray(globalThis.__v80BaselineCodes))for(const _c of feed.audio_codes.data)globalThis.__v80BaselineCodes.push(_c);');
    const generatedMarker = "if(abort()){await stream?.cancel();throw Error('Generation stopped.');}";
    if (!source.includes(generatedMarker)) throw Error('Baseline generated-frame capture marker missing');
    return source.replace(generatedMarker, generatedMarker + 'if(Array.isArray(globalThis.__v80BaselineSegments))globalThis.__v80BaselineSegments.push({generatedFrames:frames.length,streaming:Boolean(stream),ended});if(Array.isArray(globalThis.__v80BaselineGeneratedCodes))for(const _f of frames)for(const _c of _f)globalThis.__v80BaselineGeneratedCodes.push(_c);');
  }
  if (rel === 'studio.js') {
    const marker = 'const append=({y,ended:stop,published=0})=>{';
    if (!source.includes(marker)) throw Error('Baseline studio capture marker missing');
    return source.replace(marker, marker + 'if(Array.isArray(globalThis.__v80BaselineStops))globalThis.__v80BaselineStops.push(Boolean(stop));');
  }
  return source;
}

function findSource(rel) {
  if (rel === 'acoustic87.wasm') { const candidate=path.join(ROOT,'acoustic87.wasm');if(fs.existsSync(candidate))return candidate; }
  for (const root of SOURCE_ROOTS) {
    const candidate = path.resolve(root, rel);
    if (candidate.startsWith(path.resolve(root) + path.sep) && fs.existsSync(candidate) && !fs.statSync(candidate).isDirectory()) {
      return candidate;
    }
  }
  return null;
}

// Server-side faults for the opt-in production worker probe. Each one is a real
// failure as the page sees it, so the serial fallback is exercised end to end.
const WORKER_FAULTS = {
  'script-load': { file: 'sentence-worker88.js', status: 404 },
  init: { file: 'sentence-state-worker88.mjs', patch: () => "export async function createSentenceState(){throw Error('injected init failure')}" },
  run: { file: 'sentence-state-worker88.mjs', patch: source => patchWorkerRun(source, "throw Error('injected run failure');") },
  crash: { file: 'sentence-state-worker88.mjs', patch: source => patchWorkerRun(source, "setTimeout(() => { throw Error('injected crash'); }, 0); await new Promise(() => {});") },
  'second-run': { file: 'sentence-state-worker88.mjs', patch: source => patchWorkerRun(source, "globalThis.runs88 = (globalThis.runs88 || 0) + 1; if (globalThis.runs88 > 1) throw Error('injected second-run failure');") },
};
function patchWorkerRun(source, statement) {
  const marker = 'async run(job, control) {';
  if (source.split(marker).length !== 2) throw Error('Worker run marker missing');
  return source.replace(marker, marker + statement);
}

function serve(base) {
  let workerFault = null;
  let activeMode = 'baseline';
  let isolated = true;
  const server = http.createServer((req, res) => {
    const requestURL = new URL(req.url || '/', 'http://127.0.0.1');
    const urlPath = decodeURIComponent(requestURL.pathname);
    if (urlPath === '/__set_mode') {
      activeMode = requestURL.searchParams.get('mode') === 'v8.0' ? 'v8.0' : 'baseline';
      if (requestURL.searchParams.has('isolated')) isolated = requestURL.searchParams.get('isolated') !== '0';
      res.writeHead(204); res.end(); return;
    }
    if (urlPath === '/__worker_fault') {
      workerFault = WORKER_FAULTS[requestURL.searchParams.get('name')] ?? null;
      res.writeHead(204); res.end(); return;
    }
    if (urlPath === '/__bench') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end('<!doctype html><meta charset="utf-8"><title>V8.0 benchmark</title><p>Running V8.0 benchmark…</p>');
      return;
    }
    if (urlPath === '/favicon.ico') { res.writeHead(204); res.end(); return; }
    const rel = urlPath.replace(/^\/+/, '') || 'index.html';
  const overlayName = activeMode === 'v8.0' && OVERLAY_FILES.has(rel) ? rel : null;
  const candidateWasm = activeMode === 'v8.0' && rel === 'acoustic87.wasm' ? path.join(ROOT, 'acoustic87.wasm') : null;
    const full = candidateWasm || (overlayName ? path.join(ROOT, overlayName) : findSource(rel));
    if (!full) {
      res.writeHead(404); res.end('Not found'); return;
    }
    const fault = workerFault?.file === rel ? workerFault : null;
    if (fault?.status) { res.writeHead(fault.status); res.end('Injected fault'); return; }
    let rawBody = overlayName ? overlaySource(overlayName) : fs.readFileSync(full);
    if (fault?.patch) rawBody = Buffer.from(fault.patch(rawBody.toString('utf8')));
    const isCandidateWasm = Boolean(candidateWasm);
    const body = overlayName || isCandidateWasm ? rawBody : Buffer.from(instrumentBaselineSource(rel, rawBody.toString('utf8')));
    const headers = { 'Content-Type': MIME[path.extname(rel).toLowerCase()] || 'application/octet-stream' };
    if (isolated) {
      headers['Cross-Origin-Opener-Policy'] = 'same-origin';
      headers['Cross-Origin-Embedder-Policy'] = 'require-corp';
    }
    if (isCandidateWasm) headers['Content-Type'] = 'application/wasm';
    res.writeHead(200, headers);
    res.end(body);
  });
  server.setMode = (mode, opts = {}) => {
    activeMode = mode === 'v8.0' ? 'v8.0' : 'baseline';
    isolated = opts.isolated !== false;
  };
  return server;
}

async function waitReady(page) {
  await page.waitForFunction(() => document.querySelector('#go') && !document.querySelector('#go').disabled, null, { timeout: 120000 });
  await page.evaluate(() => { const advanced = document.querySelector('#advanced90'); if (advanced) advanced.open = true; });
}

async function runGeneration(page, baseURL, mode, caption, token, prevGen) {
  await page.evaluate(prev => {
    globalThis.__v80BenchMem = { peakHeap: 0, peakTotal: 0, peakWasm: 0, samples: 0 };
    clearInterval(globalThis.__v80BenchTimer);
    globalThis.__v80BenchTimer = setInterval(() => {
      const m = performance.memory;
      const snap = globalThis.__v80RuntimeSnapshot?.();
      let wasm = snap?.wasmMemoryBytes ?? 0;
      if (!wasm) {
        try { wasm = (typeof api !== 'undefined' && api?.memory?.buffer?.byteLength) || 0; } catch {}
      }
      const mem = globalThis.__v80BenchMem;
      if (m) {
        mem.peakHeap = Math.max(mem.peakHeap, m.usedJSHeapSize || 0);
        mem.peakTotal = Math.max(mem.peakTotal, m.totalJSHeapSize || 0);
      }
      mem.peakWasm = Math.max(mem.peakWasm, wasm);
      mem.samples++;
    }, 50);
    globalThis.__v80PrevGenId = prev;
    globalThis.__v88LastStopState70 = null;
    globalThis.__v80PrevAudioSrc = document.querySelector('#r4 audio')?.src || '';
    globalThis.__v80LastReport = null;
    globalThis.__v80BaselineCodes = [];
    globalThis.__v80BaselineStops = [];
    globalThis.__v80BaselineSegments = [];
    globalThis.__v80BaselineDecoderFrames = [];
    globalThis.__v80BaselineGeneratedCodes = [];
  }, prevGen);
  const started = await page.evaluate(() => performance.now());
  await page.selectOption('#device', process.env.V80_BENCH_DEVICE || 'cpu');
  if (await page.isVisible('#audioMode')) await page.selectOption('#audioMode', process.env.V80_BENCH_AUDIO_MODE || 'cpu'); // V8.0 follows #device
  if (process.env.V80_BENCH_AC_MODE && await page.isVisible('#acMode')) await page.selectOption('#acMode', process.env.V80_BENCH_AC_MODE);
  if (process.env.V80_BENCH_AC_KERNEL) await page.selectOption('#acKernel', process.env.V80_BENCH_AC_KERNEL);
  if (process.env.V80_BENCH_GPU_SCHEDULE) await page.selectOption('#gpuSchedule', process.env.V80_BENCH_GPU_SCHEDULE);
   if (process.env.V80_BENCH_GPU_BATCH && process.env.V80_BENCH_DEVICE !== 'cpu') await page.selectOption('#batch59', process.env.V80_BENCH_GPU_BATCH);
  if (process.env.V80_BENCH_INCREMENTAL) await page.selectOption('#incremental72', process.env.V80_BENCH_INCREMENTAL);
  await page.fill('#line', caption);
  await page.click('#go', { timeout: GENERATION_TIMEOUT });
  try {
    await page.waitForFunction(isV8 => {
      const report = globalThis.__v80LastReport;
      const audio = document.querySelector('#r4 audio');
      const go = document.querySelector('#go');
      const freshAudio = Boolean(audio?.src && audio.src !== globalThis.__v80PrevAudioSrc);
      const freshReport = !isV8 || Boolean(report && report.generationId > globalThis.__v80PrevGenId);
      // Generate ended without a report: fail now rather than wait out the timeout.
      if (isV8 && globalThis.__v88LastStopState70 && !report) throw Error('Generate failed: ' + globalThis.__v88LastStopState70.status);
      return freshAudio && freshReport && Boolean(go && !go.disabled);
    }, mode === 'v8.0', { timeout: GENERATION_TIMEOUT });
  } catch (error) {
    const debug = await page.evaluate(() => ({
      status: document.querySelector('#status')?.textContent || '',
      goDisabled: document.querySelector('#go')?.disabled ?? null,
      audioSrc: Boolean(document.querySelector('#r4 audio')?.src),
      prevGenId: globalThis.__v80PrevGenId,
      report: globalThis.__v80LastReport ? { generationId: globalThis.__v80LastReport.generationId, total: globalThis.__v80LastReport.total } : null,
      body: document.body.innerText.slice(-500),
    }));
    throw Error(`${error.message}: ${JSON.stringify(debug)}`);
  }
  const state = await page.evaluate(async ({ start, isV8 }) => {
    clearInterval(globalThis.__v80BenchTimer);
    const audio = document.querySelector('#r4 audio, audio');
    const wav = audio?.src ? new Uint8Array(await fetch(audio.src).then(response => response.arrayBuffer())) : null;
    const digest = wav ? await crypto.subtle.digest('SHA-256', wav) : null;
    const pcmBytes = wav ? new DataView(wav.buffer).getUint32(40, true) : null;
    const m = performance.memory;
    const snap = globalThis.__v80RuntimeSnapshot?.() ?? null;
    const mem = globalThis.__v80BenchMem;
    let report = globalThis.__v80LastReport || null;
    const summary = document.querySelector('#summary')?.textContent || '';
    const smallText = document.querySelector('#r4 small')?.textContent || '';
    if (!report) {
      const parsed = {};
      for (const line of summary.split('\n')) {
        const match = line.match(/^(.*?)\s{2,}(n\/a|[-+]?[\d.]+)$/);
        if (match) parsed[match[1]] = match[2] === 'n/a' ? null : Number(match[2]);
      }
      const rt = smallText.match(/([\d.]+) s audio in ([\d.]+) s \(([\d.]+)[x×] real time\)/);
      const timing = {
        modelInitMS: parsed['Model initialization (outside total)'] ?? null,
        firstPCMMS: parsed['First PCM from Generate'] ?? null,
        firstOutputEstimateMS: parsed['First output estimate'] ?? null,
        speechOffsetMS: parsed['Speech offset in PCM'] ?? null,
        playbackRequested: true,
      };
      timing.firstAudioAfterInitMS = timing.firstPCMMS == null ? null : Math.max(0, timing.firstPCMMS - (timing.modelInitMS || 0));
      if (timing.firstOutputEstimateMS != null && timing.speechOffsetMS != null) timing.speechOutputEstimateMS = timing.firstOutputEstimateMS + timing.speechOffsetMS;
      report = {
        synthetic: true,
        source: 'baseline-v7.3-dom-summary',
        generationId: null,
        total: parsed['Total'] ?? (rt ? Number(rt[2]) * 1000 : null),
        audioSeconds: rt ? Number(rt[1]) : null,
        realTime: rt ? Number(rt[3]) : null,
        timing,
        profile: {
          prompt: parsed['Prompt backbone'] ?? null,
          generation: parsed['Frame backbone'] ?? null,
          acoustic: parsed['CPU acoustic inference'] ?? null,
          projections: parsed['Output projections'] ?? null,
          sampling: parsed['Token sampling'] ?? null,
          decoder: parsed['Decoder'] ?? null,
          embeddings: parsed['Prompt embeddings'] ?? null,
        },
      };
    }
    let legacyWasm = snap?.wasmMemoryBytes ?? 0;
    if (!legacyWasm) { try { legacyWasm = (typeof api !== 'undefined' && api?.memory?.buffer?.byteLength) || 0; } catch {} }
    let baselineCodes = null;
    let baselineStops = null;
    let baselineSegments = null;
    let baselineDecoderFrames = null;
    try {
      const captured = globalThis.__v80BaselineCodes;
      if (Array.isArray(captured) && captured.length) baselineCodes = Array.from(captured);
      const capturedStops = globalThis.__v80BaselineStops;
      if (Array.isArray(capturedStops) && capturedStops.length) baselineStops = Array.from(capturedStops);
      baselineSegments = Array.isArray(globalThis.__v80BaselineSegments) ? Array.from(globalThis.__v80BaselineSegments) : [];
      baselineDecoderFrames = Array.isArray(globalThis.__v80BaselineDecoderFrames) ? Array.from(globalThis.__v80BaselineDecoderFrames) : [];
      const generated = globalThis.__v80BaselineGeneratedCodes;
      if (Array.isArray(generated) && generated.length) baselineCodes = Array.from(generated);
      if (!baselineCodes) {
        const feed = typeof lastCodes !== 'undefined' ? lastCodes : null;
        const data = feed?.audio_codes?.data ?? feed?.data ?? null;
        if (data) baselineCodes = Array.from(data);
      }
    } catch {}
    const acousticCodes = report?.acousticCodes ?? baselineCodes ?? null;
    const stopFlags = report?.stopFlags
      ?? baselineStops
      ?? (report?.synthetic ? [/Frame limit reached/.test(smallText + '\n' + summary) ? false : true] : null);
    return {
      wallMS: performance.now() - start,
      freshAudio: Boolean(audio?.src && audio.src !== globalThis.__v80PrevAudioSrc),
      report,
      summary,
      samples: pcmBytes == null ? null : pcmBytes / 2,
      wavHash: digest ? Array.from(new Uint8Array(digest)).map(v => v.toString(16).padStart(2, '0')).join('') : null,
      acousticCodes,
      stopFlags,
      segmentTrace: report?.profile?.segmentTrace ?? report?.segmentTrace ?? baselineSegments,
      decoderFrameTrace: report?.profile?.decoderFrameTrace ?? report?.decoderFrameTrace ?? baselineDecoderFrames,
      generatedCodeCount: report?.profile?.acousticCodes?.length ?? baselineCodes?.length ?? null,
      acousticCodeFrames: acousticCodes ? acousticCodes.length / 16 : null,
      memory: {
        peakHeapBytes: mem.peakHeap,
        peakTotalHeapBytes: mem.peakTotal,
        peakWasmBytes: Math.max(mem.peakWasm, legacyWasm),
        peakCombinedBytes: mem.peakHeap + Math.max(mem.peakWasm, legacyWasm),
        finalWasmBytes: legacyWasm || null,
        finalUsedHeapBytes: m?.usedJSHeapSize ?? null,
        finalTotalHeapBytes: m?.totalJSHeapSize ?? null,
        heapLimitBytes: m?.jsHeapSizeLimit ?? null,
        samples: mem.samples,
      },
    };
  }, { start: started, isV8: mode === 'v8.0' });
  if (!state.report) throw Error(`No report for ${mode} ${token}`);
  if (!state.samples || !state.wavHash) throw Error(`No WAV output for ${mode} ${token}`);
  if (!Array.isArray(state.acousticCodes) || !state.acousticCodes.length || state.acousticCodes.length % 16 !== 0) {
    throw Error(`Missing or malformed acoustic codes for ${mode} ${token}: ${JSON.stringify({ length: state.acousticCodes?.length })}`);
  }
  if (!Array.isArray(state.stopFlags) || !state.stopFlags.length) {
    throw Error(`Missing stop flags for ${mode} ${token}`);
  }
  const report = state.report;
  if (mode === 'v8.0') {
    if (!(report.generationId >= 1) || !(report.total > 0) || !(report.audioSeconds > 0)) {
      throw Error(`V8.0 profile is incomplete or stale: ${JSON.stringify({ generationId: report.generationId, total: report.total, audioSeconds: report.audioSeconds })}`);
    }
    const profile = report.profile;
    if (!profile?.cpuScheduler84) throw Error('V8.0 profile is missing cpuScheduler84 telemetry');
    if (process.env.V88_UI_CONCURRENCY_PROBE === '1' && caption.split(/[.!?]+/).filter(x => x.trim()).length >= 2) {
      const plan = profile.cpuScheduler84;
      const lanes = Number(plan.lanes), parallel = Boolean(plan.parallel);
      const segments = Number(report.segments);
      const codeCount = report.acousticCodes?.length ?? 0;
      if (lanes !== 1 || parallel || segments < 2 || codeCount <= 0 || codeCount % 16 !== 0 || report.stopFlags?.length !== segments) {
        throw Error(`Unsafe or incomplete CPU sentence concurrency probe: ${JSON.stringify({ lanes, parallel, segments, frames: report.frames, acousticCodes: report.acousticCodes?.length, stopFlags: report.stopFlags?.length })}`);
      }
      report.profile.uiConcurrencyProbe88 = { requestedSentenceWidth: Math.max(1, Math.min(8, Number(process.env.V88_UI_SENTENCE_WIDTH) || 4)), observedLanes: lanes, observedParallel: parallel, segments,
        codeCount, orderedOutputs: report.stopFlags.length === segments, safeSerialFallback: true };
    }
    if (!profile?.acousticKernel83) throw Error('V8.0 profile is missing acousticKernel83 telemetry');
    if (process.env.V80_BENCH_DEVICE === 'cpu' && !profile?.cpuRuntime) throw Error('V8.0 CPU profile is missing cpuRuntime telemetry');
    if (report.timing?.firstPCMMS == null) throw Error('V8.0 report is missing first-audio timing');
  } else {
    if (!(report.total > 0) || !(report.audioSeconds > 0)) throw Error('Baseline report is missing synthesis/audio timing');
    if (report.timing?.firstPCMMS == null) throw Error('Baseline report is missing first-audio timing');
  }
  return { ...state, pageToken: token, run: null };
}

const PRODUCTION_WORKER = process.env.V88_PRODUCTION_WORKER === '1';
const sameRun = (a, b) => a.samples === b.samples && a.wavHash === b.wavHash &&
  JSON.stringify(a.acousticCodes) === JSON.stringify(b.acousticCodes) && JSON.stringify(a.stopFlags) === JSON.stringify(b.stopFlags);
// Which path really produced each sentence. Parity alone cannot show this,
// because a silent serial fallback is also exact.
function workerDispatch(run) {
  const trace = run.report?.profile?.segmentTrace ?? [];
  return { segments: trace.length, workerSegments: trace.filter(x => x.worker === true).length,
    fallback: run.report?.profile?.sentenceWorkerFallback ?? null,
    initMS: trace.reduce((n, x) => n + (x.initMS || 0), 0), synthesisMS: run.report?.total ?? null,
    resources: trace.filter(x => x.worker).at(-1)?.workerResources ?? null };
}
function allWorker(run) {
  const d = workerDispatch(run);
  return d.segments > 0 && d.workerSegments === d.segments && d.fallback === null;
}

// Drives the production UI dispatch itself: Generate and Stop clicks only.
async function productionWorkerProbe(page, baseURL, mode, caption, cold, diagnostics) {
  let prevGen = cold.report.generationId;
  const setFlag = on => page.evaluate(value => { globalThis.V88_PRODUCTION_WORKER = value; }, on);
  const setFault = name => page.evaluate(value => fetch('/__worker_fault?name=' + value).then(() => {}), name);
  const generate = async label => {
    const run = await runGeneration(page, baseURL, mode, caption, `production-worker-${label}-${Date.now()}`, prevGen);
    prevGen = run.report.generationId;
    return run;
  };
  await setFlag(false);
  const serial = await generate('serial-reference');
  const reference = { ...workerDispatch(serial), exactToCold: sameRun(serial, cold) };
  await setFlag(true);

  const parts = new Set((process.env.V88_PRODUCTION_PARTS || 'stop,fault,pairs').split(','));
  const cancellations = [];
  if (parts.has('stop')) for (const [stage, trigger] of [['init', 'Starting isolated CPU worker'], ['run', 'Generating in isolated CPU worker']]) {
    const before = await page.evaluate(({ trigger }) => {
      const status = document.querySelector('#status'), stop = document.querySelector('#stop');
      const probe = globalThis.__v88StopProbe = { stoppedAt: null, readyAt: null, later: [] };
      const observer = globalThis.__v88StopObserver = new MutationObserver(() => {
        if (probe.stoppedAt != null) probe.later.push(status.textContent);
        else if (status.textContent === trigger && !stop.hidden) { probe.stoppedAt = performance.now(); stop.click(); }
        if (probe.stoppedAt != null && probe.readyAt == null && status.textContent === 'Generation stopped.') probe.readyAt = performance.now();
      });
      observer.observe(status, { childList: true, characterData: true, subtree: true });
      globalThis.__v80LastReport = null;
      globalThis.__v88LastStopState70 = null;
      const audio = document.querySelector('#r4 audio')?.src || '';
      document.querySelector('#go').click();
      return audio;
    }, { trigger });
    await page.waitForFunction(() => globalThis.__v88LastStopState70 && !document.querySelector('#go').disabled, null, { timeout: 180000 });
    await page.waitForTimeout(1000); // a silent serial completion would show up here
    const outcome = await page.evaluate(() => {
      globalThis.__v88StopObserver.disconnect();
      const p = globalThis.__v88StopProbe;
      return { stopClicked: p.stoppedAt != null, stopToStoppedMS: p.readyAt == null ? null : p.readyAt - p.stoppedAt, statusesAfterStop: p.later,
        state: globalThis.__v88LastStopState70, completed: Boolean(globalThis.__v80LastReport), audio: document.querySelector('#r4 audio')?.src || '', stopHidden: document.querySelector('#stop').hidden };
    });
    const audioUnchanged = outcome.audio === before; delete outcome.audio;
    const recovery = await generate(`recovery-${stage}`);
    const recovered = { ...workerDispatch(recovery), exact: sameRun(recovery, cold) };
    cancellations.push({ stage, ...outcome, audioUnchanged, recovery: recovered,
      passed: outcome.stopClicked && outcome.stopToStoppedMS != null && outcome.state.cancelled && outcome.state.status === 'Generation stopped.' &&
        !outcome.completed && audioUnchanged && outcome.stopHidden && !outcome.statusesAfterStop.some(x => /serial/i.test(x)) && recovered.exact && allWorker(recovery) });
  }

  const faults = [];
  const requestedFaults = (process.env.V88_PRODUCTION_FAULTS || '').split(',').filter(Boolean);
  if (parts.has('fault')) for (const name of Object.keys(WORKER_FAULTS)) {
    if (requestedFaults.length && !requestedFaults.includes(name)) continue;
    if (name === 'second-run' && reference.segments < 2) { faults.push({ name, passed: false, error: 'caption has a single segment' }); continue; }
    const consoleAt = diagnostics.consoleErrors.length, requestsAt = diagnostics.failedRequests.length;
    await setFault(name);
    let run;
    try { run = await generate(`fault-${name}`); } finally { await setFault('none'); }
    // Only the errors this fault provoked are expected, and they are kept here.
    const expectedErrors = { console: diagnostics.consoleErrors.splice(consoleAt), requests: diagnostics.failedRequests.splice(requestsAt) };
    const dispatch = workerDispatch(run), exact = sameRun(run, cold);
    faults.push({ name, ...dispatch, resources: undefined, exact, expectedErrors,
      passed: exact && Boolean(dispatch.fallback) && dispatch.workerSegments === (name === 'second-run' ? 1 : 0) });
  }

  const pairs = [];
  const pairCount = !parts.has('pairs') ? 0 : Math.max(0, Math.min(20, Math.floor(Number(process.env.V88_PRODUCTION_PAIRS) || 0)));
  for (let i = 0; i < pairCount; i++) {
    const order = i % 2 ? [true, false] : [false, true], pair = { order: order.map(on => on ? 'worker' : 'serial') };
    for (const on of order) {
      await setFlag(on);
      const run = await generate(`pair-${i}-${on ? 'worker' : 'serial'}`);
      pair[on ? 'worker' : 'serial'] = { ...workerDispatch(run), wallMS: run.wallMS, exact: sameRun(run, cold), dispatched: on ? allWorker(run) : workerDispatch(run).workerSegments === 0 };
    }
    pair.synthesisSpeedup = pair.serial.synthesisMS / pair.worker.synthesisMS;
    pair.speedupExcludingWorkerInit = pair.serial.synthesisMS / (pair.worker.synthesisMS - pair.worker.initMS);
    pairs.push(pair);
  }
  await setFlag(true);
  const probe = { parts: [...parts], coldDispatch: workerDispatch(cold), reference, cancellations, faults, pairs,
    medianSynthesisSpeedup: median(pairs.map(x => x.synthesisSpeedup)), medianSpeedupExcludingWorkerInit: median(pairs.map(x => x.speedupExcludingWorkerInit)) };
  probe.passed = allWorker(cold) && reference.exactToCold && reference.workerSegments === 0 && cancellations.every(x => x.passed) &&
    faults.every(x => x.passed) && pairs.every(x => x.serial.exact && x.worker.exact && x.serial.dispatched && x.worker.dispatched);
  return { probe, prevGen };
}

async function benchmarkPage(page, baseURL, mode, caption, runCount = RUNS, diagnostics = { consoleErrors: [], failedRequests: [] }) {
  const pageOpenStart = Date.now();
  const coldToken = `${mode}-cold-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  await page.goto(`${baseURL}/index.html?bench=${coldToken}`, { waitUntil: 'load' });
  await waitReady(page);
  if (mode === 'v8.0' && process.env.V88_UI_CONCURRENCY_PROBE === '1') {
    await page.selectOption('#device', 'cpu');
    if (await page.isVisible('#audioMode')) await page.selectOption('#audioMode', 'cpu'); // V8.0 follows #device
    const requestedWidth = Math.max(1, Math.min(8, Number(process.env.V88_UI_SENTENCE_WIDTH) || 4));
    await page.selectOption('#sentences69', String(requestedWidth));
  }
  const pageReadyMS = Date.now() - pageOpenStart;
  if (mode === 'v8.0') {
    const available = await page.evaluate(() => ({
      scheduler: Boolean(globalThis.V84CpuScheduler),
      kernel: Boolean(globalThis.V83AcousticKernel),
      sentenceLanes: Boolean(globalThis.V88SentenceLanes),
      isolated: globalThis.crossOriginIsolated,
    }));
    if (!available.scheduler || !available.kernel || !available.sentenceLanes) {
      throw Error(`V8.5 required scripts missing: ${JSON.stringify(available)}`);
    }
  }
  const cold = await runGeneration(page, baseURL, mode, caption, coldToken, 0);
  cold.coldPageReadyMS = pageReadyMS;
  cold.coldCompleteMS = Date.now() - pageOpenStart;
  let sentenceWorkerStateProbe88 = null;
  if (mode === 'v8.0' && process.env.V88_WORKER_STATE_PROBE === '1') {
    sentenceWorkerStateProbe88 = await page.evaluate(async ({ caption, moduleUrl, repeats, workerCount }) => {
      const worker = new Worker(new URL('sentence-worker88.js', location.href));
      const workers = [worker];
      const objectUrls = [];
      const blobUrl = (data, type = 'application/octet-stream') => { const url = URL.createObjectURL(new Blob([data], { type })); objectUrls.push(url); return url; };
      const waitFor = (target, types, timeout = 300000) => new Promise((resolve, reject) => {
        const timer = setTimeout(() => { target.removeEventListener('message', onMessage); reject(Error(`worker probe timeout waiting for ${types.join('/')}`)); }, timeout);
        const onMessage = event => { if (!types.includes(event.data?.type)) return; clearTimeout(timer); target.removeEventListener('message', onMessage); resolve(event.data); };
        target.addEventListener('message', onMessage);
      });
      try {
        const [heads, mixed, acoustic, decoder, ortSource, mjsSource, wasm] = await Promise.all(['heads','mixed','acoustic','decoder','ort','mjs','wasm'].map(name => bytes(name)));
        const manifest = {
          'backbone.wasm': blobUrl(Uint8Array.from(atob(SIMD_BINARY), c => c.charCodeAt(0))),
          'heads.bin': blobUrl(heads[1]), 'mixed.bin': blobUrl(mixed[1]),
          'acoustic.onnx': blobUrl(acoustic[1]), 'decoder.onnx': blobUrl(decoder[1]), 'ort.wasm': blobUrl(wasm[1]),
        };
        const ortModuleUrl = blobUrl(ortSource[1], 'text/javascript');
        const ortMjsUrl = blobUrl(mjsSource[1], 'text/javascript');
        const text = document.querySelector('#line').value;
        const reading = originalReading(text), phonemes = reading.chunks[0];
        const voiceName = document.querySelector('#voice').value;
        const seed = Number(document.querySelector('#seed').value) >>> 0;
        const temperature = Number(document.querySelector('#temp').value);
        const repeatCount = Math.max(1, Math.min(10, Number(repeats) || 1));
        const config = { ortModuleUrl, ortMjsUrl, ortWasm: manifest['ort.wasm'], bits: 4,
          vocab: tokenizer.vocab, merges: tokenizer.merges,
          voiceAnchor: Float32Array.from(voices[voiceName][0]), voiceCodes: voices[voiceName][1].map(row => Array.from(row)), seed, temperature,
          mixedMetadata: mixed[0] };
        worker.postMessage({ type: 'INIT', moduleUrl: new URL(moduleUrl, location.href).href, assets: manifest, config });
        const ready = await waitFor(worker, ['READY','ERROR']);
        if (ready.type !== 'READY') throw Error(`worker init failed: ${ready.error}`);
      const concurrentCount = Math.max(1, Math.min(2, Number(workerCount) || 1));
        for (let i = 1; i < concurrentCount; i++) {
          const peer = new Worker(new URL('sentence-worker88.js', location.href));
          workers.push(peer);
          peer.postMessage({ type: 'INIT', moduleUrl: new URL(moduleUrl, location.href).href, assets: manifest, config });
          const peerReady = await waitFor(peer, ['READY','ERROR']);
          if (peerReady.type !== 'READY') throw Error(`worker ${i} init failed: ${peerReady.error}`);
        }
        const cancellationId = `cancel-${Date.now()}`;
        const started = waitFor(worker, ['START','ERROR']);
        worker.postMessage({ type: 'RUN', jobId: cancellationId, index: 0, job: { phonemes, seed, temperature } });
        const startMessage = await started;
        if (startMessage.type !== 'START') throw Error(`worker cancellation job did not start: ${startMessage.error}`);
        const cancelAt = performance.now();
        const cancelledMessage = waitFor(worker, ['CANCELLED','ERROR']);
        worker.postMessage({ type: 'CANCEL', jobId: cancellationId });
        const cancellation = await cancelledMessage;
        if (cancellation.type !== 'CANCELLED' || cancellation.jobId !== cancellationId) throw Error(`worker cancellation failed: ${JSON.stringify(cancellation)}`);
        const recoveryId = `recovery-${Date.now()}`;
        const recovered = waitFor(worker, ['RESULT','ERROR','CANCELLED']);
        worker.postMessage({ type: 'RUN', jobId: recoveryId, index: 1, job: { phonemes, seed, temperature } });
        const result = await recovered;
        if (result.type !== 'RESULT') throw Error(`worker run failed: ${result.error ?? result.type}`);
        const repeated = [];
        for (let i = 1; i < repeatCount; i++) {
          const jobId = `repeat-${i}-${Date.now()}`;
          const t0 = performance.now(), response = waitFor(worker, ['RESULT','ERROR','CANCELLED']);
          worker.postMessage({ type: 'RUN', jobId, index: i + 1, job: { phonemes, seed, temperature } });
          const value = await response;
          if (value.type !== 'RESULT') throw Error(`worker repeat failed: ${value.error ?? value.type}`);
          repeated.push({ index: value.index, exactCodes: value.codes.length === result.codes.length && value.codes.every((code, n) => code === result.codes[n]),
            exactPCM: value.pcm.length === result.pcm.length && value.pcm.every((sample, n) => Object.is(sample, result.pcm[n])), elapsedMS: performance.now() - t0, resources: value.resources });
        }
        const concurrent = [];
        if (concurrentCount > 1) {
          const parallelRounds = Math.max(1, Math.min(5, Number(repeats) || 1));
          for (let round = 0; round < parallelRounds; round++) {
            const startedAt = performance.now();
            const pending = workers.map((target, i) => {
              const jobId = `parallel-${round}-${i}-${Date.now()}`;
              const response = waitFor(target, ['RESULT','ERROR','CANCELLED']);
              target.postMessage({ type: 'RUN', jobId, index: round * concurrentCount + i + 10, job: { phonemes, seed, temperature } });
              return response;
            });
            const results = await Promise.all(pending);
            concurrent.push({ round, elapsedMS: performance.now() - startedAt, workers: results.map(value => ({ index: value.index, result: value.type,
              exactCodes: value.type === 'RESULT' && value.codes.length === result.codes.length && value.codes.every((code, n) => code === result.codes[n]),
              exactPCM: value.type === 'RESULT' && value.pcm.length === result.pcm.length && value.pcm.every((sample, n) => Object.is(sample, result.pcm[n])), resources: value.resources })) });
          }
        }
        profile = { generation: 0, prompt: 0, acoustic: 0, projections: 0, sampling: 0, calls: [], jointFrames: 0, acousticGPUFrames: 0, jointCalls: [], acousticCalls: [], decoderRuns: [], acousticCodes: [], stopFlags: [], cpu: { phases: {} } };
        const reference = await speak(phonemes, voiceName, seed, temperature, () => {}, () => false, null, null);
        const referenceProfile = profile;
        const profileCodes = referenceProfile.acousticCodes;
        const codeExact = Array.isArray(profileCodes) && profileCodes.length === result.codes.length && profileCodes.every((code, i) => code === result.codes[i]);
        const pcmExact = reference.y.length === result.pcm.length && reference.y.every((sample, i) => Object.is(sample, result.pcm[i]));
        return { initialized: true, cancellationAcknowledged: true, cancellationLatencyMS: performance.now() - cancelAt,
          recoveryExact: codeExact && pcmExact && Boolean(referenceProfile.stopFlags?.at(-1)) === result.ended,
          codeExact, stopExact: Boolean(referenceProfile.stopFlags?.at(-1)) === result.ended,
          pcmExact, workerFrames: result.codes.length / 16, workerCodes: result.codes.length,
          referenceCodes: profileCodes?.length ?? null, workerSamples: result.pcm.length, referenceSamples: reference.y.length,
          workerEnded: result.ended, referenceEnded: referenceProfile.stopFlags?.at(-1) ?? null,
          workerResources: result.resources, repeatedJobs: repeated, concurrentWorkers: concurrent };
      } finally {
        for (const target of workers) { target.postMessage({ type: 'CLOSE' }); target.terminate(); }
        for (const url of objectUrls) URL.revokeObjectURL(url);
      }
    }, { caption, moduleUrl: 'sentence-state-worker88.mjs', repeats: Math.max(1, Math.min(10, Number(process.env.V88_WORKER_REPEATS) || 1)), workerCount: Number(process.env.V88_WORKER_COUNT) || 1 });
    const concurrentOk = sentenceWorkerStateProbe88.concurrentWorkers.every(round => round.workers.every(value => value.result === 'RESULT' && value.exactCodes && value.exactPCM));
    const resourcesValid = resource => resource && resource.knownBytesAreLowerBound === true &&
      Number.isFinite(resource.assetBytes) && resource.assetBytes > 0 &&
      Number.isFinite(resource.wasmBytes) && resource.wasmBytes > 0 &&
      Number.isFinite(resource.lastPcmBytes) && resource.lastPcmBytes > 0 &&
      Number.isFinite(resource.knownResidentBytes) && resource.knownResidentBytes >= resource.assetBytes + resource.wasmBytes + resource.lastPcmBytes &&
      resource.ortHeapObservable === false && resource.ortHeapBytes === null;
    const workerResourcesValid = resourcesValid(sentenceWorkerStateProbe88.workerResources) &&
      sentenceWorkerStateProbe88.concurrentWorkers.every(round => round.workers.every(value => resourcesValid(value.resources)));
    const requestedRepeats = Math.max(1, Math.min(10, Number(process.env.V88_WORKER_REPEATS) || 1));
    const repeatedOk = sentenceWorkerStateProbe88.repeatedJobs.length === requestedRepeats - 1 &&
      sentenceWorkerStateProbe88.repeatedJobs.every(value => value.exactCodes && value.exactPCM && resourcesValid(value.resources));
    if (!sentenceWorkerStateProbe88.initialized || !sentenceWorkerStateProbe88.cancellationAcknowledged || !sentenceWorkerStateProbe88.recoveryExact || !sentenceWorkerStateProbe88.codeExact || !sentenceWorkerStateProbe88.stopExact || !sentenceWorkerStateProbe88.pcmExact || !concurrentOk || !workerResourcesValid || !repeatedOk) {
      throw Error(`Worker sentence-state exact parity failed: ${JSON.stringify(sentenceWorkerStateProbe88)}`);
    }
  }
  let uiCancelRecoveryProbe = null;
  if (mode === 'v8.0' && process.env.V88_UI_CANCEL_PROBE === '1') {
    await page.selectOption('#device', 'cpu');
    if (await page.isVisible('#audioMode')) await page.selectOption('#audioMode', 'cpu'); // V8.0 follows #device
    await page.fill('#line', caption);
    const cancelStart = await page.evaluate(() => {
      globalThis.__v88CancelProbe = { startedAt: performance.now(), stopSeenAt: null, peakHeap: 0, peakWasm: 0, samples: 0 };
      clearInterval(globalThis.__v88CancelProbeTimer);
      globalThis.__v88CancelProbeTimer = setInterval(() => {
        const s = globalThis.__v88CancelProbe, m = performance.memory;
        const wasm = globalThis.__v80RuntimeSnapshot?.().wasmMemoryBytes || 0;
        s.peakHeap = Math.max(s.peakHeap, m?.usedJSHeapSize || 0);
        s.peakWasm = Math.max(s.peakWasm, wasm);
        s.samples++;
      }, 25);
      const stop = document.querySelector('#stop');
      const status = document.querySelector('#status');
      globalThis.__v88CancelObserver = new MutationObserver(() => {
        const s = globalThis.__v88CancelProbe;
        const progress = status.textContent.match(/^Generating · (\d+) frames$/);
        if (progress && Number(progress[1]) >= 1 && !s.stopClicked && document.querySelector('#go')?.disabled && !stop.hidden) {
          const m = performance.memory, wasm = globalThis.__v80RuntimeSnapshot?.().wasmMemoryBytes || 0;
          s.peakHeap = Math.max(s.peakHeap, m?.usedJSHeapSize || 0);
          s.peakWasm = Math.max(s.peakWasm, wasm);
          s.samples++;
          s.stopSeenAt = performance.now();
          s.stopClicked = true;
          stop.click();
        }
      });
      globalThis.__v88CancelObserver.observe(status, { childList: true, characterData: true, subtree: true });
      document.querySelector('#go').click();
      return globalThis.__v88CancelProbe.startedAt;
    });
    try {
      await page.waitForFunction(() => !document.querySelector('#go')?.disabled && document.querySelector('#stop')?.hidden && globalThis.__v88CancelProbe?.stopClicked === true && globalThis.__v88LastStopState70?.cancelled === true && globalThis.__v88LastStopState70?.status === 'Generation stopped.', null, { timeout: 60000 });
    } catch (error) {
      const state = await page.evaluate(() => ({ status: document.querySelector('#status')?.textContent, goDisabled: document.querySelector('#go')?.disabled, stopHidden: document.querySelector('#stop')?.hidden, probe: globalThis.__v88CancelProbe, stopState: globalThis.__v88LastStopState70 }));
      throw Error(`UI cancellation did not settle: ${error.message}; ${JSON.stringify(state)}`);
    }
    const cancelled = await page.evaluate(() => {
      clearInterval(globalThis.__v88CancelProbeTimer);
      globalThis.__v88CancelObserver?.disconnect();
      const s = globalThis.__v88CancelProbe;
      return { status: document.querySelector('#status')?.textContent || '', elapsedMS: performance.now() - s.startedAt,
        stopObserved: s.stopSeenAt != null, stopClicked: s.stopClicked === true, stopClickSkipped: s.stopClickSkipped === true, stopToReadyMS: s.stopSeenAt == null ? null : performance.now() - s.stopSeenAt,
        goEnabled: !document.querySelector('#go')?.disabled, stopHidden: document.querySelector('#stop')?.hidden,
        resourcePeak: { heapBytes: s.peakHeap, wasmBytes: s.peakWasm, samples: s.samples } };
    });
    const recovery = await runGeneration(page, baseURL, mode, caption, `${mode}-ui-cancel-recovery-${Date.now()}`, cold.report.generationId);
    const exactRecovery = recovery.wavHash === cold.wavHash && JSON.stringify(recovery.acousticCodes) === JSON.stringify(cold.acousticCodes) && JSON.stringify(recovery.stopFlags) === JSON.stringify(cold.stopFlags) && recovery.samples === cold.samples;
    uiCancelRecoveryProbe = { cancelled, recovery: { generationId: recovery.report.generationId, samples: recovery.samples, wavHash: recovery.wavHash,
      acousticCodeCount: recovery.acousticCodes?.length ?? 0, stopFlags: recovery.stopFlags }, exactRecovery,
      passed: cancelled.stopObserved && cancelled.status.includes('Generation stopped') && cancelled.goEnabled && cancelled.stopHidden && cancelled.resourcePeak.samples > 0 && exactRecovery };
  }
  let sentenceStateProbe=null;
  if(mode==='v8.0'&&process.env.V88_STATE_PROBE==='1'){
    sentenceStateProbe=await page.evaluate(async({expectedCodes,caption})=>{
      if(typeof globalThis.__v88CreateSentenceState!=='function')throw Error('sentence-state factory unavailable');
      const states=await Promise.all([globalThis.__v88CreateSentenceState(4,'cpu'),globalThis.__v88CreateSentenceState(4,'cpu')]);
      const [a,b]=states;
      const owned=a.stateOwner!==b.stateOwner&&a.backbone.stateOwner!==b.backbone.stateOwner&&a.backbone.stateOwner.memory!==b.backbone.stateOwner.memory&&a.acoustic!==b.acoustic&&a.decoder!==b.decoder&&a.histories!==b.histories;
      a.resetSampling(23);b.resetSampling(23);
      const randomEqual=a.random()===b.random();a.histories[0].push(123);
      const historiesIndependent=b.histories[0].length===0;
      let ka=null,kb=null;
      for(let pos=0;pos<2;pos++){
        const embed=new Float32Array((pos?1:2)*768);for(let i=0;i<embed.length;i++)embed[i]=Math.sin((i+pos)*.017)*.03;
        const positions=pos?[1n]:[0n,1n];
        const [ra,rb]=await Promise.all([a.acousticStep(embed,positions,ka),b.acousticStep(embed,positions,kb)]);
        ka=ra.kv;kb=rb.kv;
      }
      const kvPrivate=ka.k!==kb.k&&ka.v!==kb.v&&ka.k.data.buffer!==kb.k.data.buffer&&ka.k.data.every((x,i)=>Object.is(x,kb.k.data[i]))&&ka.v.data.every((x,i)=>Object.is(x,kb.v.data[i]));
      const kvDims=ka.k.dims.join(',')===kb.k.dims.join(',');
      const codes=new Int32Array(16);codes.fill(1);
      const feed={audio_codes:new ort.Tensor('int32',codes,[1,1,16]),audio_code_lengths:new ort.Tensor('int32',Int32Array.of(1),[1])};
      const [da,db]=await Promise.all([a.decode(feed),b.decode(feed)]);
      const decoderEqual=da.audio.data.length===db.audio.data.length&&da.audio.data.every((x,i)=>Object.is(x,db.audio.data[i]));
      const voice=document.getElementById('voice').value,seed=Number(document.getElementById('seed').value),temp=Number(document.getElementById('temp').value);
      // Production calls speak() on read()'s phoneme chunks, not the raw UI
      // caption. Preserve that text normalization and exact chunk boundary.
      const ph=originalReading(caption,document.getElementById('dict').value).chunks[0];
      const [anchor,voiceCodes]=voices[voice],tokens=[16,3,...tokenize(ph),4],input=prompt(ph,voice,tokens);
      const productionHidden=await backbone.run(input,0),candidateHidden=await a.backbone.run(input,0);
      let backboneMaxAbs=0,backboneFirstDiff=-1;for(let i=0;i<productionHidden.length;i++){const d=Math.abs(productionHidden[i]-candidateHidden[i]);if(d>backboneMaxAbs)backboneMaxAbs=d;if(backboneFirstDiff<0&&d!==0)backboneFirstDiff=i;}
      // Re-run the exact production sentence function under the captured UI
      // settings, so its frame loop and termination flag are the reference.
      profile={generation:0,prompt:0,acoustic:0,projections:0,sampling:0,calls:[],jointFrames:0,acousticGPUFrames:0,jointCalls:[],acousticCalls:[],decoderRuns:[],acousticCodes:[],stopFlags:[],cpu:{phases:{}}};
      globalThis.__v88ProductionAcousticTrace={steps:[]};globalThis.__v88ProductionDrawTrace={values:[]};
      const actualResult=await speak(ph,voice,seed,temp,()=>{},()=>false,null,null);
      const productionEnded=Boolean(profile.stopFlags.at(-1));
      const productionReplayCodes=Array.from(profile.acousticCodes);
      const productionFrames=productionReplayCodes.length/16;
      const productionCodes=productionReplayCodes.slice(0,16),productionEnd=productionEnded;
      const productionTrace=globalThis.__v88ProductionAcousticTrace,productionDrawTrace=globalThis.__v88ProductionDrawTrace;globalThis.__v88ProductionAcousticTrace=null;globalThis.__v88ProductionDrawTrace=null;
      profile=null;
      globalThis.__v88CandidateAcousticTrace={steps:[]};
      const candidateFrame=await a.frame(input,0,temp);
      const candidateTrace=globalThis.__v88CandidateAcousticTrace;globalThis.__v88CandidateAcousticTrace=null;
      const productionPickOnCandidate=pick(Float32Array.from(candidateTrace.steps[0].scores),[],()=>candidateTrace.steps[0].draw,temp);
      const candidatePickOnProduction=pick(Float32Array.from(productionTrace.steps[0].scores),[],()=>productionTrace.steps[0].draw,temp);
      const firstFrameDiff=productionCodes.findIndex((code,i)=>code!==candidateFrame.codes[i]);
      const synthA=await a.synthesize(ph,voice,seed,temp,()=>false);
      const synthB=await b.synthesize(ph,voice,seed,temp,()=>false);
      const sentenceCodesEqual=JSON.stringify(synthA.frames)===JSON.stringify(synthB.frames)&&synthA.ended===synthB.ended;
      const candidateFlat=synthA.frames.flat();
      const productionCodesEqual=Array.isArray(expectedCodes)&&JSON.stringify(candidateFlat)===JSON.stringify(expectedCodes);
      let codeValueDiff=-1,expectedAtDiff=null,candidateAtDiff=null;
      if(Array.isArray(expectedCodes))for(let i=0;i<Math.min(candidateFlat.length,expectedCodes.length);i++)if(candidateFlat[i]!==expectedCodes[i]){codeValueDiff=i;expectedAtDiff=expectedCodes[i];candidateAtDiff=candidateFlat[i];break;}
      const sentenceAudioEqual=synthA.y.length===synthB.y.length&&synthA.y.every((x,i)=>Object.is(x,synthB.y[i]));
      const productionAudioEqual=actualResult.y?.length===synthA.y.length&&actualResult.y.every((x,i)=>Object.is(x,synthA.y[i]));
      const sentenceSamples=synthA.y.length;
      const parityRuns=[];
      for(let run=1;run<=5;run++){
        // Match the benchmark's profiled CPU path on every production replay.
        profile={generation:0,prompt:0,acoustic:0,projections:0,sampling:0,calls:[],jointFrames:0,acousticGPUFrames:0,jointCalls:[],acousticCalls:[],decoderRuns:[],acousticCodes:[],stopFlags:[],cpu:{phases:{}}};
        const productionRun=await speak(ph,voice,seed,temp,()=>{},()=>false,null,null);
        const productionRunCodes=Array.from(profile.acousticCodes),productionRunStop=Boolean(profile.stopFlags.at(-1));
        profile=null;
        const [candidateRun,peerRun]=await Promise.all([a.synthesize(ph,voice,seed,temp,()=>false),b.synthesize(ph,voice,seed,temp,()=>false)]);
        const candidateRunCodes=candidateRun.frames.flat();
        const peerRunCodes=peerRun.frames.flat();
        const pcmExact=productionRun.y.length===candidateRun.y.length&&productionRun.y.every((x,i)=>Object.is(x,candidateRun.y[i]));
        const peerPcmExact=productionRun.y.length===peerRun.y.length&&productionRun.y.every((x,i)=>Object.is(x,peerRun.y[i]));
        parityRuns.push({run,frames:candidateRun.frames.length,peerFrames:peerRun.frames.length,productionFrames:productionRunCodes.length/16,codesExact:JSON.stringify(productionRunCodes)===JSON.stringify(candidateRunCodes),peerCodesExact:JSON.stringify(productionRunCodes)===JSON.stringify(peerRunCodes),stopExact:productionRunStop===candidateRun.ended&&productionRunStop===peerRun.ended,productionSamples:productionRun.y.length,candidateSamples:candidateRun.y.length,peerSamples:peerRun.y.length,pcmExact,peerPcmExact});
      }
      const fiveWarmParity=parityRuns.length===5&&parityRuns.every(r=>r.codesExact&&r.peerCodesExact&&r.stopExact&&r.pcmExact&&r.peerPcmExact);
      const coordinator=globalThis.V88SentenceLanes.create({lanes:2,makeLane:async i=>({...states[i],run:item=>states[i].synthesize(item.ph,voice,item.seed,temp,()=>false)})});
      await coordinator.init();
      const items=[0,1].map(i=>({ph,seed:(seed+i)>>>0}));
      const scheduled=await coordinator.run(items,{serial:async item=>speak(item.ph,voice,item.seed,temp,()=>{},()=>false,null,null)});
      const serialExpected=[];
      for(const item of items){
        profile={generation:0,prompt:0,acoustic:0,projections:0,sampling:0,calls:[],jointFrames:0,acousticGPUFrames:0,jointCalls:[],acousticCalls:[],decoderRuns:[],acousticCodes:[],stopFlags:[],cpu:{phases:{}}};
        const result=await speak(item.ph,voice,item.seed,temp,()=>{},()=>false,null,null);
        serialExpected.push({codes:Array.from(profile.acousticCodes),stop:Boolean(profile.stopFlags.at(-1)),y:result.y});profile=null;
      }
      const coordinatorParity=scheduled.results.length===serialExpected.length&&scheduled.results.every((got,i)=>got.ended===serialExpected[i].stop&&JSON.stringify(got.frames.flat())===JSON.stringify(serialExpected[i].codes)&&got.y.length===serialExpected[i].y.length&&got.y.every((x,k)=>Object.is(x,serialExpected[i].y[k])));
      await coordinator.close();
      const vectorDiff=(x,y)=>{if(!x||!y)return null;let maxAbs=0,first=-1;for(let i=0;i<Math.min(x.length,y.length);i++){const d=Math.abs(x[i]-y[i]);if(d>maxAbs)maxAbs=d;if(first<0&&d!==0)first=i;}return{lengthA:x.length,lengthB:y.length,maxAbs,first};};
      const acousticDiff=Array.from({length:Math.min(productionTrace.steps.length,candidateTrace.steps.length)},(_,i)=>({step:i,input:vectorDiff(productionTrace.steps[i].input,candidateTrace.steps[i].input),hidden:vectorDiff(productionTrace.steps[i].hidden,candidateTrace.steps[i].hidden),scores:vectorDiff(productionTrace.steps[i].scores,candidateTrace.steps[i].scores),productionCode:productionTrace.steps[i].code,candidateCode:candidateTrace.steps[i].code}));
      await Promise.all(states.map(s=>s.close()));
      const productionReplayFlat=productionReplayCodes;
      return {owned,randomEqual,historiesIndependent,kvPrivate,kvDims,decoderEqual,decoderSamples:da.audio.data.length,backboneMaxAbs,backboneFirstDiff,productionFrame:{codes:productionCodes,end:productionEnded},candidateFrame,firstFrameDiff,productionPickOnCandidate,candidatePickOnProduction,traceSteps:{production:productionTrace.steps.length,candidate:candidateTrace.steps.length},acousticDiff,productionDraws:productionDrawTrace.values,candidateDraws:Array.from({length:32},(_,i)=>{a.resetSampling(seed);let x;for(let k=0;k<=i;k++)x=a.random();return x}),productionReplay:{frames:productionFrames,ended:productionEnded,codeValues:productionReplayFlat.length,productionSamples:actualResult.y?.length??null,exactCaptured:JSON.stringify(productionReplayFlat)===JSON.stringify(expectedCodes),exactCandidate:JSON.stringify(productionReplayFlat)===JSON.stringify(candidateFlat)},fiveWarmParity,parityRuns,coordinatorParity,coordinatorFailures:scheduled.failures,scheduledLanes:coordinator.laneCount,sentenceCodesEqual,productionCodesEqual,codeValueDiff,expectedAtDiff,candidateAtDiff,candidateFrames:synthA.frames.length,candidateStop:synthA.ended,productionCodeValues:expectedCodes?.length??null,productionAudioEqual,sentenceAudioEqual,sentenceSamples};
    },{expectedCodes:cold.acousticCodes,caption});
       if(!sentenceStateProbe.owned||!sentenceStateProbe.randomEqual||!sentenceStateProbe.historiesIndependent||!sentenceStateProbe.kvPrivate||!sentenceStateProbe.kvDims||!sentenceStateProbe.decoderEqual||!sentenceStateProbe.sentenceCodesEqual||!sentenceStateProbe.productionCodesEqual||!sentenceStateProbe.productionReplay?.exactCaptured||!sentenceStateProbe.productionReplay?.exactCandidate||!sentenceStateProbe.productionAudioEqual||!sentenceStateProbe.sentenceAudioEqual||!sentenceStateProbe.fiveWarmParity||!sentenceStateProbe.coordinatorParity||sentenceStateProbe.coordinatorFailures?.length)throw Error(`Sentence state isolation probe failed: ${JSON.stringify(sentenceStateProbe)}`);
  }
  const reports = [];
  let prevGen = cold.report.generationId;
  let productionWorkerProbe88 = null;
  if (mode === 'v8.0' && PRODUCTION_WORKER && process.env.V88_PRODUCTION_PROBE === '1') {
    ({ probe: productionWorkerProbe88, prevGen } = await productionWorkerProbe(page, baseURL, mode, caption, cold, diagnostics));
  }
  let warmup = null;
  for (let i = 0; i < WARMUPS; i++) {
    const token = `${mode}-warmup-${i}-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    warmup = await runGeneration(page, baseURL, mode, caption, token, prevGen);
    prevGen = warmup.report.generationId;
  }
  for (let i = 0; i < runCount; i++) {
    const pageToken = `${mode}-${i}-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    const result = await runGeneration(page, baseURL, mode, caption, pageToken, prevGen);
    prevGen = result.report.generationId;
    reports.push({ ...result, run: i + 1 });
  }
  return { mode, caption, cold, warmup, reports, productionWorkerProbe88, sentenceStateProbe, uiCancelRecoveryProbe, sentenceWorkerStateProbe88 };
}

async function main() {
  if (!fs.existsSync(path.join(BASE_DIR, 'index.html'))) {
    throw Error(`BASE_DIR must contain an assembled index.html: ${BASE_DIR}`);
  }
  const server = serve(BASE_DIR);
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const browser = await chromium.launch({
    headless: process.env.V80_HEADLESS !== '0',
    executablePath: CHROME,
    args: ['--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'],
  });
  const report = {
    format: 'v80-cpu-progress-v2',
    timestamp: new Date().toISOString(),
    baseDir: BASE_DIR,
    pairing: PAIR_DEFAULT ? 'V8.0 forced 1+1 (baseline) vs V8.0 app default (v8.0)' : null,
    threadsRequested: APP_THREADS ? 'app' : THREADS,
    backboneThreadsRequested: APP_THREADS ? 'app' : BACKBONE_THREADS,
    runs: RUNS,
    warmups: WARMUPS,
    cases: CASES,
    protocol: {
      cold: '1 fresh browser context, fresh page load and model initialization before timed runs',
      warm: `${WARMUPS} untimed warm-up run(s), then ${RUNS} timed runs on the same page after the model is initialized`,
      order: 'baseline and V8.0 context order alternates by case',
      memory: '50 ms in-page sampling of performance.memory usedJSHeapSize plus V8.0 WASM memory.byteLength peaks',
      firstAudio: 'report.timing.firstPCMMS (request click to first PCM) and firstAudioAfterInitMS (synthesis first audio)',
    },
    browser: { executablePath: CHROME },
    platform: { node: process.version, platform: process.platform, arch: process.arch },
    results: [],
    errors: [],
  };
  try {
    for (let ci = 0; ci < CASES.length; ci++) {
      const item = CASES[ci];
      const interleaved=process.env.V80_INTERLEAVED==='1';
      const baselineFirst = (ci % 2 === 0) !== REVERSE_MODE_ORDER;
      const modes = baselineFirst ? ['baseline', 'v8.0'] : ['v8.0', 'baseline'];
      if(interleaved){
        const grouped={baseline:null,'v8.0':null};
        const coldPairs=[];
        for(let pair=0;pair<RUNS;pair++){
          const pairModes=pair%2===0?modes:[...modes].reverse();
          for(const mode of pairModes){
            server.setMode(PAIR_DEFAULT?'v8.0':mode);
            const context=await browser.newContext();
            await context.addInitScript(({threads,backboneThreads,layoutFlags,adaptiveCache,stableTopK,reuseAcousticInputs,reusePositionIds,reuseInputShapes,reusePositionArrays,heapTopK,nativeSortTopK,reuseFeedObject,stopMaxLoop,historyMarks,directCodecPack,samplingProbBuffer,acousticMemPatternOff,acousticMemArenaOff,acousticIntraOpTwo,acousticParallelGraph,decoderParallelGraph,productionWorker})=>{
              globalThis.V88_PRODUCTION_WORKER=productionWorker;
              globalThis.V80_CPU_THREADS=threads;globalThis.V85_BACKBONE_THREADS=backboneThreads;globalThis.V86_LAYOUT_FLAGS=layoutFlags;
              globalThis.V89_CACHE_REQUESTED=adaptiveCache;globalThis.V87_STABLE_TOPK=stableTopK;globalThis.V87_REUSE_ACOUSTIC_INPUTS=reuseAcousticInputs;globalThis.V87_REUSE_POSITION_IDS=reusePositionIds;globalThis.V87_REUSE_INPUT_SHAPES=reuseInputShapes;globalThis.V87_REUSE_POSITION_ARRAYS=reusePositionArrays;globalThis.V87_HEAP_TOPK=heapTopK;globalThis.V87_NATIVE_SORT_TOPK=nativeSortTopK;globalThis.V87_REUSE_FEED_OBJECT=reuseFeedObject;globalThis.V87_STOP_MAX_LOOP=stopMaxLoop;globalThis.V87_HISTORY_MARKS=historyMarks;globalThis.V87_DIRECT_CODEC_PACK=directCodecPack;globalThis.V87_SAMPLING_PROB_BUFFER=samplingProbBuffer;globalThis.V87_ACOUSTIC_MEM_PATTERN_OFF=acousticMemPatternOff;globalThis.V87_ACOUSTIC_MEM_ARENA_OFF=acousticMemArenaOff;globalThis.V87_ACOUSTIC_INTRAOP_TWO=acousticIntraOpTwo;globalThis.V87_ACOUSTIC_PARALLEL_GRAPH=acousticParallelGraph;globalThis.V87_DECODER_PARALLEL_GRAPH=decoderParallelGraph;
            },{threads:PAIR_DEFAULT?(mode==='baseline'?1:null):APP_THREADS?null:THREADS,backboneThreads:PAIR_DEFAULT?(mode==='baseline'?1:null):APP_THREADS?null:BACKBONE_THREADS,layoutFlags:V86_LAYOUT_FLAGS,adaptiveCache:process.env.V89_CACHE_REQUESTED!=='0',stableTopK:V87_STABLE_TOPK,reuseAcousticInputs:V87_REUSE_ACOUSTIC_INPUTS,reusePositionIds:V87_REUSE_POSITION_IDS,reuseInputShapes:V87_REUSE_INPUT_SHAPES,reusePositionArrays:V87_REUSE_POSITION_ARRAYS,heapTopK:V87_HEAP_TOPK,nativeSortTopK:V87_NATIVE_SORT_TOPK,reuseFeedObject:V87_REUSE_FEED_OBJECT,stopMaxLoop:V87_STOP_MAX_LOOP,historyMarks:V87_HISTORY_MARKS,directCodecPack:V87_DIRECT_CODEC_PACK,samplingProbBuffer:V87_SAMPLING_PROB_BUFFER,acousticMemPatternOff:V87_ACOUSTIC_MEM_PATTERN_OFF,acousticMemArenaOff:V87_ACOUSTIC_MEM_ARENA_OFF,acousticIntraOpTwo:V87_ACOUSTIC_INTRAOP_TWO,acousticParallelGraph:V87_ACOUSTIC_PARALLEL_GRAPH,decoderParallelGraph:V87_DECODER_PARALLEL_GRAPH,productionWorker:PRODUCTION_WORKER});
            const page=await context.newPage(),consoleErrors=[],failedRequests=[];
            page.on('pageerror',error=>consoleErrors.push(`pageerror: ${error.message}`));
            page.on('console',message=>{if(message.type()==='error')consoleErrors.push(`console: ${message.text()}`)});
            page.on('response',response=>{if(response.status()>=400)failedRequests.push({status:response.status(),url:response.url()})});
            page.on('requestfailed',request=>failedRequests.push({error:request.failure()?.errorText||'failed',url:request.url()}));
            try{
              const result=await benchmarkPage(page,`http://127.0.0.1:${port}`,mode,item.text,1,{consoleErrors,failedRequests});
              result.consoleErrors=consoleErrors;result.failedRequests=failedRequests;
              if(mode==='v8.0'&&failedRequests.some(request=>REQUIRED_SCRIPTS_V85.some(name=>request.url.endsWith('/'+name))))throw Error(`Required V8 script request failed: ${JSON.stringify(failedRequests)}`);
              const slot=grouped[mode]??={...result,reports:[],pairedCold:[]};
              slot.reports.push(...result.reports.map((r,i)=>({...r,run:pair+1,pairOrder:pairModes.join('/')})));
              slot.pairedCold.push({pair:pair+1,order:pairModes.join('/'),cold:result.cold});
              if(consoleErrors.length||failedRequests.length)throw Error(`Browser errors in pair ${pair+1}: ${JSON.stringify({consoleErrors,failedRequests})}`);
            }catch(error){report.errors.push({mode,case:item.name,pair:pair+1,error:error.stack||String(error),consoleErrors,failedRequests});}
            finally{await context.close();}
          }
        }
        for(const mode of ['baseline','v8.0'])if(grouped[mode])report.results.push(grouped[mode]);
        continue;
      }
      for (const mode of modes) {
        server.setMode(mode);
        const context = await browser.newContext();
        await context.addInitScript(({ threads, backboneThreads, layoutFlags, adaptiveCache, stableTopK, reuseAcousticInputs, reusePositionIds, reuseInputShapes, reusePositionArrays, heapTopK, nativeSortTopK, reuseFeedObject, stopMaxLoop, historyMarks, directCodecPack, samplingProbBuffer, acousticMemPatternOff, acousticMemArenaOff, acousticIntraOpTwo, acousticParallelGraph, decoderParallelGraph, productionWorker }) => {
          globalThis.V80_CPU_THREADS = threads;
          globalThis.V85_BACKBONE_THREADS = backboneThreads;
          globalThis.V86_LAYOUT_FLAGS = layoutFlags;
          globalThis.V89_CACHE_REQUESTED = adaptiveCache;
          globalThis.V87_STABLE_TOPK = stableTopK;
          globalThis.V87_REUSE_ACOUSTIC_INPUTS = reuseAcousticInputs;
          globalThis.V87_REUSE_POSITION_IDS = reusePositionIds;
          globalThis.V87_REUSE_INPUT_SHAPES = reuseInputShapes;
          globalThis.V87_REUSE_POSITION_ARRAYS = reusePositionArrays;
          globalThis.V87_HEAP_TOPK = heapTopK;
          globalThis.V87_NATIVE_SORT_TOPK = nativeSortTopK;
          globalThis.V87_REUSE_FEED_OBJECT = reuseFeedObject;
          globalThis.V87_STOP_MAX_LOOP = stopMaxLoop;
          globalThis.V87_HISTORY_MARKS = historyMarks;
          globalThis.V87_DIRECT_CODEC_PACK = directCodecPack;
          globalThis.V87_SAMPLING_PROB_BUFFER = samplingProbBuffer;
          globalThis.V87_ACOUSTIC_MEM_PATTERN_OFF = acousticMemPatternOff;
          globalThis.V87_ACOUSTIC_MEM_ARENA_OFF = acousticMemArenaOff;
          globalThis.V87_ACOUSTIC_INTRAOP_TWO = acousticIntraOpTwo;
          globalThis.V87_ACOUSTIC_PARALLEL_GRAPH = acousticParallelGraph;
          globalThis.V87_DECODER_PARALLEL_GRAPH = decoderParallelGraph;
          globalThis.V88_PRODUCTION_WORKER = productionWorker;
        }, { threads: THREADS, backboneThreads: BACKBONE_THREADS, layoutFlags: V86_LAYOUT_FLAGS, adaptiveCache: process.env.V89_CACHE_REQUESTED !== '0', stableTopK: V87_STABLE_TOPK, reuseAcousticInputs: V87_REUSE_ACOUSTIC_INPUTS, reusePositionIds: V87_REUSE_POSITION_IDS, reuseInputShapes: V87_REUSE_INPUT_SHAPES, reusePositionArrays: V87_REUSE_POSITION_ARRAYS, heapTopK: V87_HEAP_TOPK, nativeSortTopK: V87_NATIVE_SORT_TOPK, reuseFeedObject: V87_REUSE_FEED_OBJECT, stopMaxLoop: V87_STOP_MAX_LOOP, historyMarks: V87_HISTORY_MARKS, directCodecPack: V87_DIRECT_CODEC_PACK, samplingProbBuffer: V87_SAMPLING_PROB_BUFFER, acousticMemPatternOff: V87_ACOUSTIC_MEM_PATTERN_OFF, acousticMemArenaOff: V87_ACOUSTIC_MEM_ARENA_OFF, acousticIntraOpTwo: V87_ACOUSTIC_INTRAOP_TWO, acousticParallelGraph: V87_ACOUSTIC_PARALLEL_GRAPH, decoderParallelGraph: V87_DECODER_PARALLEL_GRAPH, productionWorker: PRODUCTION_WORKER });
        const page = await context.newPage();
        const consoleErrors = [];
        const failedRequests = [];
        page.on('pageerror', error => consoleErrors.push(`pageerror: ${error.message}`));
        page.on('console', message => {
          if (message.type() === 'error') consoleErrors.push(`console: ${message.text()}`);
        });
        page.on('response', response => {
          if (response.status() >= 400) failedRequests.push({ status: response.status(), url: response.url() });
        });
        page.on('requestfailed', request => failedRequests.push({ error: request.failure()?.errorText || 'failed', url: request.url() }));
        try {
          const result = await benchmarkPage(page, `http://127.0.0.1:${port}`, mode, item.text, RUNS, { consoleErrors, failedRequests });
          result.consoleErrors = consoleErrors;
          result.failedRequests = failedRequests;
          if (mode === 'v8.0') {
            const missingRequired = failedRequests.some(request => REQUIRED_SCRIPTS_V85.some(name => request.url.endsWith('/' + name)));
            if (missingRequired) throw Error(`Required V8.5 script request failed: ${JSON.stringify(failedRequests)}`);
            if (consoleErrors.some(text => /Failed to load resource|ERR_|404/i.test(text))) {
              throw Error(`V8.0 browser failed to load a resource: ${JSON.stringify(consoleErrors)}`);
            }
          }
          report.results.push(result);
        } catch (error) {
          report.errors.push({ mode, case: item.name, error: error.stack || String(error), consoleErrors, failedRequests });
        } finally {
          await context.close();
        }
      }
    }
  } finally {
    await browser.close();
    server.close();
  }
  validateRunSet(report);
  report.comparison = compare(report.results);
  fs.writeFileSync(OUT_FILE, JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ output: OUT_FILE, comparison: report.comparison, errors: report.errors }, null, 2));
  if (report.errors.length || report.comparison.total !== CASES.length) process.exitCode = 1;
}

function checkV80Run(run, mode, caseName) {
  const errors = [];
  if (run.samples == null || !run.wavHash) {
    errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: 'missing WAV sample count or SHA-256 hash' });
  }
  if (!run.pageToken || !Number.isFinite(run.wallMS) || run.wallMS <= 0) {
    errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: 'missing fresh-run token or wall time' });
  }
  if (!run.memory || !Number.isFinite(run.memory.peakHeapBytes) || !Number.isFinite(run.memory.peakWasmBytes)) {
    errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: 'missing peak memory telemetry' });
  }
  if (!Array.isArray(run.acousticCodes) || !run.acousticCodes.length || run.acousticCodes.length % 16 !== 0) {
    errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: 'missing acoustic codes' });
  }
  if (!Array.isArray(run.stopFlags) || !run.stopFlags.length) {
    errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: 'missing stop flags' });
  }
  if (!run.report?.timing || run.report.timing.firstPCMMS == null || !(run.report.timing.firstPCMMS > 0)) {
    errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: 'missing first-audio timing' });
  }
  if (mode === 'v8.0') {
    const profile = run.report?.profile;
    if (!profile?.cpuScheduler84) errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: 'missing cpuScheduler84 telemetry' });
    if (!profile?.acousticKernel83) errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: 'missing acousticKernel83 telemetry' });
    const cpuWorkerQualification = process.env.V80_BENCH_DEVICE === 'cpu' && BACKBONE_THREADS > 1;
    if (cpuWorkerQualification && !profile?.cpuRuntime?.workerCounts) errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: 'missing V8.5 requested/configured/observed worker telemetry' });
    if (cpuWorkerQualification) {
      const backbone = profile?.cpuRuntime?.backbone;
      if (!backbone || backbone.configuredThreads !== BACKBONE_THREADS || backbone.observedWorkers < BACKBONE_THREADS || !backbone.active) {
        errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: `V8.5 backbone worker pool did not start as configured: ${JSON.stringify(backbone)}` });
      }
    }
    const workers = profile?.cpuRuntime?.workerCounts;
    if (cpuWorkerQualification && (!workers || workers.requested?.backbone !== BACKBONE_THREADS || typeof workers.configured?.onnx !== 'number' || workers.observed?.backbone == null)) {
      errors.push({ mode, case: caseName, run: run.run ?? 'cold', error: `incomplete worker count telemetry: ${JSON.stringify(workers)}` });
    }
  }
  return errors;
}

function validateRunSet(report) {
  for (const result of report.results) {
    if (result.mode !== 'v8.0' || !PRODUCTION_WORKER) continue;
    const name = CASES.find(item => item.text === result.caption)?.name;
    for (const run of [result.cold, ...(result.warmup ? [result.warmup] : []), ...result.reports]) {
      if (!allWorker(run)) report.errors.push({ mode: 'v8.0', case: name, run: run.run ?? 'cold/warmup', error: `production worker did not synthesize every sentence: ${JSON.stringify({ ...workerDispatch(run), resources: undefined })}` });
    }
    if (result.productionWorkerProbe88 && !result.productionWorkerProbe88.passed) report.errors.push({ mode: 'v8.0', case: name, error: 'production worker probe failed; see productionWorkerProbe88' });
  }
  for (const mode of ['baseline', 'v8.0']) {
    for (const item of CASES) {
      const found = report.results.find(result => result.mode === mode && result.caption === item.text);
      if (!found || !found.cold || found.reports.length !== RUNS) {
        report.errors.push({ mode, case: item.name, error: `incomplete run set: expected cold + ${RUNS} warm, got ${found ? found.reports?.length ?? 0 : 0}` });
        continue;
      }
      const all = [found.cold, ...(found.warmup ? [found.warmup] : []), ...found.reports];
      const reference = all[0];
      let previousGen = 0;
      for (const run of all) {
        report.errors.push(...checkV80Run(run, mode, item.name));
        if (run.samples !== reference.samples || run.wavHash !== reference.wavHash) {
          report.errors.push({ mode, case: item.name, run: run.run ?? 'cold', error: `audio output changed between runs: ${run.samples}/${run.wavHash} vs ${reference.samples}/${reference.wavHash}` });
        }
        if (JSON.stringify(run.acousticCodes) !== JSON.stringify(reference.acousticCodes) ||
            JSON.stringify(run.stopFlags) !== JSON.stringify(reference.stopFlags)) {
          report.errors.push({ mode, case: item.name, run: run.run ?? 'cold', error: 'acoustic codes or stop flags changed between runs' });
        }
        if (mode === 'v8.0' && process.env.V80_INTERLEAVED !== '1') {
          if (!(run.report?.generationId > previousGen)) {
            report.errors.push({ mode, case: item.name, run: run.run ?? 'cold', error: `stale or reused generationId ${run.report?.generationId} after ${previousGen}` });
          }
          previousGen = run.report?.generationId ?? previousGen;
        } else if (run.freshAudio !== true) {
          report.errors.push({ mode, case: item.name, run: run.run ?? 'cold', error: 'baseline did not produce a fresh audio element' });
        }
      }
      if (!report.results.find(r => r.mode === 'baseline' && r.caption === item.text) ||
          !report.results.find(r => r.mode === 'v8.0' && r.caption === item.text)) {
        report.errors.push({ mode, case: item.name, error: 'missing comparison arm' });
      }
    }
  }
}

function median(values) {
  if (!values.length) return null;
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[(sorted.length - 1) >> 1];
}

function summary(values) {
  const clean = values.filter(v => typeof v === 'number' && Number.isFinite(v));
  if (!clean.length) return null;
  const sorted = clean.slice().sort((a, b) => a - b);
  const med = median(clean);
  return {
    median: med,
    min: sorted[0],
    max: sorted[sorted.length - 1],
    spread: sorted[sorted.length - 1] - sorted[0],
    mean: clean.reduce((a, b) => a + b, 0) / clean.length,
    values: clean,
  };
}

function summarizeRuns(result) {
  const warm = result.reports;
  const metric = pick => summary(warm.map(pick));
  return {
    wallMS: metric(r => r.wallMS),
    synthesisMS: metric(r => r.report.total),
    realTime: metric(r => r.report.realTime),
    firstPCMToRequestMS: metric(r => r.report.timing.firstPCMMS),
    firstAudioAfterInitMS: metric(r => r.report.timing.firstAudioAfterInitMS),
    firstOutputEstimateMS: metric(r => r.report.timing.firstOutputEstimateMS),
    speechOutputEstimateMS: metric(r => r.report.timing.speechOutputEstimateMS),
    peakHeapBytes: metric(r => r.memory?.peakHeapBytes),
    peakWasmBytes: metric(r => r.memory?.peakWasmBytes),
    peakCombinedBytes: metric(r => r.memory?.peakCombinedBytes),
    coldStartMS: summary([result.cold.coldCompleteMS]),
    coldWallMS: summary([result.cold.wallMS]),
    coldSynthesisMS: summary([result.cold.report.total]),
    coldModelInitMS: summary([result.cold.report.timing.modelInitMS]),
    coldFirstAudioMS: summary([result.cold.report.timing.firstPCMMS]),
    coldPeakHeapBytes: summary([result.cold.memory?.peakHeapBytes]),
  };
}

function compare(results) {
  const rows = [];
  for (const item of CASES) {
    const base = results.find(x => x.mode === 'baseline' && x.caption === item.text);
    const next = results.find(x => x.mode === 'v8.0' && x.caption === item.text);
    if (!base || !next || !base.reports.length || !next.reports.length) continue;
    const b = base.reports, n = next.reports;
    const baseMetrics = summarizeRuns(base), v80Metrics = summarizeRuns(next);
    const baselineMS = median(b.map(run => run.wallMS));
    const v80MS = median(n.map(run => run.wallMS));
    const baselineSynthesisMS = median(b.map(run => run.report.total));
    const v80SynthesisMS = median(n.map(run => run.report.total));
    const allBase = [base.cold, ...(base.warmup ? [base.warmup] : []), ...b];
    const allNext = [next.cold, ...(next.warmup ? [next.warmup] : []), ...n];
    const reference = allBase[0];
    const sameOutput = allBase.every(run => run.samples === reference.samples && run.wavHash === reference.wavHash &&
        JSON.stringify(run.acousticCodes) === JSON.stringify(reference.acousticCodes) &&
        JSON.stringify(run.stopFlags) === JSON.stringify(reference.stopFlags))
      && allNext.every(run => run.samples === reference.samples && run.wavHash === reference.wavHash &&
        JSON.stringify(run.acousticCodes) === JSON.stringify(reference.acousticCodes) &&
        JSON.stringify(run.stopFlags) === JSON.stringify(reference.stopFlags));
    rows.push({
      case: item.name,
      baselineMS,
      v80MS,
      speedup: baselineMS / v80MS,
      baselineSynthesisMS,
      v80SynthesisMS,
      synthesisSpeedup: baselineSynthesisMS / v80SynthesisMS,
      baselineRealTime: median(b.map(run => run.report.realTime)),
      v80RealTime: median(n.map(run => run.report.realTime)),
      sameOutput,
      accepted: sameOutput && v80MS < baselineMS && v80SynthesisMS < baselineSynthesisMS &&
        (process.env.V80_INTERLEAVED!=='1'||(b.length===RUNS&&n.length===RUNS&&b.every((baseline,i)=>{
          const candidate=n[i];return candidate&&baseline.samples===candidate.samples&&baseline.wavHash===candidate.wavHash&&
            JSON.stringify(baseline.acousticCodes)===JSON.stringify(candidate.acousticCodes)&&JSON.stringify(baseline.stopFlags)===JSON.stringify(candidate.stopFlags);
        })&&median(b.map((baseline,i)=>baseline.report.total/(n[i]?.report.total||Infinity)))>1)),
      baselineMetrics: baseMetrics,
      v80Metrics,
      ...(process.env.V80_INTERLEAVED==='1'?{paired: b.map((baseline,i)=>{
        const candidate=n[i];
        const exact=Boolean(candidate)&&baseline.samples===candidate.samples&&baseline.wavHash===candidate.wavHash&&
          JSON.stringify(baseline.acousticCodes)===JSON.stringify(candidate.acousticCodes)&&
          JSON.stringify(baseline.stopFlags)===JSON.stringify(candidate.stopFlags);
        return {pair:i+1,order:baseline.pairOrder||candidate?.pairOrder||null,exact,
          baselineSynthesisMS:baseline.report.total,candidateSynthesisMS:candidate?.report.total??null,
          synthesisSpeedup:candidate?.report.total?baseline.report.total/candidate.report.total:null,
          baselineWavHash:baseline.wavHash,candidateWavHash:candidate?.wavHash??null,
          samples:[baseline.samples,candidate?.samples??null]};
      }),pairedExactAll:b.length===RUNS&&n.length===RUNS&&b.every((baseline,i)=>{
        const candidate=n[i];return candidate&&baseline.samples===candidate.samples&&baseline.wavHash===candidate.wavHash&&
          JSON.stringify(baseline.acousticCodes)===JSON.stringify(candidate.acousticCodes)&&JSON.stringify(baseline.stopFlags)===JSON.stringify(candidate.stopFlags);
      }),pairedMedianSynthesisSpeedup:median(b.map((baseline,i)=>baseline.report.total/(n[i]?.report.total||Infinity)))}:{}),
    });
  }
  return { rows, acceptedCount: rows.filter(x => x.accepted).length, total: rows.length };
}

main().catch(error => { console.error(error.stack || error); process.exitCode = 1; });
