'use strict';
/*
 * V8.5 correctness-gated browser sweep.
 * Runs backbone/ONNX thread configurations 1/1, 1/2, 2/2, 4/2, 6/2, 8/2
 * against the serial baseline with five warm runs and one warm-up per case.
 */
const fs = require('node:fs');
const path = require('node:path');
const cp = require('node:child_process');

const ROOT = __dirname;
const RUNS = Math.max(5, Math.floor(Number(process.env.V85_SWEEP_RUNS) || 5));
const WARMUPS = Math.max(0, Math.floor(Number(process.env.V80_WARMUPS ?? 1)));
const CASE_LIMIT = Math.max(1, Math.floor(Number(process.env.V80_CASE_LIMIT) || 3));
const CONFIGS = [
  [1, 1], [1, 2], [2, 2], [4, 2], [6, 2], [8, 2],
];
const rows = [];
const runs = [];
const errors = [];

for (const [backbone, onnx] of CONFIGS) {
  const file = `V8.5-Sweep-b${backbone}-o${onnx}.json`;
  const output = path.join(ROOT, file);
  const env = {
    ...process.env,
    V85_BACKBONE_THREADS: String(backbone),
    V80_CPU_THREADS: String(onnx),
    V80_RUNS: String(RUNS),
    V80_WARMUPS: String(WARMUPS),
    V80_CASE_LIMIT: String(CASE_LIMIT),
    V80_GENERATION_TIMEOUT: process.env.V80_GENERATION_TIMEOUT || '300000',
    V80_OUT_FILE: output,
  };
  console.error(`[V8.5 sweep] starting backbone=${backbone} onnx=${onnx} runs=${RUNS}`);
  const started = Date.now();
  const result = cp.spawnSync(process.execPath, [path.join(ROOT, 'bench-v80.cjs')], {
    cwd: path.resolve(ROOT, '..'),
    env,
    encoding: 'utf8',
    timeout: 2400000,
  });
  let json = null;
  try { json = JSON.parse(fs.readFileSync(output, 'utf8')); } catch (error) {}
  const elapsedMS = Date.now() - started;
  if (!json) {
    errors.push({
      backbone, onnx, file, exitCode: result.status, signal: result.signal,
      error: result.error ? String(result.error) : 'missing benchmark output JSON',
      stderrTail: result.stderr?.slice(-2000), stdoutTail: result.stdout?.slice(-2000),
    });
    console.error(`[V8.5 sweep] FAILED backbone=${backbone} onnx=${onnx} exit=${result.status} ${result.error || ''}`);
    continue;
  }
  const entry = {
    backboneThreads: backbone,
    onnxThreads: onnx,
    file,
    runs: json.runs,
    warmups: json.warmups,
    elapsedMS,
    errors: json.errors,
    comparison: json.comparison,
  };
  runs.push(entry);
  for (const row of json.comparison?.rows || []) {
    const base = row.baselineMetrics || {};
    const cand = row.v80Metrics || {};
    const med = metric => metric?.median ?? null;
    rows.push({
      backboneThreads: backbone,
      onnxThreads: onnx,
      case: row.case,
      baselineWallMS: row.baselineMS,
      wallMS: row.v80MS,
      wallSpeedup: row.speedup,
      baselineSynthesisMS: row.baselineSynthesisMS,
      synthesisMS: row.v80SynthesisMS,
      synthesisSpeedup: row.synthesisSpeedup,
      baselineRealTime: row.baselineRealTime,
      realTime: row.v80RealTime,
      firstPCMToRequestMS: med(cand.firstPCMToRequestMS),
      firstAudioAfterInitMS: med(cand.firstAudioAfterInitMS),
      firstOutputEstimateMS: med(cand.firstOutputEstimateMS),
      speechOutputEstimateMS: med(cand.speechOutputEstimateMS),
      coldStartMS: med(cand.coldStartMS),
      coldWallMS: med(cand.coldWallMS),
      coldSynthesisMS: med(cand.coldSynthesisMS),
      coldModelInitMS: med(cand.coldModelInitMS),
      coldFirstAudioMS: med(cand.coldFirstAudioMS),
      warmSynthesisSpreadMS: cand.synthesisMS?.spread ?? null,
      warmWallSpreadMS: cand.wallMS?.spread ?? null,
      peakHeapBytes: med(cand.peakHeapBytes),
      peakWasmBytes: med(cand.peakWasmBytes),
      peakCombinedBytes: med(cand.peakCombinedBytes),
      coldPeakHeapBytes: med(cand.coldPeakHeapBytes),
      sameOutput: row.sameOutput,
      accepted: row.accepted,
      baselineMetrics: base,
      v80Metrics: cand,
    });
  }
  if (json.errors?.length) errors.push({ backbone, onnx, file, errors: json.errors });
  console.error(`[V8.5 sweep] done backbone=${backbone} onnx=${onnx} in ${Math.round(elapsedMS / 1000)}s; accepted=${json.comparison?.acceptedCount}/${json.comparison?.total} errors=${json.errors?.length ?? 0}`);
}

const cases = [...new Set(rows.map(row => row.case))];
const crossConfig = [];
for (const caseName of cases) {
  const configRows = rows.filter(row => row.case === caseName);
  const refEntry = runs.find(entry => entry.comparison?.rows?.some(row => row.case === caseName));
  const refRaw = refEntry ? JSON.parse(fs.readFileSync(path.join(ROOT, refEntry.file), 'utf8')) : null;
  const refResult = refRaw?.results?.find(result => result.mode === 'baseline' && result.caption === refRaw.cases.find(item => item.name === caseName)?.text);
  const refRun = refResult?.reports?.[0];
  const configs = configRows.map(row => {
    const entry = runs.find(x => x.backboneThreads === row.backboneThreads && x.onnxThreads === row.onnxThreads);
    const raw = entry ? JSON.parse(fs.readFileSync(path.join(ROOT, entry.file), 'utf8')) : null;
    const item = raw?.cases?.find(x => x.name === caseName);
    const result = raw?.results?.find(x => x.mode === 'v8.0' && x.caption === item?.text);
    const sample = result?.cold;
    const match = Boolean(refRun && sample &&
      sample.samples === refRun.samples &&
      sample.wavHash === refRun.wavHash &&
      JSON.stringify(sample.acousticCodes) === JSON.stringify(refRun.acousticCodes) &&
      JSON.stringify(sample.stopFlags) === JSON.stringify(refRun.stopFlags));
    return {
      backboneThreads: row.backboneThreads,
      onnxThreads: row.onnxThreads,
      wallMS: row.wallMS,
      synthesisMS: row.synthesisMS,
      realTime: row.realTime,
      speedup: row.wallSpeedup,
      synthesisSpeedup: row.synthesisSpeedup,
      accepted: row.accepted,
      matchAcrossConfigs: match,
      wavHash: sample?.wavHash ?? null,
      samples: sample?.samples ?? null,
    };
  });
  crossConfig.push({ case: caseName, referenceWavHash: refRun?.wavHash ?? null, configs, allMatch: configs.every(x => x.matchAcrossConfigs) });
}

const report = {
  format: 'v85-sweep-v1',
  timestamp: new Date().toISOString(),
  configs: CONFIGS.map(([backbone, onnx]) => ({ backboneThreads: backbone, onnxThreads: onnx })),
  runs: RUNS,
  warmups: WARMUPS,
  caseLimit: CASE_LIMIT,
  rows,
  crossConfig,
  runsFiles: runs.map(entry => ({
    backboneThreads: entry.backboneThreads,
    onnxThreads: entry.onnxThreads,
    file: entry.file,
    elapsedMS: entry.elapsedMS,
    errors: entry.errors?.length ?? 0,
  })),
  errors,
};
const output = path.join(ROOT, 'V8.5-Sweep.json');
fs.writeFileSync(output, JSON.stringify(report, null, 2));
console.log(JSON.stringify({
  output,
  configs: report.configs.length,
  completedConfigs: runs.length,
  rows: rows.length,
  errors,
  summary: rows.map(row => ({
    config: `${row.backboneThreads}/${row.onnxThreads}`,
    case: row.case,
    baselineWallMS: Math.round(row.baselineWallMS),
    wallMS: Math.round(row.wallMS),
    wallSpeedup: Number(row.wallSpeedup.toFixed(3)),
    baselineSynthesisMS: Math.round(row.baselineSynthesisMS),
    synthesisMS: Math.round(row.synthesisMS),
    synthesisSpeedup: Number(row.synthesisSpeedup.toFixed(3)),
    realTime: Number(row.realTime.toFixed(3)),
    firstAudioMS: Math.round(row.firstPCMToRequestMS),
    coldStartMS: Math.round(row.coldStartMS),
    peakCombinedBytes: row.peakCombinedBytes,
    sameOutput: row.sameOutput,
    accepted: row.accepted,
  })),
  crossConfig: crossConfig.map(x => ({ case: x.case, allMatch: x.allMatch, configs: x.configs.map(c => `${c.backboneThreads}/${c.onnxThreads}:${c.matchAcrossConfigs}`) })),
}, null, 2));
if (errors.length || runs.length !== CONFIGS.length) process.exitCode = 1;
