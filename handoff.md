# Handoff: P0–P4 CPU/WASM optimization and release validation

## Objective and safety constraints

Continue implementation/qualification of the P0–P4 plan in `cpuplan.md`.
Preserve exact acoustic codes, stop flags, PCM sample counts, and WAV SHA-256.
Keep cold-start results separate from repeated warm timings. Keep ONNX as the
acoustic authority. Do not enable unsafe CPU sentence parallelism or make a
performance claim without repeated qualification. Keep serial fallback as the
default. P4 is not complete until the physical mobile and Safari/iOS matrix is
run.

## Current status

- P0/P1 evidence and desktop checks are documented in `cpuplan.md`.
- P2 has **no performance-qualified candidate**. Integrated candidates have
  been rejected or remain opt-in; do not promote them from isolated good runs.
- The real-model worker state module and worker protocol exist. Diagnostic
  worker probes have exact short-sentence parity and cancellation/recovery, but
  the worker is not a qualified production path.
- CPU production scheduling is serial by default. `studio.js::canBatch69()` is
  GPU gated, so CPU width requests fall back to one lane.
- Full worker/ORT peak heap is not currently observable in the available Chrome
  worker realm: `performance.memory` is unavailable and `Runtime.getHeapUsage`
  is unsupported. Worker reports known-buffer/WASM/PCM lower bounds only and
  explicitly leaves ORT heap as null.
- Physical mobile and Safari/iOS P4 validation is blocked until those targets
  are made available.

## Important current worktree state

The repository already contains many uncommitted changes and generated evidence
artifacts from earlier work. **Do not reset, revert, clean, or overwrite unrelated
changes.** Inspect `git status --short` before editing. Current-turn edits
include:

- `vieneu-turbo-v8.0/engine.js`: an explicit `V88_PRODUCTION_WORKER` opt-in
  branch in `speak()` that calls a persistent worker bridge and falls back to
  serial on worker initialization/runtime failure (except cancellation).
- `vieneu-turbo-v8.0/studio.js`: calls `__v88CloseProductionWorker()` from the
  Generate `finally` cleanup.
- `vieneu-turbo-v8.0/bench-v80.cjs`: overlay and init-script support for
  `V88_PRODUCTION_WORKER=1`; worker state script is marked required.
- `cpuplan.md`: broad prior evidence and latest results.

**Update 2026-12-24: the opt-in production dispatch is tested and rejected on
speed.** The bridge was rewritten, then exercised through the real UI: exact
output, Stop during init/run, recovery, and serial fallback on script-load,
init, run, crash and second-segment failures all pass. Paired timing is 0.532x
(short) and 0.809x (4 sentences), slower than serial in all ten pairs. Keep
`V88_PRODUCTION_WORKER` off. Details are in `cpuplan.md`.

## Latest useful evidence

- `vieneu-turbo-v8.0/P3-Worker-Resource-Gate-2Lane.json`: diagnostic worker
  gate passes with exact codes/stop/PCM, cancellation and recovery; two worker
  rounds plus one repeat. Worker synthesis was about **0.669x** the baseline
  speed (slower), so not qualified. Known resident lower bound per worker was
  213,237,553 bytes; ORT heap was unobservable/null.
- `vieneu-turbo-v8.0/P3-Worker-2Lane-KnownResource-3Round.json`: two workers,
  three concurrent rounds, all six outputs exact. Per-worker known lower bound
  213,237,553 bytes. Worker heap API unsupported.
- `vieneu-turbo-v8.0/P3-Production-UI-Width8-SerialFallback-5Warm-Repeat.json`:
  production UI requested width 8, observed one CPU lane and `parallel:false`,
  exact output. Five-warm median ratio was **0.988x**, not a speedup.
- Existing worker protocol suite recently passed **14/14**; adaptive CPU
  scheduler **PASS**; adaptive settings **9/9**; sentence lanes **4/4**.
- Recent syntax commands passed for `bench-v80.cjs`, `engine.js`, `studio.js`,
  `sentence-worker88.js`, and `sentence-state-worker88.mjs`.

**Update 2026-12-24: 4+2 threads is now the default** for CPU generation on
capable, cross-origin-isolated desktops (1.46-1.67x over one thread, exact
output). See V9.0 in `cpuplan.md`. Hosting must send COOP/COEP headers.
`V85_SCENARIOS=<names>` runs a subset of `fallback-v85.test.cjs`, so groups can
run side by side.

**Update 2026-12-25:** capable Android phones now default to 2+2 threads, and the
release build ships `seadict.js` as gzip. The build ran on
a Focus 5G (faster) and a Pixel 2 XL (no lasting gain); see `cpuplan.md`.

**Update 2026-12-25: multi-part playback gap fixed** by `PlaybackHold90`
(`playback72.js`): 2 of 42 runs had a short gap, versus 17 of 42 on V7.5. V8.0
vs V7.5 is 1.5-1.7x on CPU and unchanged on GPU. See `cpuplan.md`.

**Update 2026-12-25: release build.** `node vieneu-turbo-v8.0/build-release80.cjs`
writes the uploadable app to `dist/`; test it with `release80.test.cjs`. Rebuild
after any app change.

**Update 2026-12-25: automatic speed mode.** Full GPU is the default on devices
with a graphics card; see `cpuplan.md`. Test the built folder with
`auto-mode90-browser.test.cjs`. AMD and Intel graphics and iPhones are unmeasured.

## Suggested next actions

1. Decided 2026-12-24: keep the opt-in bridge as an off-by-default diagnostic.
   Do not remove or promote it.
2. For full resource qualification, add ORT allocator/runtime instrumentation
   or use a browser that can expose worker heap. Do not infer it from page heap
   or model payload sizes.
3. Physical mobile and Safari/iOS validation needs the user to supply devices.

Probe usage: `V88_PRODUCTION_WORKER=1 V88_PRODUCTION_PROBE=1`, with
`V88_PRODUCTION_PARTS=stop,fault,pairs`, `V88_PRODUCTION_FAULTS=<names>` and
`V88_PRODUCTION_PAIRS=<n>`. Stop and fault parts may run side by side; run
`pairs` alone. `V84_SENTENCES=2` yields only one segment; use 4 for two.

## Verification commands

From `F:\Projects\vieneu-turbo-webgpu`:

```powershell
node --check .\vieneu-turbo-v8.0\engine.js
node --check .\vieneu-turbo-v8.0\studio.js
node --check .\vieneu-turbo-v8.0\bench-v80.cjs
node --check .\vieneu-turbo-v8.0\sentence-worker88.js
node --check .\vieneu-turbo-v8.0\sentence-state-worker88.mjs
node .\vieneu-turbo-v8.0\sentence-worker88.test.cjs
node .\vieneu-turbo-v8.0\adaptive-cpu84.test.cjs
node .\vieneu-turbo-v8.0\adaptive-settings89.test.cjs
node .\vieneu-turbo-v8.0\sentence-lanes88.test.cjs
git diff --check
```

`git diff --check` may print line-ending normalization warnings for existing
worktree files; distinguish those from actual whitespace errors.
