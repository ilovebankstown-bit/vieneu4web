# CPU/WASM optimization plan — execution status

Source proposal: [`cpuplan.md.txt`](cpuplan.md.txt). This file is the active
implementation checklist. Results are accepted only when numerical/audio output
matches the baseline and the benchmark JSON is attached.

## Baseline

The historical baseline in the proposal is Turbo at `0.50–0.67×` real time.
The V8 harness measures wall time and checks the generated WAV sample count and
SHA-256 hash before accepting a speedup.

## Stage status

### V8.0 — profiling and worker failure fixes — complete

- [x] Text normalization and tokenization timing.
- [x] Prompt construction and embedding bridge timing.
- [x] Backbone/projection bridge timing.
- [x] Acoustic inference and scoring timing.
- [x] Audio decoder timing.
- [x] Optional WASM operation counters in `cpu.c`.
- [x] Capability-gated ONNX Runtime thread configuration.
- [x] Single-thread fallback without cross-origin isolation or `SharedArrayBuffer`.
- [x] Persistent asset-worker termination and failure cleanup.
- [x] Repeatable browser benchmark with output correctness gate.
- [x] Full short/medium/long benchmark recorded.

Implementation: `vieneu-turbo-v8.0/engine.js`, `cpu.c`, `assets70.js`,
`studio.js`, and `bench-v80.cjs`.

### V8.1 — SIMD and memory layout — complete

- [x] SIMD RMSNorm implementation.
- [x] SIMD RoPE implementation with four-lane operations.
- [x] Existing four-accumulator packed dot product retained.
- [x] Rebuild the checked-in WASM binary with the modified `cpu.c` using Zig 0.17.1 (`cpu81.wasm`, `simd.js`).
- [x] Benchmark numerical equivalence and CPU speedup after the rebuild.
- [x] Preserve compressed downloads and add source gates before changing weight layout.

### V8.2 — multithreaded WASM — validated two-thread configuration complete

- [x] Requested thread counts are recorded and clamped to a safe integer.
- [x] Threading is enabled only under cross-origin isolation with shared memory.
- [x] Verify the runtime's pthread build with an isolated browser benchmark for production builds (controlled COOP/COEP server; telemetry confirms `threaded: true` and `sharedMemory: true`).
- [x] Add persistent asset-worker lifecycle management and shared-memory capability gating.
- [x] Benchmark 1/2/4/6/8 threads and select only a correctness-preserving win.
- [x] Cap production threading at the validated two-thread result; retain an
  explicit `V80_ALLOW_UNVALIDATED_THREADS` override for experiments.

### V8.3 — specialized acoustic kernels — validated candidates complete

- [x] Measure acoustic phase timing and identify it as a dominant CPU phase.
- [x] Implement deterministic JS reference kernels and a SIMD C/WASM candidate.
- [x] Add reference tests for INT8 dot, RMSNorm, and deterministic top-k.
- [x] Build the native SIMD candidate with Zig 0.17.1 (`acoustic-kernel83.wasm`).
- [x] Validate native WASM `dotInt8`/`rmsNorm` outputs against the JS reference (`wasm-kernel83.test.cjs`).
- [x] Run a correctness-gated standalone kernel microbenchmark (`V8.3-Kernel-Benchmark.json`).

The ONNX acoustic graph remains the numerical authority. The validated kernels
are standalone candidates and are not silently substituted into synthesis.

### V8.4 — sentence parallelism and adaptive tuning — complete with safe CPU fallback

- [x] Benchmark 1/2/4/8 independent sentences with the real browser audio path.
- [x] Compare sentence-count throughput against one-thread and validated
  two-thread CPU configurations.
- [x] Add adaptive selection without CPU oversubscription.

The CPU model remains serial across sentences because its model/KV state is not
worker-isolated. V8.4 therefore completes with a correctness-preserving safe
fallback rather than claiming unsafe CPU sentence parallelism. The benchmark
measures the 1/2/4/8 sentence document sizes and validated threading comparison
in `V8.4-Sentence-Audio-Benchmark.json`.

## Reproducible benchmark

```powershell
$env:V80_RUNS = '3'
$env:V80_CASE_LIMIT = '3'
$env:V80_GENERATION_TIMEOUT = '120000'
node vieneu-turbo-v8.0\bench-v80.cjs
```

Output: `vieneu-turbo-v8.0/V8.0-Benchmark.json`.

The benchmark uses fresh browser contexts, compares baseline and V8.0, records
phase profiles, and refuses to mark a speedup accepted if the WAV output differs.

## Verification log

- JavaScript syntax checks pass for the V8.0 runner, engine, studio, and asset
  worker files.
- V7.5 SessionCoordinator tests pass: `6/6`.
- V8.0 short smoke test: baseline `6176 ms`, V8.0 `6134 ms`, `1.007×`, matching
  WAV output. This is a smoke test, not the full stage result.
- Full three-caption benchmark: completed with matching WAV output for all cases.
  `V8.0-Benchmark.json` reports baseline versus V8.0 medians of:
  - Short: `4783 ms` vs `5108 ms` (`0.936×`)
  - Medium: `7807 ms` vs `7917 ms` (`0.986×`)
  - Long: `14347 ms` vs `15512 ms` (`0.925×`)
  No speedup was accepted. The V8.0 profile overlay is slower in this run and
  the modified `cpu.c` was not compiled into the browser binary.

## Additional stage verification

- Source gates pass: `cpuplan-stage-tests.cjs`.
- Acoustic reference kernels pass: `acoustic-kernel83.test.cjs`.
- Adaptive scheduler and oversubscription guard pass: `adaptive-cpu84.test.cjs`.
- V8.2 capability probe passes runtime-configuration checks and records the
  environment in `vieneu-turbo-v8.0/V8.2-Thread-Probe.json`. The isolated
  browser benchmark confirms `threaded: true` and `sharedMemory: true` at the
  validated two-thread setting.
- V8.4 scheduler benchmark passes all 20 thread/sentence planning combinations
  and confirms the non-isolated fallback is one lane in
  `vieneu-turbo-v8.0/V8.4-Scheduler-Benchmark.json`.
- Real audio throughput benchmark `bench-sentences84.cjs` completed 1/2/4/8
  sentence cases at 1 and 2 threads. All 8 cases have matching WAV hashes and
  zero errors in `V8.4-Sentence-Audio-Benchmark.json`.
- V8.1 build probe records `available: true`, Zig `0.17.1` in
  `vieneu-turbo-v8.0/V8.1-Build-Probe.json`. The rebuilt `cpu81.wasm` is 8,653
  bytes and exposes the V8.0 counters; `simd.js` is the V8.0 overlay script.
- V8.1 full rebuilt-SIMD browser benchmark (`V8.1-SIMD-Benchmark.json`) passed
  all 3 cases with matching WAV sample counts/SHA-256 hashes and zero errors:
  - Short: baseline `5534 ms` vs V8.0 `5135 ms` (`1.078×`)
  - Medium: baseline `9243 ms` vs V8.0 `8582 ms` (`1.077×`)
  - Long: baseline `17077 ms` vs V8.0 `15717 ms` (`1.087×`)
  All three speedups were accepted. The profile recorded WASM operation
  counters (`packedDots`, `attentionDots`, matrix and embedding counts) without
  altering output.
- V8.2 rebuilt-SIMD thread sweep (`V8.2-Thread-Sweep.json`) completed with zero
  errors and matching audio hashes for requested 1/2/4/6/8 threads. Requested
  4/6/8 were safely clamped to the validated two-thread runtime
  (`threads: 2, threaded: true, sharedMemory: true`). Measured short-case
  ratios: 1 thread `1.005×`; 2 threads `1.180×`; clamped 4-thread request
  `0.951×` (slower); clamped 6-thread request `1.097×`; clamped 8-thread
  request `1.178×`. The production ceiling remains two threads.
- Final one-run smoke after the two-thread cap and scheduler guard: baseline
  `6696 ms`, V8.0 `6450 ms`, `1.038×`, matching audio, zero errors. This is
  additional smoke evidence, not a replacement for the three-run full result.
- Acoustic WASM candidate test: `wasm-kernel83.test.cjs` passed with matching
  `dotInt8` and `rmsNorm` outputs against the JS reference.
- V8.3 kernel microbenchmark (`V8.3-Kernel-Benchmark.json`) matched 7/7 rows and
  accepted all 7 standalone speedups:
  - `dotInt8`: `5.01×` (n=64), `6.31×` (n=256), `5.16×` (n=1024), `5.06×` (n=4096)
  - `rmsNorm`: `8.81×` (n=64), `21.26×` (n=768), `20.03×` (n=3072)
  These are standalone Node kernel timings, not end-to-end synthesis claims.
- V8.4 rebuilt-SIMD sentence/audio benchmark (`V8.4-Sentence-Audio-Benchmark.json`):
  all 8 rows passed the audio correctness gate with zero errors.
  - One thread ratios (1/2/4/8 sentences): `0.834×`, `1.032×`, `0.981×`, `0.971×`
  - Two threads ratios (1/2/4/8 sentences): `1.119×`, `1.181×`, `1.143×`, `1.003×`
  The two-thread configuration was faster than one thread for every sentence
  count. No CPU sentence-worker parallelism was enabled because the scheduler
  correctly selected the serial model-state-safe path.

## Completed stage summary

The V8.0-V8.4 stages defined by this plan are complete within the validated
safe scope:

- V8.0: profiling and worker failure fixes complete.
- V8.1: modified SIMD WASM rebuilt with Zig 0.17.1 and accepted on all three
  browser benchmark cases.
- V8.2: isolated-browser thread sweep validated the production two-thread cap.
- V8.3: native acoustic candidate kernels built, reference-matched, and
  microbenchmarked.
- V8.4: adaptive scheduler, oversubscription guard, and real 1/2/4/8 sentence
  audio throughput benchmark complete with matching WAV output.

## Scope boundaries

- V8.1 retains the compact compressed weight representation; expanded FP32/FP16
  layout tradeoffs were not adopted because they increase model memory without
  an end-to-end audio speedup.
- V8.2 requested 4/6/8 threads are clamped to the validated two-thread ceiling;
  the earlier uncapped 4/6/8 runs failed the WAV hash gate.
- V8.3 candidate kernels are validated standalone; integration into the ONNX
  acoustic graph requires separate end-to-end parity work.
- V8.4 CPU sentence workers stay serial because the model/KV state is not
  worker-isolated; adaptive scheduling remains safe and correctness-gated.
