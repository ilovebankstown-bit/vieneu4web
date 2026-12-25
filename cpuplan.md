# CPU/WASM optimization plan — execution status

Source proposal: [`cpuplan.md.txt`](cpuplan.md.txt). This file is the active
implementation checklist. Results are accepted only when numerical/audio output
matches the baseline and the benchmark JSON is attached.

## Next priority: V8.5 — parallelize the native WASM backbone

First repair the browser benchmark and establish a repeatable baseline. Then
split matrix output channels across persistent workers. ONNX Runtime already
has an opt-in two-thread configuration; the custom `cpu.c` backbone still runs
on one thread. Keep those controls separate.

## Measured baseline

The historical baseline in the proposal is Turbo at `0.50–0.67×` real time.
The V8 harness measures wall time and checks the generated WAV sample count and
SHA-256 hash before accepting a speedup.

The rebuilt V8.4 profiles below measure audio seconds divided by synthesis
seconds, excluding model initialization. Each cell comes from one browser run.
Sentences ran serially. Thread counts refer to the ONNX Runtime setting.

| Sentences | Audio | 1 thread: synthesis | Real-time | 2 threads: synthesis | Real-time |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.40 s | 4.91 s | 0.49× | 2.90 s | 0.83× |
| 2 | 4.56 s | 6.86 s | 0.66× | 5.54 s | 0.82× |
| 4 | 8.71 s | 13.06 s | 0.67× | 11.17 s | 0.78× |
| 8 | 18.06 s | 26.85 s | 0.67× | 23.95 s | 0.75× |

Sources: [one-thread profiles](vieneu-turbo-v8.0/V8.4-Sentences-1t.json) and
[two-thread profiles](vieneu-turbo-v8.0/V8.4-Sentences-2t.json). The verification
log below separately reports baseline wall time divided by candidate wall time.
Stage ratios overlap and cannot be multiplied.

In the eight-sentence, two-thread run, prompt prefill took 6.26 s and backbone
generation took 7.49 s. Together they accounted for **57.4%** of synthesis.
Decoding took 4.38 s, acoustic inference 4.20 s, and output projections 1.18 s.
Reaching 1× real-time on this workload requires saving 5.89 s. Halving prefill
and generation would yield about 1.06× real-time if other costs stayed fixed.
Worker synchronization and memory bandwidth may reduce that gain.

## Execution roadmap

## P0–P4 implementation follow-up

The immediate P0 wiring fix is implemented and browser-verified. P1 has an
exact-output candidate matrix, but remains unpromoted pending an interleaved
packed-vs-layout comparison and memory policy. P2 has profiling and standalone
operator candidates only; no acoustic candidate is integrated. P3 is explicitly
blocked on isolated CPU sentence state (the current sentence batching path is
not proof of isolated CPU lanes). P4 remains a release-validation gate; this
workspace can exercise desktop Chromium but cannot certify physical mobile
devices or Safari/iOS.

| Priority | Work | Status / evidence |
|---|---|---|
| P0 | Fix settings load order; cache-on/off and runtime validation | Implemented; `P0-Adaptive-On-Long.json`, `P0-Adaptive-Off-Long.json`; exact output |
| P1 | Session reuse, then selective layout comparison | Five paired AB/BA runs in `V8.6-Packed-Selective-Paired.json`; exact outputs, candidate uses +112.5 MiB WASM memory and has high timing spread; not promoted |
| P2 | Acoustic operator optimization | Profile and standalone parity in `V8.7-ORT-Operator-Profile.json` and `V8.7-Acoustic-Candidates.json`; ONNX remains authority |
| P3 | Isolated sentence-worker architecture | Blocked; no safe per-sentence CPU model/KV/scratch isolation |
| P4 | Release validation | Desktop Chromium tests only; physical mobile/Safari required for completion |

No unsupported end-to-end speedup is claimed for P1/P2, and no unsafe CPU
sentence parallelism is enabled for P3.

P3 groundwork now includes `sentence-lanes88.js`, a lane coordinator which
requires unique `stateOwner` identities, commits results by input index,
cancels promptly, and retries the failed/unclaimed suffix serially. Its unit
test `V8.8-Sentence-Lanes-Test.json` passes 4/4 (two concurrent lanes, ordered
results, duplicate-state rejection, injected failure recovery and cancellation).
This is only the coordinator contract: it is not wired to the production CPU
inference engine because that engine still uses shared module-level state.
Therefore P3 remains unimplemented end-to-end and parallel CPU is not enabled.

The coordinator script is loaded before `engine.js` and overlaid by the browser
benchmark, which now fails the candidate run if the helper is absent. A desktop
CPU browser smoke (`P3-Lane-Script-Browser-Smoke.json`) had exact output and no
resource errors, proving delivery/parsing only; the CPU one-thread candidate
was slower than baseline (2.48 s versus 2.36 s synthesis), and it did not invoke
the lane coordinator. The current architecture still requires moving the
complete `frameStep`/acoustic/decoder execution into a lane-owned worker before
P3 can be considered implemented.

The backbone portion is implemented as described above. The next concrete
refactor step adds an experimental complete sentence-state factory:
`engine.js` exposes experimental `__v88CreateCpuBackboneState()`, which creates
a new WASM instance and private linear memory per lane and loads the immutable
heads/mixed weights into that instance. `sentence-state88.test.cjs` initializes
two real Turbo CPU WASM states from the shipped assets, verifies distinct
instances and memories, compares forward output hashes, then mutates lane A's
activation buffer and verifies lane B is unaffected. Evidence:
`V8.8-Backbone-State-Probe.json` reports all four checks true and output hash
`a6391f6c5a1ca501105569d2c743d6b6e833472697c99c0e222605d72bdbc93f`. This
isolates backbone state only; acoustic ONNX KV, sampling, and decoder state are
still shared, so production sentence lanes remain disabled pending isolation
and end-to-end audio parity.

`engine.js::__v88CreateSentenceState(bits,device)` now constructs a bundled
lane state containing that private backbone, two independent ORT WASM sessions
(acoustic and decoder, each requested at one intra-op thread), a private
16-channel sampling-history array, a per-lane deterministic RNG, an acoustic
step method that carries private KV tensors in the caller-owned state, and a
decoder method using the lane's private session. `P3-State-Isolation-Browser-Probe.json` creates two
such states in desktop Chromium, verifies distinct backbone instance/memory,
distinct acoustic/decoder sessions and histories, matching seeded RNG, private
KV tensor objects with matching dimensions after two real acoustic steps,
decoder sample-for-sample equality (7,680 samples), and independence after
mutating one lane's history. Browser probe errors: zero. This tests ownership
and one decoder
parity vector, not full generated audio or sentence-lane scheduling. No
production concurrent lane call path is enabled; the V8.8 acceptance gate still
requires end-to-end exact WAV parity, cancellation/recovery and repeated timing.

The experimental full-sentence path uses the lane bundle's backbone, acoustic
session/KV, sampler histories/RNG and decoder. The sentence-level mismatch came
from diagnostic/context errors: raw caption instead of the first normalized
phoneme chunk, then accidentally tracing a profile-only extra RNG pre-draw. The
probe now runs `originalReading(...).chunks[0]` through a non-profiled full
`speak()` replay. `P3-Loop-Diff.json` verifies candidate vs. captured production
exact codes and stop flag (24 frames / 384 values), exact PCM (92,160 samples),
candidate-to-candidate PCM equality, and zero browser console errors or failed
requests. Baseline-vs-v8.0 timing has only one warm run: 2.365 s vs. 2.632 s
synthesis (1.113x), which is preliminary, not a validated speedup. This parity
`P3-Five-Warm-Parity.json` repeats candidate-vs-production sentence replay five
times after a fresh production run: every run matched 24 frames, 384 acoustic
values, stop=true, 92,160 samples, and exact PCM. It also runs two isolated
candidate lanes concurrently through the V8.8 coordinator and compares both
ordered outputs against serial production replays; both exact code/PCM results
match and there are no coordinator failures. The ordinary baseline timing has
one timed run only (2.479 s vs. 2.508 s synthesis, 1.012x); this is not an
accepted performance result. Production sentence-lane integration remains
disabled: this probe does not test multi-segment UI dispatch, concurrent decoder
resource peaks at app scale, or cancellation/recovery through that UI path.
P1/P2/P4 remain incomplete.

P4 desktop evidence remains a one-run CPU smoke only
(`P3-P4-Desktop-CPU-Smoke.json`, exact output, 0 harness errors, but 0.824× real
time). It is not a release qualification. This local harness selects CPU
explicitly and has no GPU/mobile device test matrix; P4 remains incomplete.

P0 also catches a throwing `localStorage` getter (privacy-restricted contexts)
and falls back to the uncached validated request; the settings unit suite now
passes 9/9 including this case. P2 candidate evidence is explicit: persistent
scratch and stable top-k pass exact candidate checks, whereas fused norm/quant
changes FP32 intermediates by at most `2.384e-7` despite identical quantized
codes, so it is rejected under the exact-output rule.

P2 integrated top-k trial (`P2-Integrated-StableTopK-5Run.json`) wires the
standalone V8.7 stableTopK kernel behind an explicit `V87_STABLE_TOPK` opt-in.
The default remains off, ONNX still supplies acoustic tensors, and the existing
JS stable selector is the fallback. Five warm baseline/candidate runs preserved
exact output hashes and all 5 reports match; the P3 lane parity/coordinator
probe also passed in the run. However, median synthesis was slower (2.816 s vs.
2.613 s, 0.928x) with noisy runs. The candidate is rejected for promotion and
the flag stays opt-in pending diagnosis/another integrated candidate. No P2
speedup is claimed.

P2 integrated reusable acoustic-input trial (`P2-Integrated-Reuse-Inputs.json`
and `P2-Integrated-Reuse-Inputs-Repeat.json`) caches ONNX input/position Tensor
objects per acoustic session and updates the input buffers in place. The ONNX
session remains the only acoustic authority and the optimization is guarded by
`V87_REUSE_ACOUSTIC_INPUTS` (default off). Both independent browser runs used
one cold capture, one warm-up and five timed runs; exact output parity held,
with zero harness, console or request errors. The first run measured 1.009x
synthesis ratio (2.649 s candidate vs. 2.673 s baseline); the repeat measured
1.252x (2.619 s vs. 3.279 s), but the repeat baseline spread was 827 ms versus
132 ms for the candidate. This is not stable enough to promote or claim a P2
speedup. Keep the flag opt-in pending paired/interleaved timing and concurrent
session-safety review. P2 remains incomplete.

The reusable-input path now serializes buffer writes and `session.run()` per
acoustic session via a promise queue (`acousticRunQueues87`), avoiding mutable
Tensor reuse races if callers overlap. The queued build passed another five-run
desktop browser check (`P2-Integrated-Reuse-Inputs-Queued.json`): exact output,
zero harness errors, but candidate synthesis was slower (2.479 s vs. 2.428 s,
0.979x). Memory remained unchanged at 107,479,040 bytes of peak WASM memory.
This fails the performance gate; keep the optimization opt-in and do not claim
or promote a P2 improvement.

P2 now has an explicitly interleaved browser protocol (`V80_INTERLEAVED=1`):
five fresh-context baseline/candidate pairs in alternating AB/BA order, each
with separate cold capture, one warm-up and one timed run. The harness records
pair-level output hashes/codes/stops and only accepts an interleaved candidate
when every pair is exact and the median paired synthesis ratio exceeds 1.
`P2-Integrated-Reuse-Interleaved-Repeat.json` passed exact output in all five
pairs (92,160 samples and identical WAV hashes), with zero harness errors, but
candidate synthesis was slower in three pairs and the median paired speedup was
0.968x. Overall run medians were 2.618 s candidate vs. 2.375 s baseline. This
controlled comparison rejects the reusable-input candidate; keep it disabled by
default and do not promote it. P2 remains incomplete.

A narrower candidate reuses only immutable position-ID Tensor objects while
still creating fresh token-input Tensor objects (`V87_REUSE_POSITION_IDS=1`;
`V87_REUSE_ACOUSTIC_INPUTS=0`). Evidence in
`P2-Integrated-PositionIds-Interleaved.json`: exact codes/stops/WAV hashes for
all five pairs, but the median paired synthesis ratio was 0.984x (candidate
slower); one trial also recorded a browser AudioContext device/renderer error.
The run is not accepted and this candidate remains off by default. The mutable
input reuse candidate also remains unqualified. No P2 performance improvement
is established.

Another P2 trial reuses per-session shape-specific token-input Tensor storage
but allocates position IDs normally (`V87_REUSE_INPUT_SHAPES=1`; all other V87
flags off). The interleaved evidence
`P2-Integrated-InputShapes-Interleaved.json` has five exact pairs, but the
median paired synthesis ratio is 0.966x and overall candidate synthesis median
is 2.819 s vs. 2.542 s baseline. It is rejected and remains disabled. Three
integrated allocation-reuse variants now have exact parity evidence but no
repeatably qualified performance improvement; ONNX remains authoritative and
P2 remains incomplete.

A fixed position-array cache (`V87_REUSE_POSITION_ARRAYS=1`) was also tested in
two independent interleaved browser runs. Both runs had exact output in all
five pairs and zero harness errors. Paired median ratios were 0.976x and
0.983x; their candidate arms were not faster. This micro-optimization is
rejected and stays off. Do not promote any of the P2 allocation-only candidates.

The next distinct P2 candidate replaces the JavaScript stable top-25 insertion
scan with an exact-order bounded min-heap (`V87_HEAP_TOPK=1`). It consumes the
same ONNX-produced scores and preserves descending-score/token-ID tie order.
`P2-Integrated-HeapTopK-Interleaved.json` recorded exact output on all five
interleaved pairs and zero harness errors, but candidate synthesis median was
2.659 s vs. 2.538 s baseline and paired median speed ratio was 0.954x. It is
rejected and stays disabled. P2 remains incomplete.

The native JavaScript sort alternative (`V87_NATIVE_SORT_TOPK=1`) was also
integrated behind a flag. The same five-pair interleaved gate in
`P2-Integrated-NativeSortTopK-Interleaved.json` passed exact output on all
pairs with zero harness errors, but the paired median synthesis ratio was
0.9755x and overall candidate synthesis median ratio was 0.9528x (2.715 s vs. 2.587 s
baseline. Reject it and keep it off. None of the alternative top-k or
allocation-only paths qualifies for promotion.

`V87_REUSE_FEED_OBJECT=1` tests reusing only the JS object passed to ORT while
still creating fresh input/position tensors and awaiting every run. Its
interleaved five-pair report (`P2-Integrated-FeedObject-Interleaved.json`)
preserved exact output with zero harness errors, but paired median ratio was
0.9676x (overall medians 2.981 s candidate vs. 2.884 s baseline). This is
rejected, remains off, and P2 has no qualified candidate.

The stop-token maximum loop (`V87_STOP_MAX_LOOP=1`) replaces only the spread
call used to compute the maximum stop score; the comparison remains `score[6] ===
max`. In `P2-Integrated-StopMaxLoop-Interleaved.json`, all five pairs matched
exactly (each WAV hash identical and 92,160 samples; zero harness errors). The
paired median synthesis ratio was 0.9987x, so the candidate was not accepted
despite a favorable unpaired overall median. Keep it disabled; P2 remains
incomplete.

The next distinct sampler trial (`V87_HISTORY_MARKS=1`) replaces construction
of a per-frame `Set` with a reusable typed-array visitation stamp, preserving
one penalty per unique history token. `P2-Integrated-HistoryMarks-Interleaved.json`
shows exact output in all five pairs and zero harness errors, but median paired
synthesis ratio is 0.9879x (candidate slower). It is rejected and remains off.

The next distinct end-to-end P2 trial targets decoder-feed packing: the
experimental `V87_DIRECT_CODEC_PACK=1` fills the final `Int32Array` directly,
avoiding `frames.flat()` and the intermediate nested array. The ONNX decoder
and acoustic model are unchanged. In
`P2-Integrated-DirectCodecPack-Interleaved.json`, all five pairs were exact
(same WAV hash, 92,160 samples; zero harness errors), but paired median
synthesis ratio was 0.924x (candidate median 2.782 s vs. baseline 2.570 s).
Reject it and keep the flag off. P2 remains incomplete.

An opt-in attempt to extend the browser harness with production UI cancellation
and recovery (`V88_UI_CANCEL_PROBE`) was not reliable: the automation did not
observe the UI generation entering its expected running state before timeout,
and the failed run also produced an aborted blob request. The probe code was
removed rather than treating that result as evidence about application
cancellation. P3 UI-path cancellation/recovery and app-scale resource peaks
remain unverified; the existing lane coordinator tests are not a substitute.

Follow-up P3 probe attempt: `P3-Production-UI-Cancel-Recovery-Probe.json`
records a recovery generation with 92,160 samples, the expected WAV hash, 384
acoustic code values and a stop flag, plus heap/WASM samples. However the probe
did not observe the real UI entering the running state before generation
finished (`stopObserved: false`); an aborted blob request was also logged. This
does not establish cancellation or its resource peak. The unreliable harness
branch was removed again. P3 remains blocked on a browser-driven cancellation
signal that can run while generation is active, plus production UI concurrency
and app-scale resource validation.

A second attempt (`P3-Production-UI-Cancel-Recovery-Probe-ExternalPoll.json`)
started the production Generate handler without awaiting it, then let Playwright
poll from outside the page. After yielding, the page was already back to
`goEnabled: true` / `stopHidden: true`; it never observed an active cancellable
interval. The subsequent recovery generation matched the known hash and sample
count, but this is not cancellation evidence. The external-poll experiment was
removed. A reliable P3 UI cancellation/concurrency/resource probe remains
unverified; no unsafe sentence scheduling was enabled.

The mutation-observer attempt (`P3-Production-UI-Cancel-Recovery-
MutationObserver.json`) showed the Stop button can be observed and clicked, but
the app remained at `Stopping…` and did not reach the expected stopped state
within the timeout. One iteration observed a sample (heap 275,370,104 bytes;
WASM 107,479,040 bytes), but an aborted blob request occurred and recovery did
not establish a clean post-cancellation state. Skipping awaits on stream and
decoder preparation in the `stopped` cleanup path was tested in
`P3-Production-UI-Cancel-Recovery-Probe.json`; the UI still stalled at
`Stopping…`. That change was reverted. P3 remains incomplete and needs targeted
investigation of stream cancellation or the active inference operation.

Follow-up added a post-`frameStep` abort check in `engine.js`, so an
uninterruptible in-flight inference is allowed to settle but no next frame is
embedded or scheduled after Stop. The UI probe's first run observed Stop, then
returned Generate to enabled and matched recovery exactly against the cold run
(WAV SHA-256 `010be4ec2630a554154b6ea9b0fc62cc4e61afc6cd7bfcadfdf003d1df46e415`,
92,160 samples, 384 codes, matching stop flags); however status remained
`Stopping…`, so it did not pass the UI completion assertion. A rerun likewise
left status at `Stopping…` despite Generate being enabled and Stop hidden. The
probe records heap/WASM peaks but cannot qualify cancellation until the status
transition is deterministic. A subsequent attempt to normalize the stopped
status in the production `finally` path still failed the probe with controls
enabled and Stop hidden but status `Stopping…`; therefore the inconsistency is
not resolved. No claim of inference preemption is made.

A per-Generate cancellation token now records Stop independently of the shared
`stopped` flag; the stopped run's `finally` writes the terminal message from
that token. The benchmark probe targets an active `Generating · N frames`
status update, waits 10 ms with a guard against completion, then clicks the
production Stop button. The real UI probe now passes: Stop was clicked while
the run was active, status settled to `Generation stopped.`, Generate was
enabled, Stop hidden, and two resource samples recorded peak heap
326,080,405 bytes and WASM 107,479,040 bytes. Recovery exactly matched the cold
run (92,160 samples, 384 acoustic codes, matching stop flags and WAV SHA-256
`010be4ec2630a554154b6ea9b0fc62cc4e61afc6cd7bfcadfdf003d1df46e415`). This
qualifies the Stop/recovery probe for this headless CPU setup only; P3
concurrency and app-scale resource qualification remain outstanding.

The production UI concurrency/resource probe ran the four-sentence case with
UI width requested as four while using CPU inference. The scheduler reported
one lane and `parallel:false`; generation completed two segments with 1,712
acoustic code values and two stop flags, and exact baseline output parity.
Peak heap was 338,462,772 bytes and WASM peak was 107,479,040 bytes. The
one-pair timing was 12,895.4 ms candidate versus 12,770.6 ms baseline (not a
performance claim or accepted P2 result). Evidence is in
`P3-Production-UI-Concurrency-Resource-Probe.json`. This verifies serial
fallback in this CPU UI scenario only, not concurrent lane execution or
app-scale peak resource qualification.

Five paired warm UI runs were then collected in
`P3-Production-UI-Concurrency-Resource-5Warm.json`. All five candidate runs
reported requested width four but one CPU lane, `parallel:false`, two ordered
segments, 1,712 acoustic code values and two stop flags; all matched baseline
exactly with zero harness errors. Median heap peaks were 290,690,374 bytes
(baseline) and 293,128,560 bytes (V8.0); WASM peak was 107,479,040 bytes in
all runs. Candidate median synthesis was 11,919.7 ms versus baseline
11,867.7 ms (0.9956x), so no performance candidate is promoted. This provides
repeatable evidence for the production CPU serial fallback and these case
resource peaks, not for concurrent CPU lanes or app-scale peak qualification.

Higher-load UI resource probe (eight generated sentences; five paired warm
runs) is recorded in
`P3-Production-UI-Concurrency-Resource-8Sentences-5Warm.json`. All five runs
preserved exact output and had zero harness errors. The CPU scheduler remained
at one lane with `parallel:false`; each run yielded three segments, 3,552
acoustic code values and three stop flags. Median heap peak was 306,653,219
bytes baseline and 311,288,499 bytes V8.0; WASM peak was 107,479,040 bytes in
every run. Median synthesis was 27,727.8 ms baseline versus 29,141.8 ms
candidate (0.9515x), so this is not promoted as a speedup. It adds evidence for
this headless case only; concurrency and release-scale peak qualification
remain open.

Maximum-width UI probe:
`P3-Production-UI-Concurrency-Resource-Width8-3Warm.json` requested sentence
width 8 and used the eight-sentence case, with CPU inference forced serial. All
three warm paired runs had exact baseline output and zero harness errors. Every
run reported one lane and `parallel:false`; the app processed three sentence
segments, 3,552 code values, and three stop flags. Median heap peak was
321,401,419 bytes baseline and 322,512,604 bytes V8.0; WASM peak stayed
107,479,040 bytes. The three-run paired synthesis ratio was 1.0360x (baseline
29,629 ms, V8.0 28,599.3 ms). Since this is below the five-warm-run
repeatability gate, it is not a P2 candidate or speedup claim. It adds
maximum-requested-width resource/scheduler evidence only; P3 actual concurrent
lanes and app-scale release peaks remain unverified.

Maximum-width production UI follow-up (five paired warm runs) is in
`P3-Production-UI-Concurrency-Resource-Width8-5Warm.json`. With width 8
requested and CPU forced, all five V8.0 runs reported one lane and
`parallel:false`, three generated segments, 3,552 acoustic code values and
three stop flags. Every warm output matched baseline and the harness recorded
zero errors. Median synthesis was 27,077.5 ms versus 29,114.2 ms baseline
(1.0752x); the harness marked this case accepted, but it is not a distinct P2
optimization and does not imply CPU concurrency. Cold run was separate, with
5,286.9 ms model initialization and 866,880 audio samples. Median combined
heap+WASM peaks were 417,571,042 bytes candidate and 418,844,853 bytes
baseline; candidate heap median was 310,092,002 bytes and WASM was
107,479,040 bytes on all five runs. Treat this strictly as a headless UI
serial-path observation; the isolated P2 repeatability gate is not replaced,
and app-scale resource qualification remains outstanding.

Combined maximum-width production UI probe:
`P3-Production-UI-Width8-Concurrency-Cancel-Recovery-Combined.json` requests
width 8 on the eight-sentence CPU case and enables both the production
concurrency probe and Stop/recovery probe. Across the cold capture plus three
warm reports, the concurrency probe requested width 8 but observed one lane and
`parallel:false`, with three ordered segments and safe serial fallback. Exact
baseline parity held and the benchmark reported zero errors. Stop was clicked
while generation was active; the UI reached `Generation stopped.`, re-enabled
Generate, hid Stop, and returned ready in 85.8 ms. Recovery matched exactly:
866,880 samples, 3,552 codes, three true stop flags, WAV SHA-256
`e55e9b3194430e7005431b183e89e1fbad4e913b4404478709bae6c1a45a0f2a`. Peak
combined heap+WASM across cold/warm captures ranged 409.2–439.8 MB; the
cancellation probe sampled 285,837,090 bytes heap and 107,479,040 bytes WASM.
This strengthens CPU serial-fallback and cancellation evidence, not concurrent
lane execution. The 3-warm synthesis ratio (1.244x) is below the established
five-warm performance gate and is not promoted. Release-scale qualification
remains open.

High-load Stop/recovery follow-up:
`P3-Production-UI-Cancel-Recovery-Width8.json` completed the production UI
cancellation probe for the eight-sentence case. Stop was observed/clicked in
the active run; status settled to `Generation stopped.`, Generate re-enabled,
Stop hidden, and stop-to-ready was 67.2 ms. Two cancellation-time samples
recorded heap 289,251,060 bytes and WASM 107,479,040 bytes. Recovery exactly
matched the cold reference: 866,880 samples, 3,552 acoustic code values, three
true stop flags, SHA-256
`e55e9b3194430e7005431b183e89e1fbad4e913b4404478709bae6c1a45a0f2a`.
The overall one-warm comparison was slower (25,725.3 ms candidate vs.
23,928.2 ms baseline; 0.9301x), so it is not performance evidence. This
qualifies cancellation/recovery for this headless CPU high-load case only;
concurrent lanes and release-scale resource peaks remain unverified.

Repeatability follow-up for the high-load cancellation gate: three independent
fresh-browser runs are recorded in
`P3-Production-UI-Cancel-Recovery-Width8-Repeat{1,2,3}.json`. All three had
zero harness errors; Stop was observed and clicked during active generation,
the UI settled to `Generation stopped.`, and recovery exactly matched the cold
reference in every run (866,880 samples, 3,552 codes, three true stop flags,
WAV SHA-256 `e55e9b3194430e7005431b183e89e1fbad4e913b4404478709bae6c1a45a0f2a`).
Stop-to-ready measured 58.8/62.4/68.1 ms, with two resource samples each;
cancel-time heap peaks were 290,785,947 / 289,107,190 / 289,518,607 bytes and
WASM was 107,479,040 bytes in all runs. This demonstrates repeatable
cancellation/recovery for the headless CPU eight-sentence case. Ordinary
single-warm synthesis ratios varied 1.037/0.981/0.899x, so they are not a
qualified speedup. P3 concurrent lanes and release-scale resource qualification
remain open.

P4 desktop capability and production-path smoke: installed Chrome 154 was
launched headed on a secure loopback origin, unlike the missing Playwright
bundled executable. `P4-Headed-Chrome-WebGPU-Capability-Probe.json` records a
real NVIDIA/Pascal adapter, successful `requestDevice()`, and a created storage
buffer. The existing benchmark harness now has opt-in headed mode and device,
audio, acoustic engine/kernel, and schedule selections; defaults remain
headless CPU. A one-run short production GPU smoke is in
`P4-Headed-WebGPU-Production-Path-Smoke.json`: V8.0 used WebGPU backbone and
decoder plus GPU acoustic `tile8-merge-int` in joint mode, with
`verifiedGPU:true`, 23 GPU/joint frames, no fallback, and exact baseline output
(88,320 samples, 368 codes, stop=true, WAV SHA-256
`a4c6a775931517da0b65e1a8344db50a020478e6caf6dddb75e11db8bc8a2fde`). This is
one short smoke, not P4 release qualification: there are no five-run
short/medium/long or 1/2/4/8 sentence GPU matrices, no sustained playback run,
and no physical mobile/Safari/iOS coverage. The one-pair synthesis was slower
(847.8 ms candidate vs. 809.1 ms baseline); do not claim a speedup.

Follow-up headed desktop GPU matrix: `P4-Headed-WebGPU-1-2-4-8-5Warm.json`
contains five warm paired runs plus a separate cold run for 1/2/4/8-sentence
documents, with joint WebGPU backbone, acoustic `tile8-merge-int`, and decoder.
All 20 candidate warm runs report `verifiedGPU:true`, joint mode, no fallback,
exact baseline WAV/codes/stops, and zero harness errors. Synthesis median
candidate/baseline ratios were 1.0143x (1 sentence), 0.9975x (2), 1.0049x (4),
and 0.9870x (8); this is correctness/coverage evidence, not a consistent GPU
speedup. Warm real-time medians were 2.35/2.30/2.31/2.30x respectively, but
the test audio is not a sustained long-form playback soak. A separate five-warm
long-caption run, `P4-Headed-WebGPU-Sustained-Long-5Warm.json`, was also exact
and verified GPU, with 3.506 s median synthesis (3.620 s baseline), but every
run recorded one playback underrun. This fails a clean sustained-playback gate;
the underrun requires diagnosis and rerun. Neither report qualifies release
P4. Physical mobile, Safari/iOS, and a broader sustained soak remain outstanding.

The earlier long-caption underrun did not reproduce after adding a second
untimed warm-up. Rerun evidence is in
`P4-Headed-WebGPU-Long-2Warmup-Rerun.json`: five warm GPU runs plus cold, each
`verifiedGPU:true`, joint mode, exact baseline output (410,400 samples, 1,680
codes, stop flags `[true,true]`, WAV SHA-256
`7a4fa667fe3d5829943b46435752b6a22c3b1b47f5ac62e4f67a4a74fb772959`) and
zero playback underruns. The 8.55-second audio document had a 2.285 s median
synthesis time versus 3.675 s baseline (1.608x) and 3.741x real time. This
resolves the previously observed short-caption harness underrun for this
configuration, but it is still a browser playback smoke, not an extended
multi-minute soak or target-device release qualification. GPU matrix timing
varies by case, and P4 mobile/Safari tests remain outstanding.

Correction from an extended ten-run soak: the underrun in the shorter long
caption was not resolved. `P4-Headed-WebGPU-Sustained-Long-10Warm.json` used two
untimed warm-ups and ten timed runs, plus a separate cold capture. All 11
captured candidate runs were verified joint GPU with the same exact WAV hash,
410,400 samples, 1,680 codes, and `[true,true]` stop flags, but all 11 report
one underrun. Baseline median synthesis was 3,630.15 ms and candidate 3,630.59
ms (0.9999x), so there is no performance gain here. The earlier five-run
zero-underrun rerun appears to have depended on that capture/run's timing; it
does not establish stability. Keep the playback gate failed and investigate
the ring's initial starvation/counter behavior before any clean-soak claim.
Candidate sampled peaks were 436,946,522 bytes JS heap and 58,458,112 bytes
WASM memory; these desktop numbers do not establish mobile resource safety.

Playback source trace found the active page loads `playback72.js` from its
assembled V7.5 base, while the V8.0 benchmark overlay previously replaced only
`studio.js` and engine assets. Added `vieneu-turbo-v8.0/playback72.js` as an
explicit overlay. The worklet now reports frame-indexed underrun events in
`playbackBuffer`, and studio telemetry includes them. This established that the
underrun is a real starvation after playback has started (not a zero-threshold
startup counter artifact): the initial report locates an empty ring at worklet
frame 131072, quantum 128, `final:false`. A trial increasing startup buffering to
96,000 samples still starved at frame 144000. A 192,000-sample threshold stalled
completion/first-output reporting and was reverted. Keep the actual initial
threshold behavior until a measured, output-equivalent buffering policy can be
validated; the playback gate remains failed.

Validation correction: the first `StartupFix` rerun left the UI playback
incremental mode at its default, so it exercised `SentencePlayback70`, not the
worklet overlay. It is not evidence for the worklet. The harness now has opt-in
`V80_BENCH_GPU_BATCH` and `V80_BENCH_INCREMENTAL` selectors. A proper 10-warm
run using `v2`, joint GPU, batch 2 and incremental 4 is
`P4-Headed-WebGPU-Sustained-Long-10Warm-Worklet.json`. It retained the baseline
WAV hash/sample count but had different acoustic code count (1,696 vs. 1,312),
so strict parity failed; it was slower at 0.965x median synthesis ratio and
recorded one underrun per capture. A three-run diagnostic
`P4-Headed-WebGPU-Worklet-Underrun-Trace.json` adds event location and confirms
the same true starvation at frame 131072. A 96,000-sample threshold probe
`P4-Headed-WebGPU-Worklet-Buffer96k-Probe.json` remained exact but still had one
underrun per candidate run; a 192,000-sample probe did not complete normally and
was reverted. No fix is claimed. The real starvation and strict code-parity
mismatch require separate investigation.

P3 scheduler safety regression hardening: `adaptive-cpu84.js` now unconditionally
keeps CPU execution serial. Caller-supplied worker/validation flags cannot
enable CPU lanes; a future isolated worker factory must be integrated in the
scheduler before that can change. Regression tests cover isolated and
non-isolated serial CPU, both caller flags, scheduler groups, and the UI's
GPU-only batch gate. Verification: `node adaptive-cpu84.test.cjs` passes;
settings tests pass 9/9, sentence-lane tests pass 4/4, and CPU plan stage gates
pass. This prevents unsafe opt-in but does not provide concurrent-lane or
release-scale P3 validation.

Sentence-state factory failure cleanup: `__v88CreateSentenceState()` now creates
the acoustic and decoder sessions with settled-result tracking and releases any
successfully-created ORT session if its peer fails or private backbone setup
throws. This closes a partial-initialization resource leak without changing the
production scheduler. `P3-Sentence-State-Isolation-Ownership-Cleanup-Probe.json`
ran the browser state-isolation suite after the change with zero harness errors:
private ownership, independent histories/KV, equal decoder output (7,680
samples), and five warm exact sentence replay pairs all passed; the two isolated
candidate lanes also matched production in ordered coordinator replay. The
actual normal UI run remained exact at 92,160 samples. This is state/cleanup
evidence only: CPU production scheduling remains serial, and the diagnostic
single-warm timing (0.546x candidate/baseline) is slower and not a performance
claim. No concurrent worker mode is enabled.

Production integration boundary check: the UI's width-based path in
`studio.js` currently calls `generateSentences69()` only when `canBatch69()` is
true (GPU batching); on CPU it falls through to serial `synthesizeOne()`.
`adaptive-cpu84.js::executionPlan()` intentionally clamps CPU to one lane because
the experimental V8.8 state bundle is instantiated on the page thread and has
no worker message/transfer protocol. Its concurrent coordinator probe replays a
single sentence in two isolated states, but does not dispatch independent
production UI segments or make progress concurrently on CPU workers. Wiring
`__v88CreateSentenceState()` directly into `studio.js` would therefore claim
concurrency without providing worker isolation at the execution boundary. Keep
the serial guard. The concrete remaining integration requirement is a dedicated
worker entry point that creates its own state bundle, accepts indexed sentence
jobs/cancel messages, returns ordered PCM/codes/stops, and releases every state
on cancellation or worker failure; only then can the scheduler gate be changed
and the full production-width parity/resource matrix rerun.

Dedicated worker protocol groundwork is now implemented in
`vieneu-turbo-v8.0/sentence-worker88.js`. The worker loads a state module inside
its own realm, initializes it once, serializes jobs against its private mutable
state, carries caller-provided sentence indices through results, transfers code
and PCM buffers, accepts cooperative cancellation by job ID, reports init/run
errors, and closes its state exactly once. A worker module contract is explicit:
it must export `createSentenceState(config)` and return `run(job, control)` plus
`close()`. The file is available through the benchmark overlay and is required
as a delivered resource. `sentence-worker88.test.cjs` passes 9/9 assertions
covering idempotent initialization, indexed ordered messages, serialization,
transferables, cancellation without late output, cleanup, and init-failure
reporting. This is protocol-level integration only: the current model factory
is not yet a worker-loadable module and production CPU scheduling remains
serial. Do not enable CPU concurrency until a worker module uses the isolated
model state and passes end-to-end production UI parity/cancel/resource gates.

Worker bootstrap contract follow-up: `sentence-worker88.js` now resolves the
state-module URL relative to the worker, rejects cross-origin module URLs, and
loads each named model asset itself with same-origin credentials before calling
`createSentenceState(config, assets)`. Asset bodies are private ArrayBuffers in
the worker realm; no mutable page-owned model buffer is shared. Expanded
`sentence-worker88.test.cjs` passes 11/11 checks, including one-time worker-side
asset fetch, same-origin enforcement, initialization cleanup, indexed outputs,
transferable PCM/codes, cancellation and close. This creates a real bootstrap
seam for a worker-loadable model module, but does not yet provide one: the app's
current model payloads are JS globals and the state factory still depends on
page globals. The worker script is delivered by the benchmark overlay, but is
not connected to UI dispatch. CPU concurrency remains disabled; exact
worker-backed model parity, production cancellation/recovery and concurrent
resource qualification are still required.

Worker-loadable state-module draft: added
`vieneu-turbo-v8.0/sentence-state-worker88.mjs`, an ES module with no DOM/page
global references. It accepts five named model buffers plus ORT/runtime,
tokenizer and voice configuration, initializes private WASM backbone and
one-thread acoustic/decoder ORT sessions in the worker, then exposes indexed
job-compatible `run()` output (codes, stop, PCM) with cancellation checks
between acoustic channel/frame steps and deterministic sampling. Session setup
uses `allSettled` cleanup for partial failures. The benchmark serves the module
as a required overlay asset. `node --check` and Node ESM import/tokenizer smoke
pass. This is an integration draft, not validated production parity: the app
does not yet build the required manifest/config from packaged JS payloads or
voice profile, no actual model run has executed inside a browser Worker, and the
module must be compared against `speak()` before UI dispatch. Serial fallback
remains the only production path; do not enable concurrency.

Real browser Worker parity probe: `V88_WORKER_STATE_PROBE=1` in
`bench-v80.cjs` now loads the package's real CPU model payloads and runs the
new module inside a dedicated Worker, then replays the same short sentence
through production `speak()` in the page. Artifact:
`P3-Worker-State-Real-Asset-Parity-Probe.json`. The probe completed with zero
harness errors and exact parity: 384/384 acoustic codes, stop=true, and
92,160/92,160 PCM samples byte-for-byte equal. Resource sampling for the
one-run candidate showed 479,608,151 combined peak bytes vs 432,820,244 baseline;
warm synthesis was 4,436.71 ms vs 2,781.75 ms (0.627x candidate/baseline).
This is one short diagnostic run, not performance qualification, and its higher
peak plus slower timing argue against enabling it. The worker-backed module has
now passed a first isolated real-model parity check, but production UI dispatch
still does not call it and cancellation/recovery plus multi-lane resource
qualification are not yet exercised through the real module. Keep serial
fallback enabled; do not promote this candidate.

Real-worker cancellation/recovery and repeated-run probe:
`P3-Worker-Cancel-Recovery-5Repeat-Resource-Probe.json` adds cancellation of
an active generation, waits for the worker's CANCELLED acknowledgement, then
runs a recovery sentence and four more warm repeats on that same worker/state.
The initial attempt exposed that a chain of resolved ORT promises could starve
worker message events; the state loop now yields one task after each completed
frame so CANCEL can be serviced. The passing probe reports zero harness errors,
cancel acknowledgement (~16.1 s in this run), exact post-cancel recovery, and
exact codes/PCM on all four repeats. Worker WASM memory stayed at 107,479,040
bytes across those outputs. The browser benchmark's page-side peak combined
heap/WASM sample was 482,662,733 bytes vs 433,528,595 baseline; synthesis was
2,667.35 ms vs 2,476.43 ms (0.928x). Important measurement boundary: browser
`performance.memory` is page-scoped, not worker-scoped, so this does not give a
complete worker heap peak or multi-worker aggregate. It is single-worker,
single-sentence evidence only. Production UI dispatch is still serial; no
concurrency is enabled or qualified.

Two-worker concurrent resource probe: `V88_WORKER_COUNT=2` now initializes two
independent real-model workers and dispatches three simultaneous rounds of one
sentence to both, while also retaining cancel/recovery and serial-output parity
checks. Artifact: `P3-Worker-2Lane-3Round-Resource-Probe.json`. All six worker
results had exact codes and PCM; each worker reported 107,479,040 bytes of
backbone WASM memory (214,958,080 bytes combined backbone WASM, excluding both
ORT heaps and other worker allocations). Concurrent round wall times were
2,936.9, 2,918.6 and 3,398.2 ms. The probes also passed cancel acknowledgement,
exact recovery, and two repeated warm worker jobs. The ordinary benchmark
comparison showed exact output and a single-run 1.019x ratio, but this is not a
measurement of the two-worker dispatch—the worker experiment is diagnostic and
separate from production UI generation. Sampled page combined peak was
484,968,563 bytes vs 434,382,498 baseline, and browser `performance.memory`
does not include worker heap. `studio.js::canBatch69()` remains strictly GPU
gated and production CPU dispatch remains serial. The two-worker diagnostic is
not enough to qualify production concurrency: worker heap/ORT peaks are not
fully observable here, and release-scale / multi-device repetitions are still
missing.

Worker-realm heap observability follow-up: the worker protocol now samples
`performance.memory.usedJSHeapSize` every 25 ms when exposed by the runtime and
reports `supported/currentBytes/peakBytes/samples` alongside per-worker WASM
size; it stops the sampler on close. Tests now cover supported readings and
sampler cleanup (worker protocol suite 13/13). In Chromium's dedicated Worker
realm used for `P3-Worker-2Lane-WorkerHeap-3Round.json`, the API is not exposed:
both workers explicitly report `supported:false`, null heap bytes, zero
samples. This is a useful negative result, not zero memory. All 6 concurrent
outputs remained exact, each worker WASM was 107,479,040 bytes, cancel/recovery
passed, and concurrent round times were 3,069.9 / 3,313.8 / 3,363.0 ms. The
candidate page-side peak remained 483,876,165 vs baseline 431,322,386 bytes;
warm UI benchmark ratio in this one run was 1.150x but is not worker-dispatch
timing. The runtime cannot provide worker/ORT heap peaks here, so complete
resource qualification remains blocked by instrumentation/platform support.

Production UI width-8 serial-fallback repetition:
`P3-Production-UI-Width8-SerialFallback-5Warm-Repeat.json` ran one cold, one
warm-up, and five warm generations of an eight-sentence CPU request with
sentence width 8 requested. Every V8.0 run recorded `observedLanes: 1`,
`observedParallel: false`, ordered outputs, and exact baseline/candidate output;
the combined probe exited with zero harness errors. The five warm synthesis
median was 27,261.16 ms vs 26,938.82 ms baseline (0.988x), with candidate spread
1,545.07 ms. No performance qualification: the timing did not pass the gate.
This is production UI validation of the existing safe serial fallback, not
worker-backed CPU dispatch. `canBatch69()` remains GPU-only; actual CPU worker
dispatch is still absent.

Current-turn production-dispatch gate rerun: the width-8 UI probe ran one cold,
one warm-up, and five warm generations. It reports zero harness errors, exact
output, one observed CPU lane (`parallel:false`) on each run, and ordered
three-segment output. Candidate median was 27,261.16 ms vs. 26,938.82 ms
baseline (0.988x), so it does not pass a speed gate. This validates the safe
production fallback only, not CPU worker dispatch.

CDP worker-memory instrumentation feasibility: Worker targets can be
discovered with CDP, but `Runtime.getHeapUsage` is unsupported by this Chrome
build, and the worker realm exposes no `performance.memory`. Do not infer
worker/ORT heap from page metrics. Complete resource qualification remains
unproven and needs explicit allocator/runtime instrumentation or a browser build
with worker-target heap support.

Worker-state lower-bound telemetry was added in
`sentence-state-worker88.mjs`: it reports bytes for fetched model/ORT buffers,
private backbone WASM memory, the retained last PCM result, their summed known
resident bytes and the maximum observed known-byte sum. It explicitly marks
this as a lower bound and reports `ortHeapBytes: null` because ORT allocator
internals remain opaque. The worker protocol preserves state telemetry beside
the optional browser heap sample; regression suite now passes 14/14 including
resource-field preservation. This improves the supported accounting boundary
but is not complete worker/ORT heap peak qualification and does not enable
production dispatch.

Real-asset lower-bound rerun after the accounting change:
`P3-Worker-2Lane-KnownResource-3Round.json` completes with zero harness errors,
exact codes/stop/PCM, cancellation acknowledgement, and exact recovery. All six
parallel worker results are exact across three rounds. Each worker reports
105,389,873 asset bytes, 107,479,040 backbone-WASM bytes, and 368,640 retained
PCM bytes, for a known-resident lower bound of 213,237,553 bytes per worker
(426,475,106 bytes across two, before any ORT/runtime heaps or other JS object
overhead). ORT heap remains explicitly unobservable/null and worker
`performance.memory` remains unsupported. The benchmark UI candidate was slower
in this one run: 4,343.09 ms vs 3,463.93 ms synthesis (0.798x), with page-side
combined peak 484,482,789 vs 432,600,876 bytes. This rejects promotion; the
experiment is not production dispatch and has no performance qualification.

Diagnostic validation hardening: the worker-probe harness now fails unless
requested repeated jobs and concurrent rounds all return exact codes/PCM, the
cancel/recovery checks pass, and every result contains internally consistent
known-resource lower-bound fields with ORT explicitly marked opaque. This is a
test gate only; no production dispatch was added. `P3-Worker-Resource-Gate-
2Lane.json` passed that gate (zero harness errors, two concurrent rounds, one
repeat, exact stop/codes/PCM, cancellation and recovery true). The worker path
remains slower than baseline at 0.669x synthesis, so the candidate is not
qualified or enabled.

Opt-in production worker dispatch — tested and rejected (2026-12-24):
`V88_PRODUCTION_WORKER=1` now routes the real Generate button through one
isolated CPU sentence worker. It stays off by default. The bridge in `engine.js`
was rewritten before testing: Stop terminates the worker during initialization
as well as a run; script-load failure and crashes reject at once instead of
hanging; one failure is final for that Generate; model blob URLs are revoked;
GPU backbone, acoustic and decoder selections never use it. Desktop Chrome
evidence, driven only by Generate/Stop clicks (`V88_PRODUCTION_PROBE=1`):

- `P3-ProductionWorker-UI-Stop.json`: Stop during init and during a run took
  effect in about 10 ms and 3 ms, produced no later audio or report, and the
  next Generate was exact and worker-synthesized.
- `P3-ProductionWorker-UI-Faults.json`: script 404, init error, run error and
  worker crash each fell back to serial with exact output.
  `P3-ProductionWorker-UI-Fault-Second-Segment.json`: failure on segment two of
  two gave one worker segment plus one serial segment, still exact.
- `P3-ProductionWorker-UI-Pairs-Short.json` and `-Pairs-4Sentences.json`: five
  alternating serial/worker pairs each, same page, all exact. Median synthesis
  ratio **0.532x** (short, 1 segment) and **0.809x** (4 sentences, 2 segments).
  Excluding worker initialization (about 1.7-2.4 s per Generate) it is still
  0.890x and 0.955x; the worker lost all ten pairs on both measures.

Decision: correctness gates pass, the performance gate fails, so serial remains
the default. One worker adds no parallelism, so keeping it warm between
generations could not by itself beat serial. ORT heap is still unobservable.
The harness now also fails a flagged run in which any sentence silently fell
back to serial, since such a run would otherwise look like exact worker parity.

P4 local capability probe `P4-Local-Headless-Capability-Probe.json` confirms
this environment cannot supply GPU qualification: desktop headless Chromium
154 reports `navigator.gpu === false` and no WebGPU adapter, with
`crossOriginIsolated === false`. This is a recorded environment limitation,
not GPU test success. GPU-enabled headed hardware, physical mobile browsers,
and Safari/iOS still require target-device access; P4 remains incomplete.

Distinct sampler P2 trial `V87_SAMPLING_PROB_BUFFER=1` reuses a fixed
Float64Array for the 25 candidate probabilities, retaining the same per-item
`Math.exp` and left-to-right accumulation order. The five-pair interleaved
evidence in `P2-Integrated-SamplingProbBuffer-Interleaved.json` has exact WAV
hashes/codes/stops in all pairs, 92,160 samples per arm, and zero harness
errors. Its paired median synthesis ratio is 0.949x (candidate slower), so it
was not accepted and remains off. P2 remains incomplete.

The runtime-level candidate `V87_ACOUSTIC_MEM_PATTERN_OFF=1` disables ORT's
memory-pattern planning only for the acoustic session, retaining WASM execution
and all ONNX graph calculations. The intent was to avoid planner overhead on
the measured variable-shape KV sequence. Its interleaved report
`P2-Integrated-AcousticMemPatternOff-Interleaved.json` has exact output for all
five pairs (matching WAV hashes, 92,160 samples, zero harness errors), but the
paired median synthesis ratio is 0.918x. Reject it and keep it off; P2 remains
incomplete.

Another separate ORT allocator trial, `V87_ACOUSTIC_MEM_ARENA_OFF=1`, disables
the CPU memory arena for the acoustic session only while leaving memory-pattern
planning and the decoder unchanged. In `P2-Integrated-AcousticMemArenaOff-
Interleaved.json`, all five pairs preserve exact WAV hashes and 92,160 samples
with zero harness errors, but paired median synthesis ratio is 0.9784x. It is
rejected and remains off; P2 still has no qualified candidate.

Distinct thread-setting trial `V87_ACOUSTIC_INTRAOP_TWO=1` requests two
intra-op threads only on the shared acoustic ORT session (the CPU benchmark
runtime already reports two configured workers when requested). Exact parity
held for all five pairs in `P2-Integrated-AcousticIntraOp2-Interleaved.json`
and its independent repeat, but paired median synthesis ratios were 1.019x
and 0.994x, with large baseline variance in the first run. Neither run passed
the harness acceptance gate (which also requires repeatably lower candidate
medians); leave the flag off and make no performance claim. P2 remains
incomplete.

The distinct `V87_ACOUSTIC_PARALLEL_GRAPH=1` candidate requests ORT parallel
graph execution with two intra-op workers for the acoustic session only. Three
five-pair interleaved runs all preserved exact outputs, WAV hashes and 92,160
samples per arm with zero harness errors. Their paired median synthesis ratios
were 1.004x, 1.114x and 0.984x respectively; only one of three runs passed the
harness gate, so the gain was not repeatable. The flag remains disabled by
default and is not promoted. Evidence is in
`P2-Integrated-AcousticParallelGraph-Interleaved*.json`; P2 remains incomplete.

Distinct decoder scheduler trial `V87_DECODER_PARALLEL_GRAPH=1` requested ORT
parallel graph execution with two intra-op workers for the decoder session
only. Two five-pair interleaved runs were exact with matching WAV hashes,
92,160 samples and zero harness errors, but paired median synthesis ratios
were 0.9753x and 0.9525x. This is a repeatable regression, so the candidate is
rejected and remains disabled. Evidence:
`P2-Integrated-DecoderParallelGraph-Interleaved*.json`.

Profile-driven decoder trial `V87_DECODER_INTRAOP_TWO=1` requests two intra-op
workers only for the ONNX decoder session, targeting its measured 4.38 s cost in
the eight-sentence profile. The ONNX graph and acoustic session are unchanged.
`P2-Integrated-DecoderIntraOp2-Interleaved.json` reports exact output in all
five pairs (identical hashes, 92,160 samples, zero harness errors), but paired
median synthesis ratio was 0.9585x and candidate median was 2.583 s versus
2.459 s baseline. Reject and keep the flag off; P2 remains incomplete.

The generalized decoder thread option was then tested at four intra-op workers
(`V87_DECODER_INTRAOP_THREADS=4`) in
`P2-Integrated-DecoderIntraOp4-Interleaved.json`. Exact output held for all five
pairs, with matching WAV hashes, 92,160 samples, and zero harness errors. The
paired median synthesis ratio was 0.9467x (candidate slower); reject and keep
the option off. The decoder thread experiment does not qualify P2.

Distinct decoder scheduler trial `V87_DECODER_PARALLEL_GRAPH=1` requested ORT
parallel graph execution with two intra-op workers for the decoder session
only. Five interleaved pairs were exact with matching WAV hashes, 92,160
samples and zero harness errors, but paired median synthesis ratio was 0.9753x
and candidate peak heap reached 340.5 MB versus 328.5 MB baseline. It is
rejected and remains disabled. P2 remains incomplete.

P1 paired recheck (`V8.6-Packed-Selective-Paired.json`) compared the packed
`cpu81.wasm` path with `cpu86-base.wasm` predecode3 + FP32 group 6 (flags 97).
Five AB/BA pairs each produced identical full-sequence SHA-256 and final-vector
parity. Packed median was 1,560.8 ms with 361.9 ms spread; selective median was
1,237.2 ms with 695.0 ms spread (observed median ratio 1.262x). The layout
requires an additional 117,964,800 bytes (112.5 MiB) of WASM memory: 102.5 MiB
packed versus 215.0 MiB selective. Given only five noisy pairs and the large
memory increase, this is evidence for further study, not promotion. Packed
weights remain the runtime default.

The existing V8.4 real-browser document smoke was rerun after the P0 fix
(`V8.4-Sentence-Audio-Benchmark.json`): 1/2/4/8-sentence cases at one and two
ONNX threads all matched output with zero harness errors. It is one run per
configuration and exercises the existing ordered/serial or batch path; it does
not demonstrate isolated CPU sentence-worker lanes or meet the five-run release
acceptance protocol.

### V8.5 — native backbone threading — complete

- [x] Serve `adaptive-cpu84.js` and `acoustic-kernel83.js` in the V8 overlay.
  Fail runs on missing required scripts, absent telemetry, incomplete cases or
  stale output. Record requested, configured and observed worker counts separately.
- [x] Establish fresh cold-start and warm baselines using the protocol below.
- [x] Prototype a persistent worker pool with shared WASM memory for weights
  and codebooks, private stacks and scratch space, and atomic synchronization.
  Start with one projection, partition output channels and preserve each dot
  product's reduction order. Keep blocking waits off the browser main thread.
- [x] Measure prefill and single-token generation separately. Extend successful
  kernels to Q/K/V, feed-forward and output projections one change at a time.
- [x] Compare backbone/ONNX thread counts `1/1`, `1/2`, `2/2`, `4/2`, `6/2`,
  `8/2` within the available CPU budget. Keep the ONNX cap at two. Fall back
  to one thread without isolation or shared memory; test worker failure and cancellation.

`V8.5-Sweep.json` contains six configurations, five warm runs plus a separate
cold run for short/medium/long, zero harness errors, and exact cross-configuration
WAV hashes/sample counts/acoustic codes/stop flags. The best measured setting is
4 backbone workers / 2 ONNX threads: 1.798×/1.883×/1.776× wall speedup and
1.828×/1.907×/1.786× synthesis speedup for short/medium/long, at 1.488×/1.471×/
1.416× real time. First audio was 1.29/2.83/1.29 s; cold initialization was
5.31/7.14/10.30 s; peak combined memory was 424.3/440.5/393.3 MB. Six and eight
workers were slower overall, so use four for this measured machine, not as a
universal default. The 1/2 arm was slower for short but faster for medium and
long. 1/1 was slower in all cases. Worker failure/cancellation and safe fallback
are covered by `V8.5-Fallback-Test.json`.

### V8.6 — CPU weight layouts and compiler options

- [x] Compare packed 3/4-bit weights with predecoded 3-bit indices and selective
  FP32 expansion. Evaluate FP16, INT8 and hybrid layouts under the same parity
  checks. Keep downloads compressed and record peak memory and preparation time.
- [x] Benchmark fixed-dimension kernels and LTO against Zig `-O3 -msimd128`.
  Test relaxed SIMD only on supported devices with exact output checks.

`V8.6-Probe.json` records 42 rows: 25 exact, 17 rejected lossy rows, with no
probe errors. The fastest exact layout in this Node forward-only probe was
predecoded 3-bit plus FP32 group 6 (1076.5 ms median versus 1266.8 ms for
`cpu81.wasm`; 112.5 MB derived data and 37.8 ms preparation). This is not an
end-to-end browser result and is not promoted yet. FP16, INT8, and some hybrid
layouts changed output and are rejected. Fixed dispatch/LTO did not win
consistently; relaxed SIMD produced byte-identical output to base but no
validated speedup. Browser WAV parity passed for packed and predecode3, but the
five-warm-run long-caption test (`V8.6-Browser-Packed.json` versus
`V8.6-Browser-Predecode3.json`) found packed faster: 6.64 s versus 7.18 s median
synthesis, with 1.324× versus 1.224× real time. Predecode3 used 432.2 MB peak
combined memory versus packed 392.9 MB. Therefore V8.6 layouts are not adopted;
the default remains packed. The browser reports are long-case evidence only,
not a completed short/medium/long V8.6 matrix.

After restoring the V8.9 script order, the five-warm-run matrix
`V8.6-Predecode3-FP32G6-Matrix.json` passed exact output for short/medium/long
with zero harness errors. With 4 backbone / 2 ONNX threads, synthesis medians
were 1.406/2.895/6.473 s and real-time rates 1.365×/1.437×/1.358×. Peak
combined memory was 536.1/552.3/500.6 MB; long synthesis spread was 818 ms.
This is a promising candidate but not yet an accepted V8.6 speedup: compare it
against packed in interleaved same-session conditions, and evaluate its large
memory increase before considering any default change. Downloads remain
compressed and the runtime default remains packed.

### V8.7 — acoustic inference integration

- [x] Profile individual ONNX operators and dispatch overhead. Compare the
  highest-cost operation directly with a native candidate on real model inputs.
- [x] Test persistent buffers, fused normalization/quantization, gate/up
  projections and stable top-k separately. Retain ONNX as the reference and fallback.

`V8.7-ORT-Operator-Profile.json` records 420 ORT node events over a prefill and
five sequential KV steps on the real acoustic model. `DynamicQuantizeMatMul`
was the largest aggregate operator (9.672 ms/18 calls), followed by
`MatMulIntegerToFloat` (8.189 ms/12 calls). The profile used deterministic
768-wide synthetic embeddings, so it identifies graph costs but is not a
real-prompt workload timing. The standalone candidate report
`V8.7-Acoustic-Candidates.json` found stable top-k and persistent scratch
correctness-preserving, but neither constitutes an accepted end-to-end win;
fused norm/quant retained quantized codes but changed FP32 intermediates by up
to `2.384e-7`. No candidate replaces ONNX.

### V8.8 — parallel sentence generation — blocked pending isolated state

- [ ] Share immutable weights where supported. Isolate KV caches, tensors,
  sampling history, per-sentence seeds and decoder state. Return audio in order.
- [ ] Compare sentences × backbone threads `1×1`, `1×4`, `2×2`, `4×1` and,
  on larger machines, `4×2` and `8×1`. Include ONNX workers in the total budget.
  Test ordered playback, cancellation and serial recovery on worker failure.

The current CPU runtime shares model/KV/scratch state and has no per-sentence
worker lanes. Parallel sentence generation is not safe to enable until that
state is separated and output/order/cancellation parity can be gated.

### V8.9 — adaptive tuning and startup

- [ ] Reuse sessions, workers and buffers across requests. Measure cold starts,
  first audio and sustained throughput separately for interactive and batch use.
- [x] Cache validated settings by hardware, runtime and model version. Revert
  to conservative defaults on memory pressure, capability changes or failure.

The settings-cache unit suite passes 8/8 (`V8.9-Settings-Test.json`). Runtime
selection is wired through `adaptive-settings89.js` into `engine.js`; cached
ONNX thread selection is now applied before the ORT runtime is created. The
browser report `V8.9-Adaptive-Long.json` records the selected 4/2 setting and
exact output, with five warm runs and a separate cold run. Its candidate medians
were 9.56 s synthesis, 0.920× real time, 1.94 s first PCM, 14.05 s cold start,
and 409.8 MB peak combined memory. This is materially slower than the prior
V8.5 long run (6.21 s synthesis, 1.416×, 1.29 s first PCM, 10.30 s cold start),
so it is not evidence of an adaptive-settings speedup. The comparison is not
interleaved and had high timing spread; investigate the regression and repeat
paired runs before accepting V8.9 tuning or session-reuse claims. V8.5 fallback
browser tests initially failed because the test server did not overlay the new
script; after fixing the overlay, all 7/7 fallback scenarios pass.

P0 script ordering is fixed in `index.html`, and the browser benchmark exposes
`V89_CACHE_REQUESTED=0` to disable persistence for A/B runs. With cache enabled,
`P0-Adaptive-On-Long.json` records `source: "cached"` and selected 4/2 in all
six cold/warm profiles, exact output, zero errors, 6.70 s synthesis median,
1.312× real time, 1.37 s first PCM, 11.76 s cold start and 410.7 MB peak
combined memory. The first run creates the validated cache entry; subsequent
runs demonstrate actual cache reads. This repairs the prior telemetry-only
miswiring, although a cache-on/cache-off interleaved performance advantage is
not established.

The cache-off comparison `P0-Adaptive-Off-Long.json` also passed exact output
with zero errors and five warm runs: 6.76 s median synthesis, 1.300× real time,
1.43 s first PCM and 409.4 MB peak combined memory. The cache-on run was 6.70 s
and 1.312×, which is within ordinary run-to-run variation; persistence is
correctness-tested but has no demonstrated throughput benefit. Its expected
value is reusing validated choices across page/model startups.

### V9.0 — release validation

- [ ] Validate Turbo on desktop and mobile, with and without isolation. Check
  GPU behavior, CPU fallback, compressed asset sizes and sustained playback.
  Transfer proven changes to Nano after Turbo reliably reaches real-time.

**Experimental targets** (audio seconds per synthesis second): V8.5 1.0–1.3×,
V8.6 1.2–1.6×, V8.7 1.3–1.8×, V8.8 2–3× for long documents. These are goals.

**4+2 threads is the desktop CPU default (2026-12-24).** Until now nothing in
the app set thread counts, so visitors always ran 1+1 and never got the V8.5
gain. With no override, CPU generation now uses 4 backbone / 2 ONNX threads when
the page is cross-origin isolated with shared memory, has at least 8 logical
cores, reports no less than 4 GB, and is not a phone or tablet. Everything else
keeps one thread, and pool failure still falls back to serial. GPU and original
CPU modes are unchanged. Supporting fixes: ONNX no longer opens before the
choice is made; the settings key is v2 so saved 1+1 entries cannot mask the
default; an explicit `V85_BACKBONE_THREADS`/`V80_CPU_THREADS` always wins.

`V9.0-Default-Threads-Paired.json`: app default vs forced 1+1, both V8.0, five
alternating fresh-context pairs per caption. Default was faster in all 15 pairs
with exact codes, stops and WAV hashes.

| Caption | Median synthesis speedup | Range | Real time | Peak heap + WASM |
|---|---:|---:|---:|---:|
| Short | 1.50x | 1.35-1.70 | 0.74 -> 1.06 | 432 -> 440 MB |
| Medium | 1.46x | 1.41-1.88 | 0.72 -> 1.05 | 436 -> 442 MB |
| Long | 1.67x | 1.49-1.81 | 0.58 -> 0.99 | 382 -> 402 MB |

This is below the V8.5 sweep's 1.79-1.91x, which compared against V7.5 in a
separate session. The report lists `net::ERR_ABORTED` for blob URLs in both
arms; there were no console errors or failed runs. `fallback-v85.test.cjs`
passes 15/15 scenarios, eight of them new default-selection cases.
Limits: one 16-thread PC in desktop Chrome. Hosting must send COOP/COEP or the
app stays on one thread. After another device was used on the same page, CPU
runs 4+1, because ONNX fixes its thread count when first opened.

**V8.0 vs V7.5, each with its own defaults (2026-12-25).** Five alternating
fresh-context pairs per caption, exact codes/stops/WAV in all 30 pairs.
`V9.0-vs-V7.5-CPU.json` (V8.0 at 4+2 threads) and `V9.0-vs-V7.5-GPU.json` (headed
Chrome, NVIDIA Pascal, full GPU path, batch 2, one extra warm-up). The V7.5 arm
is its assembled app, which takes `studio.js`/`assets70.js` from V7.3.

| Path | Caption | V7.5 | V8.0 | Median paired speedup | V8.0 real time |
|---|---|---:|---:|---:|---:|
| CPU | Short | 2,720 ms | 1,754 ms | 1.54x | 1.09x |
| CPU | Medium | 5,982 ms | 3,874 ms | 1.53x | 1.07x |
| CPU | Long | 12,311 ms | 8,258 ms | 1.69x | 1.06x |
| GPU | Short | 729 ms | 747 ms | 1.01x | 2.57x |
| GPU | Medium | 966 ms | 950 ms | 1.02x | 4.13x |
| GPU | Long | 3,272 ms | 3,263 ms | 1.00x | 2.64x |

CPU was faster in all 15 pairs. GPU is unchanged within noise. The long caption
had one playback underrun in every timed run, on both versions and both paths.
Logged errors were aborted blob requests and ONNX placement warnings, in both
arms.

**Long-caption underrun, cause (2026-12-25).** Not a glitch: default playback
(`SentencePlayback70`) starts segment one the moment it is decoded, and nothing
is queued until segment two is complete. On the long caption segment one lasts
1.92 s plus a 0.15 s pause, but segment two takes longer than that to make.
Estimated from the ten V8.0 runs in `V9.0-vs-V7.5-*.json` (total synthesis minus
first PCM minus 2.07 s), the silence is 3.0-4.6 s on CPU (median 4.4) and
0.39-0.50 s on GPU (median 0.46). The saved WAV is unaffected. The existing
`startWorklet` deferral covers only stateful/hybrid playback.

**Fix (2026-12-25).** `PlaybackHold90` in `playback72.js` holds complete-sentence
playback of multi-part text until the predicted remaining work fits the queued
audio (text length x measured speed, 1.15 margin). The start is placed on the
audio clock ahead of time, because CPU decoding blocks page timers for about
1.8 s, and is moved earlier if a part arrives early. One-part text and the
stateful/hybrid modes are unaffected; generated audio is unchanged.

`V9.0-Playback-Hold-{GPU,CPU,GPU-3Part,CPU-3Part}.json`, cold and warm runs of
two- and three-part text: V7.5 underran in 17 of 42 runs, V8.0 in 2 of 42 (0.45 s
on GPU, 0.21 s on CPU, beyond the normal pause). All output exact. Both were
parts slower than predicted; an estimate cannot rule these out. Cost on the
short-then-long caption: warm CPU speech starts at about 7.1-7.9 s instead of
about 1.8 s. `playback-hold90.test.cjs` and the `stop-while-holding-playback`
scenario in `fallback-v85.test.cjs` cover the logic and Stop.

**Release build (2026-12-25).** `build-release80.cjs` assembles a standalone
`dist/vieneu-turbo-v8.0`; `release80.test.cjs` serves only that folder. It passes
with COOP/COEP, without them, from `file://`, and on the GPU path, with audio
matching V7.5. It exposed a bug in the thread default: switching from GPU mode to
CPU reused the unshared WASM instance and stayed at one backbone thread. `init()`
now reloads it, giving 4+1 after a switch and 4+2 on a fresh page. Fallback tests
now cover 18 scenarios.

**Automatic speed mode (2026-12-25).** The page used to default to a GPU backbone
with a CPU acoustic model and decoder. `auto-mode90.js` now picks full GPU on
devices with a hardware adapter and CPU otherwise. Rules:

- A GPU run that fails is repeated on CPU at once. If CPU succeeds, CPU is used
  for a day.
- There is no GPU and CPU mix. The device setting covers every stage, and a
  failure in any one stage restarts the text on CPU. The comparison tools still
  measure both but no longer change the device.
- CPU is tried after two warm GPU runs slower than real time; the faster wins.
  Speeds are kept for seven days.
- Changing any engine setting by hand switches the mode to Custom.
- GPU mode opens ONNX with two threads where supported, so switching to CPU now
  gives 4+2 rather than 4+1.

Old default against full GPU, warm medians (`V9.1-Default-vs-Full-GPU.json`):
1.85 / 0.49 s short, 4.31 / 0.96 s medium, 9.73 / 2.06 s long. The page's
automatic mode afterwards took 0.47 / 0.94 / 2.01 s
(`V9.2-Automatic-vs-Old-Default.json`), with audio identical to full GPU. GPU and
CPU audio differ slightly from each other, so the default reading changed; the
owner approved this. `auto-mode90-browser.test.cjs` covers 21 cases, including no
WebGPU and a graphics card lost partway through.

Phones first kept the old mix. The owner then tested three Android phones in a
separate session (one short sentence; no raw reports in this repository), and they
moved to full GPU. Synthesis time, excluding loading:

| Phone | Full GPU | CPU | Old mix |
|---|---:|---:|---:|
| Motorola Signature, Adreno 8xx, 8 GB | 1.38 s | 6.09 s | 7.03 s |
| Focus 5G, ARM Valhall, 4 GB | 6.88 s | 15.46 s | 26.60 s |
| Pixel 2 XL, Adreno 5xx, 4 GB | fell back to CPU, 31.15 s | 30.05 s | fell back to CPU, 29.23 s |

iPhone, iPad, Safari, and AMD and Intel graphics are untested.

**ARM prompt kernel (2026-12-25).** This build was slower on the Focus 5G than
the table says: 15.4 s on GPU, of which 11.5 s was reading the 81-row prompt.
CPU took 11.4 s, so automatic mode moved to CPU. Reading eight rows per dispatch
(`8/64/64`) cut the prompt to 2.1 s and the total to 6.5 s, with identical codes.
It is now the default on ARM graphics. On the NVIDIA PC all kernels took the same
time (0.44-0.45 s). Measure phones with `bench-phone90.cjs`.

The finished build then took 5.99 and 5.93 s warm in Automatic mode on the phone
(`V9.3-Focus-5G.json`), 0.28x real time, with the same codes. The next text went
to CPU once for comparison, as designed, at 0.17x. The remaining cost is about
150 ms per 80 ms frame, so live playback is out of reach on this phone.

### 32-bit browsers: not working (Pixel 2 XL, 25 December 2026)

LineageOS's Jelly browser runs pages in a 32-bit WebView 137 process. Two problems:

- **Dictionary unpacking, fixed in the release build.** The Brotli unpacker needs
  about 157 MB of WebAssembly memory for the 50 MB dictionary. In a stress test it
  worked 3 times in 8; the browser's own gzip unpacker worked 8 in 8 with the same
  bytes. `build-release80.cjs` now ships `seadict.js` as gzip (+2 MB).
- **Loading the voice files, open.** With a clean browser process the page still
  crashed in an asset worker (SIGTRAP) after Generate, before any speech. The last
  memory sample was 2.3 GB virtual and 752 MB real. No speed result exists for
  this phone and browser. The exact file is not known.

### 64-bit Chrome 159 on the same phone: works on CPU (`V9.4-Pixel-2-XL.json`)

The Adreno driver crashes (SIGSEGV in `vulkan.adreno.so`) when the GPU path
starts, twice in two tries on fresh pages. The app recovered to CPU both times.
Times are the second run of a short sentence, 24 frames, 1.92 s of audio:

| CPU threads (backbone+ONNX) | Total | Backbone | Acoustic | Decoder |
|---|---:|---:|---:|---:|
| 1+1 (phone default) | 18.4 s | 9.2 s | 5.1 s | 3.1 s |
| 4+2 | 13.5 s | 6.8 s | 3.8 s | 1.7 s |
| 2+2 | 14.1 s | 6.8 s | 4.1 s | 1.9 s |
| 4+1 | 16.3 s | 6.0 s | 5.9 s | 3.2 s |

The codes were the same in every run. Threaded rows are one warm run each. The
phone default was one thread then.

CPU threads on the Focus 5G (`V9.4-Focus-5G-threads.json`), same sentence, runs 2
and 3 after warm-up, same codes in every run and the same as the Pixel:

| CPU threads | Total | Backbone | Acoustic | Decoder |
|---|---:|---:|---:|---:|
| 1+1 (phone default) | 12.1 s | 5.1 s | 4.4 s | 1.5 s |
| 2+2 | 7.4 s | 3.0 s | 2.5 s | 0.8 s |
| 4+2 | 7.7 s | 3.6 s | 2.5 s | 0.8 s |

GPU is still faster there (5.9-6.0 s). 2+2 is the better phone candidate: best on
the Focus 5G, and within 5% of 4+2 on the Pixel, with fewer threads.

**2+2 is the Android default (2026-12-25)** under the desktop conditions: isolated,
shared memory, at least 8 logical cores, no less than 4 GB reported. In GPU mode
the backbone stays at 1. Apple phones and tablets keep one thread. The settings
key is v4, so saved one-thread choices cannot hide it. This replaces the earlier
"not a phone or tablet" rule for Android. The tables above predate the change.

Finished build, nothing forced: both phones picked 2+2 with no thread failures.
Focus 5G CPU took 7.0 s (three warm runs). **The Pixel gain did not repeat:** warm
runs later that day took 20.0-20.3 s with 2+2, 19.2 s with 4+2 and 20.9 s with 1+1.
Its threads could use all cores. The cause is unknown, so do not count on a gain
there; the first Pixel thread table was one warm run per row.

### Acceptance criteria for each optimization

- [ ] Use identical inputs, voice, seed and temperature. Run short/medium/long
  captions and 1/2/4/8-sentence documents. Alternate baseline and candidate order.
- [ ] Measure cold starts separately. After warm-up, collect at least five timed
  runs per configuration on the same machine. Report medians and spread, first
  audio, synthesis time, real-time rate, total wall time and peak memory.
- [ ] Compare acoustic codes, stop flags, WAV sample counts and SHA-256 on every
  run. Reject mismatches and incomplete runs. Preserve GPU and single-thread paths.
- [ ] Attach separate JSON for each variant, including failures. Promote only
  repeatable improvements over the preceding accepted configuration.

## V8.0–V8.4 evidence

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

### V8.1 — SIMD verified; layout experiments scheduled for V8.6

- [x] SIMD RMSNorm implementation.
- [x] SIMD RoPE implementation with four-lane operations.
- [x] Existing four-accumulator packed dot product retained.
- [x] Rebuild the checked-in WASM binary with the modified `cpu.c` using Zig 0.17.1 (`cpu81.wasm`, `simd.js`).
- [x] Benchmark numerical equivalence and CPU speedup after the rebuild.
- [x] Preserve compressed downloads and add source gates before changing weight layout.

### V8.2 — multithreaded WASM — validated two-thread configuration complete

- [x] Requested thread counts are recorded and clamped to a safe integer.
- [x] Threading is enabled only under cross-origin isolation with shared memory.
- [x] Check the configured ONNX thread count in an isolated browser. The flags
  `threaded` and `sharedMemory` describe configuration; worker activity still needs measurement.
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

### V8.4 — serial document benchmark complete; parallel execution pending

- [x] Benchmark documents containing 1/2/4/8 sentences with the browser audio path.
- [x] Compare sentence-count throughput against one-thread and validated
  two-thread CPU configurations.
- [x] Unit-test scheduler planning and the serial fallback.

The benchmark overlay omitted the V8.3 and V8.4 helper scripts. Browser logs
contain resource errors and `cpuScheduler84` was null in all eight candidate
profiles. The WAV comparisons remain useful for serial synthesis. Scheduler
integration and parallel throughput require new browser evidence.

## Reproducible benchmark

```powershell
$env:V80_RUNS = '3'
$env:V80_CASE_LIMIT = '3'
$env:V80_GENERATION_TIMEOUT = '120000'
$env:V80_OUT_FILE = 'vieneu-turbo-v8.0/V8.0-Rerun.json'
node vieneu-turbo-v8.0\bench-v80.cjs
```

This reruns the current overlay and preserves the historical V8.0 report.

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
  zero harness failures in `V8.4-Sentence-Audio-Benchmark.json`. See the V8.4
  browser console limitation above.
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
  all 8 rows passed the audio correctness gate.
  - One thread ratios (1/2/4/8 sentences): `0.834×`, `1.032×`, `0.981×`, `0.971×`
  - Two threads ratios (1/2/4/8 sentences): `1.119×`, `1.181×`, `1.143×`, `1.003×`
  Two threads were faster than one at every document size in this single run.

## Scope boundaries

- V8.1 retains compact weights. Expanded layouts remain unmeasured.
- V8.2 requested 4/6/8 threads are clamped to the validated two-thread ceiling;
  the earlier uncapped 4/6/8 runs failed the WAV hash gate.
- V8.3 candidate kernels are validated standalone; integration into the ONNX
  acoustic graph requires separate end-to-end parity work.
- V8.4 processes sentences serially. Separate per-worker model state is pending.
Per-segment telemetry now distinguishes generated acoustic frames from decoder
input. In `P4-Headed-WebGPU-Segment-Trace2.json`, baseline and candidate each
generated 24 frames for the streamed first sentence and 82 frames for the
second, with both stop flags true. Candidate decoder trace confirms 24 stateful
input/decoded frames in chunks `[4,4,4,8,4]` and 82 normal decoder frames; the
generated-frame count therefore matches exactly (106 / 1,696 codes). The
baseline report's earlier 1,312-code figure was a harness capture bug: its
instrumentation appended only codes from the last `decodeFrames()` call and
omitted the first sentence returned by the streaming decoder. The WAV hash and
sample count also match exactly (SHA-256
`3df2ff1db248aca888a286ac47b2161d61e7911292b37dc92b9b9597b769bfbb`, 414,240
samples). This resolves the reported code-count mismatch; the actual worklet
ring starvation remains (one event at frame 123,904 in this trace). The
three-run trace is diagnostic only, not the required five-pair exact-output,
zero-underrun soak. The corrected harness now captures baseline generated codes
at the end of each `speak()` segment rather than at the decoder assignment.

Targeted starvation mitigation: for multi-sentence input, `studio.js` now
defers `startWorklet()` while the first sentence is the only produced segment;
it starts after the second sentence is appended. Single-sentence behavior is
unchanged. Five paired runs (plus cold and one warm-up) are in
`P4-Headed-WebGPU-DeferredMultiSentence-5Warm.json`. All candidate runs verified
joint GPU, had zero underruns and zero ring underrun events, and matched exact
output: 414,240 samples, 1,696 codes, stop flags `[true,true]`, SHA-256
`3df2ff1db248aca888a286ac47b2161d61e7911292b37dc92b9b9597b769bfbb`. Baseline
capture now also reports 1,696 codes and per-segment counts 24/82. Median
synthesis was 3,503 ms candidate vs. 3,478 ms baseline (0.993x); no performance
gain is claimed. The benchmark's `accepted:false` reflects its throughput gate,
not correctness or underrun failure. This is a 5-run desktop soak of this
specific two-sentence UI case, not broad P4 release qualification; mobile and
Safari/iOS remain outstanding.

Extended P4 desktop matrix attempt is in
`P4-Headed-WebGPU-DeferredStart-1-2-4-8-5Warm.json`. The completed 4- and
8-sentence cases each have five exact candidate runs, verified GPU, and zero
underruns; 4 sentences measured 5.901 s candidate vs. 12.941 s baseline
(2.193x), while 8 sentences was slightly slower (4.490 s vs. 4.401 s,
0.980x). However, the harness run is incomplete: 1- and 2-sentence candidate
captures failed its `cpuRuntime` telemetry assertion and pair sets were not
produced. Do not call the full matrix passed or use the 4-sentence speedup as a
qualified general result. The likely issue is the benchmark assertion assumes
CPU runtime telemetry in a GPU-selected profile; fix that assertion/telemetry
expectation, then rerun the complete matrix.

The first rerun after scoping CPU runtime still surfaced a worker-pool gate
applied to GPU runs. That check is now limited to explicit CPU multi-worker
qualification. The clean artifact is
`P4-Headed-WebGPU-DeferredStart-1-2-4-8-5Warm-Qualified.json`: 0 validation
errors, four cases, five warm pairs plus separate cold captures, exact output,
all candidate runs GPU-verified, and zero underruns/events. Candidate maximum
combined JS-heap + WASM peaks by workload were 440 MB (1 sentence), 464 MB (2),
501 MB (4), and 401 MB (8). Synthesis ratios were 1.293x, 0.575x, 1.233x and
0.891x; only the 1- and 4-sentence cases cleared the benchmark performance
acceptance threshold. Performance remains workload-variable, and this desktop
matrix does not replace physical mobile/Safari validation or full release-scale
resource qualification.
