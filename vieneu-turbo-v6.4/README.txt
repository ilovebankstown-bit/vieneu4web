Turbo V6.4 • Acoustic sampling, prefill, and prompt reuse
Extract the full ZIP, or overlay the patch on an extracted V6.3 folder.
Open index.html in Chrome or Edge. Keep a clean V6.3 copy for comparison.

The V6.4 controls use resident batches (2 or 4 frames) with the joint
tile8-merge-int acoustic kernel. The initial settings use V6.3 kernels.
Choose a sampling kernel, prefill shape, INT8 tile, or prompt reuse manually.
The V6.4 benchmark selector compares each group independently and leaves
its winning configuration selected. Note the winners, then apply them
together before running the combined comparison.

For the release workload use “Xin chào, hôm nay trời đẹp quá.”, Adam,
seed 198, temperature 0.8, 4-frame batches and merged submissions. Leave
the tab visible. Use Save JSON after each comparison. The results64 object
includes the control, candidates, raw trials, output checks, and separate
GPU diagnostics. Timing excludes initialization and combines no results
from separate browser sessions. The repeat-prompt arms each synthesize the
input once before their timed synthesis, and record both timings.

Prompt reuse retains at most the most recent GPU prompt. On an exact hit
the last hidden output and all prompt KV rows are reusable, even with a
different seed. After a sentence change, only the initial two rows are
eligible for reuse; the reference audio codes occur after the text and
their KV state depends on that text. Voice, prefill kernel, and model
changes invalidate incompatible entries. Nothing is stored on disk.

Turbo V6.3 • Hybrid packed backbone
Extract the complete ZIP, or overlay the patch ZIP onto a complete V6.2
folder. Open index.html in Chrome or Edge. Use a fresh copy of V6.2 if you
want to reproduce the prior build separately.

For a reproducible test use “Xin chào, hôm nay trời đẹp quá.”, Adam, seed
198 and temperature 0.8. Select 4 frames, choose a submission mode, then
click Tune hybrid backbone and keep the tab visible. The test screens QKV,
attention output, FFN gate/up and FFN down separately, then measures the
assembled candidate against the V6.2 path in the same session. It uses
two warmups and six interleaved timed full-synthesis runs per arm. Save the
JSON; hybridTest contains the projection trials, real joint and total
times, and the output match checks. Screening uses a fixed vector and all
twelve layers; diagnostic GPU times rank candidates when available.

Automatic mode reuses a verified local choice when the adapter, browser,
shader, model, matrix shapes and V6.2 reference kernel match. Tune hybrid
backbone conducts a fresh search. The V6.2 baseline mode disables all hybrid
overrides. Reset clears only the V6.3 hybrid cache. Apply manual projection
lets you alter one site at a time for experiments; these overrides do not
persist and are not automatically validated. A candidate is saved only with
exact code and stop agreement, a 3% joint improvement on both medians, and
no slower median total. The sampled checks do not guarantee parity on all
possible inputs.

Timed full-synthesis comparisons do not write GPU timestamps. Their separate
diagnostic runs expose prompt and steady-state GPU times in batchSegments.
Split acoustic passes is a diagnostic for the second submitted frame of
each segment. Splitting passes changes execution cost; compare these samples
only with the same instrumentation. Use the whole-pass samples for speed
comparisons and the split samples to identify expensive operations.
Compare acoustic reduction tests the original shared reduction against a
single-barrier sum of the same INT8 dot products. It uses the current
backbone throughout and applies the same code checks and selection rule.
Compare acoustic normalization fusion isolates the existing fused RMSNorm
and activation quantization from the same operations in separate dispatches.
Both experiments apply only to resident tile8-merge-int batches. Their
controls are off on a fresh launch, and their results export to JSON.

Turbo V6.2 • Submission and projection comparisons
Extract the full ZIP, or overlay every file from the patch ZIP onto an
extracted V6.1 folder. Open index.html directly in recent Chrome or Edge.
The model files and licenses are carried over from V6.1.

Choose 2 or 4 frames and click Compare submissions to test one submit per
batch against one submit per frame at the same readback interval. Compare
projection widths holds the current workgroup size fixed and tests 8, 16
and 32 output channels where supported. Only the single-row backbone
projections change; prompt kernels stay fixed. Compare batches measures the
per-frame baseline against the 2- and 4-frame paths.

Keep the tab visible and start with a short phrase. The comparison warms
each configuration, rotates and reverses its run order, and checks the
entire audio-code stream and stop flags against the first configuration.
It keeps the reference unless a matching candidate improves both the joint
median and the median same-round difference by over 3%. It then runs five
warm trials at the selected setting. Width selection lasts until reload or
until the backbone is replaced or retuned. Save a JSON report after each
comparison; compare59 contains individual timings, run order and match checks.

Comparisons turn timestamps off, including on the per-frame baseline. For
pass timings, re-enable GPU timestamps and run Warm GPU ×5 manually. In
warmTest.runs[], batchSegments identifies each prompt batch and reports the
accepted and submitted frame counts. The first timestamp sample per segment
contains prompt processing. JSON records voice, seed, temperature, segment
count, and GPU settings without including text, codes or audio.

Turbo V6.1 • Batched token generation
Overlay patch on V6.0 or extract full package separately. Open index.html.
Choose 4 frames and click Warm GPU ×5. Keep the tab visible. Save JSON.
Repeat with One submit per batch unchecked for the V6.0 submission path.
Compare identical text, voice, seed, kernel, frame count and batch size.
Compare batches automatically tests baseline, 2 and 4 and checks token agreement.
GPU timestamps apply to joint resident batches of 2 or 4 only.
See warmTest.runs[].batches[].gpuMS for per-frame pass durations in ms.
The first frame includes prompt processing. Early stop may leave extra submitted frames.
Copies and CPU overhead are outside pass timestamps. Short intervals may round to zero.
Null means unavailable. Disable timestamps for final speed comparisons.
If batching gives trouble uncheck One submit per batch or choose the baseline.

Turbo V6.0 • Decoder profiling
Extract the full archive or overlay the patch on V5.9. Open index.html.
Generate voice, then click Profile decoder under the 48 kHz decoder.
Keep the tab visible and save JSON once the table appears.
The decoderProfile60 section holds the full decoder before and after the
test and cumulative timings at the projection bank and transformer residual
boundaries. Each model gets two warm-ups and three timed passes on the same
last-segment codes. Session construction is excluded. Choose Four stages
for a shorter test. The default examines all 12 transformer layers.
Incremental estimates include operations between boundaries, data transfers,
model optimization differences and timing noise. Negative differences are
possible. These are WebGPU + WASM wall times, not isolated kernel timings.
Only one temporary prefix session is retained at a time. Normal synthesis
and the original CPU and GPU decoder paths are unchanged.

Turbo V5.9 • GPU frame batching
Extract the full package or overlay the patch on V5.8. Open index.html.
Click Compare batches + 5 warm runs and keep the tab active. Save JSON.
The app compares the V5.8 joint path with 2 and 4 frame readback intervals.
Each path generates twice. The second joint wall time excludes the decoder.
Selection requires exact audio code and stop agreement on both runs against
the baseline for this input. This is a GPU reference, not a CPU parity test.
The fastest matching path then runs the warm benchmark. The report includes
compare59 and warmTest. Manual batch selection bypasses the comparison.
The experimental paths require joint scheduling with tile8-merge-int.
They retain the history and next embedding on GPU, share attention weights
within a workgroup and issue one submission per frame, mapping once per batch.
Up to three extra frames can be computed and discarded after a stop.
Per-frame timestamps and hidden state capture are disabled during batches.
Use baseline mode to run backbone and acoustic comparisons. Batch wall and
wait times include GPU work, and per-kernel GPU compute is unavailable.
Outputs for other inputs can differ. Use baseline if speech changes.
Model files and decoder weights are unchanged.

Turbo V5.8 • Packed backbone and warm decoder benchmark
Extract the full archive or overlay the patch on V5.7. Open index.html.
Click Warm GPU ×5. Keep the tab visible. Save JSON after the warm median appears.
This preset selects V3 Auto, tile8-merge-int, joint scheduling and WebGPU + WASM.
The first generation and two extra decoder passes warm up the current shape.
The warmTest section keeps those costs separate from five timed generations.
The series includes all six generations. Model setup is reported separately.
GPU decoder startup overlaps inference. decoderOpenMS counts remaining wait,
while decoderSetup[].setupMS includes work overlapped with generation.
The decoder uses its mono output directly. Multichannel averaging is unchanged.
On AMD GCN4 the initial preset uses Packed 64 / 16 based on the prior test.
Tune backbone compares packed variants and saves a passing choice locally for
seven days per adapter, browser, power preference and baseline if storage is
available. Use Time 3 runs to keep manual settings after tuning.
The one-click GPU preset forces the GPU path and checks for fallback.
It does not test numerical agreement. Use Tune backbone for a sampled check.
Expanded FP32 backbone codebooks are removed. Model weights are unchanged.
The following notes are for older releases.

Turbo V5.7 • Backbone tuning
Extract the full archive or overlay the patch on V5.6 or V5.6.1.
Open index.html and select WebGPU V3 Auto, then Generate voice.
Click Tune backbone and keep the tab visible. The test uses tile8-merge-int,
a fixed prompt cache and up to 31 captured frame inputs from the last segment.
It warms each candidate, then runs forward and reverse passes. The prompt,
decoder and initialization are excluded from this comparison.
A candidate must match CPU acoustic codes and stop flags on the reference
backbone outputs and keep backbone differences within 0.001. The fastest
passing kernel replaces a passing baseline if at least 3% quicker on average.
Selection lasts for the current backbone session. The expanded codebook
uses 3.25 MiB of extra GPU memory allocated on WebGPU backbone startup.
Compressed projection weights and prompt processing are unchanged.
For end-to-end timings select WebGPU + WASM decoding and click Time 3 runs.
Save JSON. The backboneTest and series sections contain the results.
Run GPU benchmark x3 forces GPU settings even after a failed comparison.
Use Time 3 runs to respect the selected fallback. Tests only cover the
captured inputs and do not guarantee identical output on other sentences.

Turbo V5.6 • Resource reuse and three-run timing
Extract the full package or overlay the patch on V5.5. Open index.html.
For the previous AMD configuration choose WebGPU V3 Auto, GPU acoustic,
tile8-merge-int, joint scheduling and WebGPU + WASM decoder.
Click Time 3 runs, then Save JSON. The series array stores all three runs.
The final detailed profile covers run 3. Each run uses the same seed and
settings unless an engine falls back. Check modes and frame counts.
Total keeps the V5.5 definition and includes acoustic and decoder startup.
Model initialization is shown separately and in includingInitMS. GPU
timestamps overlap host timings. mapMS includes execution and queue wait.
The cache retains up to two acoustic engines, using extra GPU memory.
The changes reuse upload arrays and remove an unused history transfer.
No weights, sampling rules or decoder model have changed.

Turbo GPU V5.5 • Joint acoustic kernel optimization
Apply the patch to an extracted Turbo B GPU V5.4 (or V4 through V5.3) folder,
or extract the full package. Open index.html. Select WebGPU V3 Auto backbone.
Generate speech, then click Compare joint kernels. This benchmarks the
combined backbone + acoustic stages, including the prompt, on one GPU device
with one submission per audio frame. It replays up to 32 contiguous captured
frames from the most recent segment with identical input vectors, histories
and random draws, against a GPU-backbone/CPU-acoustic reference.
Candidates:
  tile8-int       V5.4 baseline
  tile4-int       V5.4 four-column baseline
  tile8-gate-int  combine gate and up projections, sharing input and reduction
  tile8-act-int   also compute activation inside the gate/up projection
  tile8-layout-int  also transpose packed head words for coalesced reads
  tile8-score-int   also parallelize the four original head projection sums
  tile8-merge-int   also parallelize stable top-25 score selection
  tile4-layout-int  transposed projection with four-column integer tiling
The new variants have 226 acoustic dispatches per audio frame (was 242);
model weights, archive compression and precision settings are unchanged.
Every timed candidate uses the original INT8 division correction. New
head layouts reorder packed words without expanding the weights.
The baseline and two fastest accurate candidates are repeated. Only repeated
candidates passing every code, stop and hidden-state check are eligible for
automatic GPU selection, and total median time must beat the CPU acoustic
reference by at least 5%. If no candidate qualifies, CPU acoustic is selected.
Timing excludes candidate shader initialization and prompt warmup.
A passing finite regression test does not guarantee exact output for all text.
For another sentence, repeat the benchmark or use CPU if speech differs.
Compare acoustic engines and Compare GPU scheduling remain available.
The decoder is unchanged. To enable its GPU path click Compare decoders.
After tests, generate again and save JSON. jointKernelTest results persist
across generations and keep their original sourceGeneration ID.

Turbo GPU V5.4 • Shared GPU scheduling
Apply the patch to an extracted V5.3, V5.2, V5.1 or V4 directory, or extract
the full package. Open index.html. Select the WebGPU V3 Auto backbone.
Generate speech with the CPU acoustic engine, then Compare acoustic engines.
Use the selected acoustic kernel (on AMD GCN4 this was tile4-int in V5.3).
Click Compare GPU scheduling. This replays the first up to 32 contiguous
frames of the most recent segment with identical inputs, histories and
random draws. It measures three schedules and a GPU-backbone/CPU-acoustic
reference, including the prompt, after one prompt warm-up per schedule:
  separate: two GPU devices, two submissions and two maps per frame (V5.3)
  shared:   one GPU device, two submissions and two maps per frame
  joint:    one GPU device, one submission and one map per frame
In joint mode the hidden vector is copied on-device from the backbone to the
acoustic model. The hidden vector and audio codes are then read back together
in one map, to preserve CPU fallback and benchmark capture. The GPU decoder
is unchanged and uses its existing independent ONNX Runtime path.
The schedule test checks all sampled codes and stop flags against CPU acoustic
inference on the GPU backbone, as well as hidden-vector agreement. It selects
GPU only if the best valid schedule reduces total time by at least 5% versus
the measured GPU-backbone/CPU-acoustic baseline. A shared or joint schedule
must also improve over the separate-device baseline by 3% unless the baseline
fails the accuracy check. Results persist across generations and include
sourceGeneration, selectedSchedule, per-frame wall times and GPU timestamp
durations where supported. The reported joint wall time covers both stages;
individual stages have GPU timestamps but no separate host wall time.
Each schedule comparison is one replay; use another run if timings are close.
The model weights, acoustic kernels and decoder are unchanged from V5.3.
A passing sampled comparison is not a guarantee of all-input numerical parity.
CPU acoustic inference remains available. Reload to change GPU preference.

Turbo GPU V5.3 • INT8 activation-scale correction
Extract the full package or overlay the patch on V5.2, V5.1 or V4. Open
index.html. Start with CPU acoustic inference and a WebGPU backbone.
Generate speech, click Compare acoustic engines, then Compare decoders.
The acoustic comparison replays up to 32 frames using identical hidden
states, code histories and random draws. Five GPU variants are tested:
  tile8       - V5.2 reference
  tile8-int   - exact f32 division by 255 using integer mantissa arithmetic
  tile8-comp  - compensated scale calculation
  tile16-int  - exact division and 16 output columns per workgroup
  tile4-int   - exact division and 4 output columns per workgroup
All use the same weights and 242 dispatches per frame. Other V5.2 variants
remain available for manual testing. The new scale calculations address a
rounding discrepancy that was reproduced on a test phrase.
All codes and stop flags on the sampled frames must agree with the CPU
and GPU median latency must be over 5% lower before GPU is auto-selected.
Passing this test does not guarantee identical output for every input.
If audio changes, choose the CPU acoustic engine.
Comparison results persist when generating again and include sourceGeneration
and testedAt fields. Each generation report includes its own generationId.
This lets you save JSON after benchmarking or after a new generation.
The backbone, decoder and compressed weights are unchanged from V5.2.

Turbo GPU V5.2 • Acoustic kernel tuning
Extract the full package or overlay the patch on V5.1 or V4 before opening
index.html. Both packages must be opened as extracted files, not inside a ZIP.
Generate voice with the CPU acoustic engine. Click Compare acoustic engines
to replay up to 32 captured frames, using identical hidden states, histories
and random draws for all engines. Four variants are compared:
  serial - V5.1 kernel reference, 308 dispatches per frame
  fused - fused normalization/quantization and Q/K/V cache update,
          shared hidden vector for projection, packed repetition history
  tile8 - fused with eight output columns per 64-thread matmul group
  tile16 - fused with sixteen output columns per 64-thread matmul group
The fused variants use 242 dispatches per frame. These use the same weights
and sampling settings. CPU-versus-GPU output codes may differ due to
numerical differences. Automatic selection requires all captured codes and
stop flags to match and median GPU latency to be at least 5% below CPU.
This test is a limited regression check, not a guarantee for future text.
GPU kernel setup is excluded from the acoustic comparison timings.
Manual GPU selection is experimental. CPU remains the default.
Click Compare decoders and Save JSON. Save the report before generating again.
The decoder and backbone are unchanged from V5.1. The two engine selections
are independent. For best results, keep the browser active during comparison.

Turbo GPU V5.1 • Experimental acoustic engine
Extract the full package or overlay the patch on the V4 folder. Open index.html.
Choose the power preference before testing. Start with CPU acoustic inference.
Generate voice, click Compare acoustic engines, then Compare decoders.
Save the JSON before generating again. Each new generation resets comparisons.
The two tests select engines independently for the next run.
The acoustic test replays up to 32 frames after one warmup. It uses the same
hidden states, code histories and random draws. A match on these frames does
not guarantee identical speech for every sentence. Use CPU if speech changes.
WebGPU uses one submission per frame with 308 dispatches, reading back 16
codes and a stop flag. First use can include shader setup in generation time.
The backbone and decoder remain separate. CPU fallback remains available.

Turbo GPU V4 • Decoder comparison

Extract the folder and open index.html. Choose a GPU preference before
the first decoder benchmark. The backbone uses the existing V3 tuner.
The decoder starts on CPU. Generate voice, then click Compare decoders.
The test uses the last segment from the generated speech. No resampling
of audio tokens takes place. Save JSON report after the comparison.
The displayed audio remains the original take. Generate again to hear
the selected decoder. The dropdown also allows a manual override.
Reload before testing another adapter. Hardware preferences are hints.

The WebGPU path uses ONNX Runtime with WASM for unsupported operations.
It retains the existing INT8 and FP16 weights. Loading a second decoder
session requires additional memory. The comparison times include dispatch,
readback and mono mixing. The first entry in each timing array is a warm-up.
The other three determine the median. Setup is reported separately.
The signal-to-error ratio compares the GPU waveform with the CPU reference.
The automatic selection requires GPU dispatches, an equal output length,
a peak below 1.05, at least 35 dB or exact output, and a GPU median less
than 95 percent of the CPU median. These checks cannot guarantee perceived
audio quality. The CPU decoder is retried on GPU errors.
The decoderTest section of the JSON describes the most recent comparison.
The profile section describes the latest synthesis. They may use different
segments. No text, speech codes or audio are included in the report.

VieNeu v3 Turbo / SuperLite B
Extract the entire folder and open index.html in recent desktop Chrome or Edge.
Everything runs locally. No Python, server or network is needed. Keep the
files together. Choose a voice and click Generate voice. Save your WAV
before reloading or generating another take.
Use the pronunciation panel to check English or abbreviations. Add one
substitution per line (AI = trí tuệ nhân tạo). The browser may remember
these entries locally. Unknown words and names may need manual edits.

The default CPU path uses WebAssembly SIMD. WebGPU requires a supported
adapter and browser. Select CPU if unavailable. WebGPU runs the backbone.
Shared embeddings, output heads, sampling and acoustic model run on CPU.
First GPU decoder use may include setup in generation time. First runs
may include compilation. Stop takes effect between generation steps.
The reading preview represents normalization, not a transcription of audio.
Sampling and floating point differences may change phrasing, duration or
word accuracy. Verify important passages by ear. Use voices responsibly.

The 84 main projection matrices were quantized from the original FP32
backbone using prompt activations from 25 presets. A 16-bit index selects four attention weights.
A 12-bit index selects four feed-forward weights. The packed CPU and GPU
kernels read these indices directly. Embeddings and tied output heads
share the 4-bit attention table. The decoder runs on the CPU in FP32.
B stores 56 matrix weights in INT8 with per-output-channel scales.
Other decoder parameters use FP16. The decoder dequantizes on load
or during execution, so its peak memory can still reach FP32 size.

49,648,640 bytes  packed backbone with scales, norms and codebooks
 7,276,304 bytes  packed embeddings and tied output heads
 7,207,223 bytes  stock acoustic graph
12,501,362 bytes  decoder graph
76,633,529 bytes  total model payload

Runtime, pronunciation, presets, packaging and temporary allocations are
additional. These numbers are not peak RAM or VRAM.
Sources include gpu.js and cpu.c. The prebuilt SIMD code is in simd.js.
Optional rebuild with Zig and Python 3 using sh build.sh.
Compact download of SuperLite B. The model, runtime and dictionary are unchanged after decompression.

WebGPU shader update
Open index.html and select WebGPU · Optimized to use the GPU.
GPU V3 is selected when navigator.gpu is available. Otherwise CPU is selected.
WebGPU · Original is the previous B Compact shader for comparison.
The model, decoder and CPU path retain the B Compact weights.

The GPU path reorders packed scale and index words once on upload for
contiguous reads across 64 channels. Separate kernels handle prompt tiles
and single-row generation. Q/K/V and gate/up dispatch together in their
respective passes. Both residual additions are fused into their projections.
The backbone now submits 121 compute dispatches per call instead of 181.

The original versus V1 comparison measures fixed one-row inputs on the local adapter.
It excludes weight loading, compilation, prompt processing, acoustic inference
and the audio decoder. The ratio divides original median time by optimized
median time. Results depend on GPU, driver and browser. A small numerical
difference can affect sampling. Use the Generate voice timing for complete
speech synthesis, excluding initialization. The benchmark leaves the selected
device setting intact. All processing stays offline.

CPU update
CPU · Optimized uses single-threaded WebAssembly SIMD. Packed matrices
stay compressed. The 4-bit and 3-bit lookup tables have FP32 caches of
1 MiB and 2.25 MiB. The decoder, acoustic graph and weights are unchanged.
Single-frame generation combines vector lookup and multiplication.
Prompt processing reuses weight rows and rotary angles. The last layer
retains every key and value and computes only the required final output.

Compare CPU engines runs the same short Adam sentence on both paths.
Quick mode includes first-use execution. Warm mode discards one pass and
reports the median time of three complete synthesis runs per engine.
Loading, WAV encoding and playback are excluded. A speed ratio above one
favors the optimized engine. Sampling can vary across devices and runtimes.
Use CPU · Original to try the previous packed WASM engine.


GPU V3 tuning and profiling
Open index.html in Chrome or Edge. Select WebGPU V3 and a GPU preference.
Generate voice runs automatic tuning on first use. Retest GPU forces a fresh
test. Keep the tab visible. Results are cached locally for seven days when
browser storage is available. Different browser versions have separate caches.

V3 tests V1 plus adapter-specific shared reductions and, when supported,
subgroups. Shared 128 / 8 means 128 threads across eight output channels.
A single-row benchmark uses one warm-up and five timed trials per shader.
The winner must beat V1 by over 3 percent in median elapsed time with max
absolute hidden output error at most 0.001. This tolerance does not guarantee
identical speech. V1 remains available. All model and decoder weights are unchanged.

After generation choose Save JSON report. Use the same phrase, seed, voice
and temperature for comparisons. The JSON excludes input text and audio.
Total wall time excludes loading, tuning and WAV conversion. GPU timestamps
measure the backbone compute pass when supported. Submission through readback
includes queueing, GPU execution, copying and mapping. It is not a pure transfer
time. Host read measures the final mapped memory copy and unmap. These times
overlap the prompt and frame backbone totals. Do not add them to those totals.
The acoustic graph, scoring and sampling still run on CPU.
Use CPU mode if the GPU is unavailable.
