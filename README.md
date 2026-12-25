# VieNeu Turbo WebGPU (`vieneu4web`)

Offline Vietnamese text-to-speech in the browser powered by an independent port of [VieNeu-TTS v3 Turbo](https://github.com/pnnbao97/VieNeu-TTS), using WebGPU with a CPU/WebAssembly fallback. Supports 25 voice profiles, packed mixed-precision weights, parallel sentence generation, and 48 kHz WAV export.

This repository archives the full progression of browser builds, overlay patches, benchmarks, and optimization experiments from **V6.1** through **V8.0**.

---

## Repository structure

- **`Turbo-B-GPU-V6.1/`** is a complete standalone offline build (includes bundled weights, decoder, pronunciation frontend, and runtime).
- **`vieneu-turbo-v6.2/` – `vieneu-turbo-v7.3/`** are **overlay patches** meant to be copied on top of their base build directory (see the **Base** column below).
- **`vieneu-turbo-v7.4/` – `vieneu-turbo-v7.5/`** are standalone probes, scripts, traces, and diagnostic reports (no full app replacement).

> **Quick start:** To run a patched version locally, copy `Turbo-B-GPU-V6.1/` to a fresh folder, apply the overlay patches in order up to the desired version (note **V6.9** branches directly from **V6.4**), and open `index.html` in desktop Chrome or Edge with WebGPU enabled.

---

## Build and host V8.0

```sh
node vieneu-turbo-v8.0/build-release80.cjs
```

This writes the complete app (about 115 MB) to `dist/vieneu-turbo-v8.0/`, which is not committed. Upload that folder. For multithreaded CPU generation the host must send `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`; without them it runs on one thread. To test the built folder, run `npm install` once, then `node vieneu-turbo-v8.0/release80.test.cjs` and `node vieneu-turbo-v8.0/auto-mode90-browser.test.cjs`. Tested in desktop Chrome only.

---

## Version overview

| Version | Folder | Base | Summary |
|---|---|---|---|
| **V6.1** | [`Turbo-B-GPU-V6.1/`](Turbo-B-GPU-V6.1/) | Standalone (full build) | Full offline WebGPU build with batched token generation (2/4 frames) and optional one-submit-per-batch scheduling. |
| **V6.2** | [`vieneu-turbo-v6.2/`](vieneu-turbo-v6.2/) | V6.1 | Submission mode and packed-width sweeps (`Packed 64/8..32`, `Packed 512/16..32`) with exact code/stop parity checks. |
| **V6.3** | [`vieneu-turbo-v6.3/`](vieneu-turbo-v6.3/) | V6.2 | Shape-specialized hybrid backbone projections (`projection63.js`: scalar/`vec2`/`vec4`, accumulators, tree vs. shared reduction) and acoustic split diagnostics. |
| **V6.4** | [`vieneu-turbo-v6.4/`](vieneu-turbo-v6.4/) | V6.3 | **Recommended single-sentence baseline.** Exact acoustic top-k/bitonic/fused sampling, multi-row prompt prefill, INT8 tiles, and prompt-cache reuse. |
| **V6.5** | [`vieneu-turbo-v6.5/`](vieneu-turbo-v6.5/) | V6.4 | Experimental fused acoustic input/RMSNorm/quantization and 16/32-col aligned `vec2` INT8 loads (V6.4 kept as default). |
| **V6.6** | [`vieneu-turbo-v6.6/`](vieneu-turbo-v6.6/) | V6.5 | Experimental shared backbone/acoustic/feedback compute passes and adaptive 4/8-frame readback (V6.4 kept as default). |
| **V6.7** | [`vieneu-turbo-v6.7/`](vieneu-turbo-v6.7/) | V6.6 | Experimental register-blocked 64-lane acoustic RMS/quantization reductions (V6.4 kept as default). |
| **V6.8** | [`vieneu-turbo-v6.8/`](vieneu-turbo-v6.8/) | V6.7 | Experimental cached query heads for multi-row prompt attention (V6.4 kept as default). |
| **V6.9** | [`vieneu-turbo-v6.9/`](vieneu-turbo-v6.9/) | **V6.4** | Parallel GPU sentence batching (2, 4, or 8 concurrent sentence slots) with per-slot KV, repetition history, and RNG. |
| **V7.0** | [`vieneu-turbo-v7.0/`](vieneu-turbo-v7.0/) | V6.9 | **Recommended multi-sentence build.** Worker-based weight unpacking, IndexedDB asset caching, **Load V6.9 GPU settings** presets, and ordered sentence-by-sentence playback. |
| **V7.1** | [`vieneu-turbo-v7.1/`](vieneu-turbo-v7.1/) | V7.0 | Incremental first-sentence playback preview (after 4 or 8 frames), transitioning to full-sentence decode on completion. |
| **V7.2** | [`vieneu-turbo-v7.2/`](vieneu-turbo-v7.2/) | V7.1 | Stateful WebGPU streaming decoder (2/4/8-frame chunks) and experimental batch prompt prefill for parallel sentences. |
| **V7.3** | [`vieneu-turbo-v7.3/`](vieneu-turbo-v7.3/) | V7.2 | GPU-resident streaming KV option, shared RoPE/mask decoder graphs, optional decoder warmup, leading-silence trimming, and binary asset experiments (`mixed-*.bin`, `voices-*.bin`). |
| **V7.4** | [`vieneu-turbo-v7.4/`](vieneu-turbo-v7.4/) | Diagnostics / scripts | Fixed-capacity persistent KV ring buffer contract & append kernel probes, binary loading/CRC/warmup tests, and detailed startup timeline measurements. |
| **V7.5** | [`vieneu-turbo-v7.5/`](vieneu-turbo-v7.5/) | V7.3 | **Shipped default (Arm B).** GPU-first initialization + shared `SessionCoordinator` + lazy serialized CPU fallback (**−38.9%** init on GTX 1050 Ti, **−35.8%** on RX 580, 0 timeouts). |
| **V8.0** | [`vieneu-turbo-v8.0/`](vieneu-turbo-v8.0/) | V7.5 | Automatic speed mode: full GPU on devices with a working graphics processor, otherwise CPU on 4+2 threads where supported (**1.5–1.7×** V7.5 on CPU). Gap-resistant multi-part playback. Build with `build-release80.cjs`. |

---

## Version details

### V6.1 — Complete offline build & batched token generation
[`Turbo-B-GPU-V6.1/`](Turbo-B-GPU-V6.1/) · [`README.txt`](Turbo-B-GPU-V6.1/README.txt)

Full self-contained browser package including the bundled weights (`mixed.js`, `acoustic.js`, `decoder.js`, `heads.js`, `voices.js`), ONNX Runtime + WASM (`ort.js`, `wasm.js`), pronunciation frontend (`sea.js`, `seacore.js`, `seadict.js`, `sea-source/`), and CPU/SIMD fallback (`cpu.c`, `simd.js`). Adds batched 2/4-frame token generation, single-submission-per-batch scheduling, and GPU pass timestamp profiling.

### V6.2 — Submission & packed-width sweeps
[`vieneu-turbo-v6.2/`](vieneu-turbo-v6.2/) · [`RESULTS.md`](vieneu-turbo-v6.2/RESULTS.md)

Benchmarks one-submit-per-batch vs. one-submit-per-frame and sweeps packed workgroup/width configs on Radeon RX 580 and GTX 1050 Ti with full audio-code and stop-flag parity. Keeps batch size selectable because the winning configuration varied between browser sessions.

### V6.3 — Hybrid shape-specialized backbone projections
[`vieneu-turbo-v6.3/`](vieneu-turbo-v6.3/) · [`HANDOFF.md`](vieneu-turbo-v6.3/HANDOFF.md) · [`V6.3-Optimization-Report.md`](vieneu-turbo-v6.3/V6.3-Optimization-Report.md)

Introduces `projection63.js` with shape-specialized WGSL kernels for QKV, attention output, gate/up, and down projections (varying workgroup size, width, accumulators, `scalar`/`vec2`/`vec4` loads, and reduction strategy), plus acoustic split-pass diagnostics. Improved GTX 1050 Ti median joint generation (382.95 → 367.60 ms); RX 580 kept its V6.2 kernel.

### V6.4 — Exact acoustic sampling, multi-row prefill & prompt cache
[`vieneu-turbo-v6.4/`](vieneu-turbo-v6.4/) · [`HANDOFF-V6.4.md`](vieneu-turbo-v6.4/HANDOFF-V6.4.md) · [`V6.4-Optimization-Report.md`](vieneu-turbo-v6.4/V6.4-Optimization-Report.md)

Recommended single-sentence baseline. Adds `acoustic64.js` (exact rank merge, truncated bitonic, and fused scoring/local top-25), multi-row prompt prefill kernels, INT8 matrix tiling comparisons, and exact/prefix prompt-cache reuse.

### V6.5 – V6.8 — Controlled negative/exploratory experiments
These overlay patches build linearly on V6.4 and record why the V6.4 defaults were retained (none cleared the same-session >3% joint improvement bar on both GPUs):

- **V6.5** ([`V6.5-Optimization-Report.md`](vieneu-turbo-v6.5/V6.5-Optimization-Report.md)): Fused acoustic input embedding / RMSNorm / quantization and aligned `vec2` INT8 loads (16 and 32 output columns).
- **V6.6** ([`V6.6-Optimization-Report.md`](vieneu-turbo-v6.6/V6.6-Optimization-Report.md)): Shared backbone/acoustic/feedback compute passes and adaptive 4/8-frame readback.
- **V6.7** ([`V6.7-Optimization-Report.md`](vieneu-turbo-v6.7/V6.7-Optimization-Report.md)): Register-blocked 64-lane acoustic RMS and quantization reductions.
- **V6.8** ([`HANDOFF-V6.8.md`](vieneu-turbo-v6.8/HANDOFF-V6.8.md), [`V6.8-Optimization-Report.md`](vieneu-turbo-v6.8/V6.8-Optimization-Report.md)): Cached query heads for multi-row prompt attention.

### V6.9 — Parallel GPU sentence batching
[`vieneu-turbo-v6.9/`](vieneu-turbo-v6.9/) · [`HANDOFF-V6.9.md`](vieneu-turbo-v6.9/HANDOFF-V6.9.md) · [`V6.9-Optimization-Report.md`](vieneu-turbo-v6.9/V6.9-Optimization-Report.md)

Branches directly from **V6.4**. Adds 2-, 4-, or 8-slot parallel GPU synthesis (`sentences69.js`) so multi-sentence documents run concurrently with independent KV caches, repetition histories, and RNG seeds (`seed + sentence index`). Completed slots are refilled at the next readback; WAV export preserves document order with 150 ms pauses.

### V7.0 — Worker asset prep, IndexedDB caching & ordered playback
[`vieneu-turbo-v7.0/`](vieneu-turbo-v7.0/) · [`HANDOFF-V7.0.md`](vieneu-turbo-v7.0/HANDOFF-V7.0.md) · [`V7.0-Optimization-Report.md`](vieneu-turbo-v7.0/V7.0-Optimization-Report.md)

Recommended multi-sentence build. Unpacks weights in a reusable Web Worker (`assets70.js`) with IndexedDB caching, adds one-click **Load V6.9 GPU settings** presets (4 slots for RX 580, 8 slots for GTX 1050 Ti), and introduces ordered sentence-by-sentence playback (`playback70.js`) with **Stop** and **Stop playback** controls.

### V7.1 — Incremental first-sentence playback
[`vieneu-turbo-v7.1/`](vieneu-turbo-v7.1/) · [`HANDOFF-V7.1.md`](vieneu-turbo-v7.1/HANDOFF-V7.1.md) · [`V7.1-Optimization-Report.md`](vieneu-turbo-v7.1/V7.1-Optimization-Report.md)

Adds optional early playback for the first sentence after 4 frames (320 ms) or 8 frames (640 ms) on the joint WebGPU path, switching to the full-sentence decode once the sentence completes. Tracks Web Audio clock output estimates and underruns in the JSON report.

### V7.2 — Stateful streaming decoder & batch prompt prefill
[`vieneu-turbo-v7.2/`](vieneu-turbo-v7.2/) · [`HANDOFF-V7.2.md`](vieneu-turbo-v7.2/HANDOFF-V7.2.md) · [`V7.2-Optimization-Report.md`](vieneu-turbo-v7.2/V7.2-Optimization-Report.md)

Introduces a stateful WebGPU streaming decoder (`streamDecoder72.js`, `streamGraph72.js`, generated by `build-stream-decoder.py`) with 2/4/8-frame scheduling units, plus experimental batch prompt prefill (`prefill72.js`) for parallel sentences. Complete-sentence mode remains the default due to buffering and decoder overhead.

### V7.3 — Shared decoder graphs, GPU KV & binary asset experiments
[`vieneu-turbo-v7.3/`](vieneu-turbo-v7.3/) · [`HANDOFF-V7.3.md`](vieneu-turbo-v7.3/HANDOFF-V7.3.md) · [`V7.3-Optimization-Report.md`](vieneu-turbo-v7.3/V7.3-Optimization-Report.md)

Adds toggles for keeping streaming KV on WebGPU, shared RoPE/mask decoder graphs (`streamGraph73.js`, `streamMaskedGraph73.js`, `decoderMask73.js`, built via `build-shared-decoder.py`), optional startup decoder warmup, per-sample leading-silence trimming in live playback, and optional offline binary asset pickers (`binaryAssets73.js`, `build-binary-assets.py`).

### V7.4 — Persistent KV ring buffer & startup timeline probes
[`vieneu-turbo-v7.4/`](vieneu-turbo-v7.4/) · [`V7.4-Optimization-Plan.md`](vieneu-turbo-v7.4/V7.4-Optimization-Plan.md) · [`V7.4-Startup-Timeline.md`](vieneu-turbo-v7.4/V7.4-Startup-Timeline.md) · [`V7.4-Persistent-KV-Probe.md`](vieneu-turbo-v7.4/V7.4-Persistent-KV-Probe.md)

Standalone experimental scripts and JSON traces investigating:
- Fixed-capacity persistent KV ring buffers and append kernels (`persistentKV74.js`, `ringAttention74.js`, `build-persistent-kv74.py`)
- Binary asset loading, CRC checks, and warmup (`binaryAssets74.js`, `binaryCRC74.js`, `binaryLoad74.cjs`)
- Startup timeline and cross-loader/queue-isolation measurements (`startupTimeline74.cjs`, `combination74.cjs`)

### V7.5 — GPU-first initialization (Arm B, shipped)
[`vieneu-turbo-v7.5/`](vieneu-turbo-v7.5/) · [`V7.5-GPU-First-Prototype.md`](vieneu-turbo-v7.5/V7.5-GPU-First-Prototype.md) · [`V7.5-GPU-First-Benchmark-Report.md`](vieneu-turbo-v7.5/V7.5-GPU-First-Benchmark-Report.md) · [`V7.5-Session-Isolation.md`](vieneu-turbo-v7.5/V7.5-Session-Isolation.md)

Ships **Arm B** (GPU-first initialization with lazy serialized CPU fallback) as an overlay on top of V7.3:
- **`sessionCoordinator75.js`**: serializes all `InferenceSession.create` calls through one FIFO queue (`peakSessionCreations === 1`), deduplicates concurrent calls, handles cancellation/timeout/worker-recovery, and performs idempotent disposal including late completions.
- **`engine.js`, `audioGPU.js`, `streamDecoder72.js`, `decoderOptions73.js`, `index.html`**: routes every runtime session creation through `sessionCoordinator75`, defers standalone CPU acoustic/decoder sessions on GPU startup, keeps V7.3 production selectable as **Arm A**, and adds `device.lost` cleanup.
- **Measured hardware results (N = 5 head-to-head, 0 timeouts):**
  - **GTX 1050 Ti:** `ready` **5,168 → 3,389 ms (−34.4%)**, cold first PCM **5,837 → 4,527 ms (−22.4%)**, warm synth **294 → 302 ms (+2.7%)**
  - **RX 580:** `ready` **6,218 → 3,296 ms (−47.0%)**, cold first PCM **7,012 → 4,467 ms (−36.3%)**, warm synth **515 → 342 ms (−33.7%)**
- **Same 2-sentence profile — Motorola phone (`qualcomm/adreno-8xx`) vs PC (Arm B, long 6.48 s audio):**
  - **Phone `adreno-8xx`:** **1,926 ms** (**0.30× RTF**, 7.2× faster than phone CPU `13,881 ms`)
  - **PC RX 580 (`gcn-4`):** **2,070 ms** (**0.32× RTF**)
  - **PC GTX 1050 Ti (`pascal`):** **2,418 ms** (**0.37× RTF**)
  - Uses a capability-based hardware GPU check (`!isFallbackAdapter && maxComputeInvocationsPerWorkgroup >= 256`) with safe non-NVIDIA defaults and automatic fallback.
- Also includes `direct-baseline.cjs`, `isolate-init.cjs`, `bench-phone-auto.cjs`, `bench-pc-same-profile.cjs`, and `test-v75-coordinator.cjs` (`6/6` passing).

---

## Credits & License

- Original **VieNeu-TTS** by Pham Nguyen Ngoc Bao ([VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS), [model card](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo)).
- Decoder includes [MOSS Audio Tokenizer Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX).
- ONNX Runtime, SEA, and Brotli carry their own licenses and notices inside `Turbo-B-GPU-V6.1/`.
- See [`LICENSE`](LICENSE) in the repository root for license details.

This independent browser port is unaffiliated with the upstream authors. Use synthetic voices responsibly and disclose generated speech where appropriate.
