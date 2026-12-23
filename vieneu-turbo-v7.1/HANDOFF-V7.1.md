# VieNeu Turbo B Compact WebGPU V7.1

Open `index.html` from the extracted full ZIP in Chrome. The patch ZIP overlays the extracted **V7.0** release. Both work offline. **Load V6.9 GPU settings** selects the established 4-slot RX 580 or 8-slot GTX 1050 Ti configuration.

**Play as sentences are ready** plays sentences in order. **First-sentence playback** defaults to **Complete sentence**. To try incremental playback, select **After 4 frames** or **After 8 frames** with the joint GPU path and batched readback enabled. These options prepare 320 ms or 640 ms of audio, respectively, while generating the remaining codec frames. At sentence completion, the player uses the full-sentence decode for the remainder of playback and for WAV export. A 150 ms pause is inserted only between sentences. If the player runs out of buffered audio before the rest of a sentence is ready, it records an underrun.

**Stop** cancels playback and generation; **Stop playback** lets generation continue. CPU-only generation and the completed WAV use the full-sentence decoder path. See `V7.1-Optimization-Report.md` for the tested combinations and `V7.1-Benchmark.json` for raw runs and decoder parity.

The JSON report includes asset readiness, decoder session readiness, acoustic setup, first PCM, first output estimate, and underruns. First output comes from the Web Audio clock. Prefix timing includes its decoder inference; the separate `availableMS` field is measured from Generate to the required codec readback.
