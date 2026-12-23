# VieNeu Turbo B Compact WebGPU V7.2

Extract the full ZIP and open `index.html` in Chrome, or extract the patch over a clean **V7.1** folder. Both run offline from `file://`.

- **Complete sentence** is the default. After selecting **Load V6.9 GPU settings**, try **Stateful · 2/4/8 frames per chunk** in the playback decoder control. These are minimum scheduling units; the GPU readback cadence determines when frames become available and the decoder combines pending chunks if it falls behind. The first sentence uses the stateful WebGPU decoder; later sentences and CPU/WASM playback use the original full decoder.
- **Batch prompt prefill** is a separate experiment for parallel GPU sentences. It packs variable-length rows into shared projection dispatches and uses independently addressed attention caches. The runtime keeps serial prompt prefill when the combined scratch or dispatch would exceed device limits.
- The page reports first decoded PCM separately from the estimated output time on the Web Audio clock. The JSON export also captures the worklet's final underrun count when saved after playback. Exported WAVs contain the usual 150 ms gaps between sentences.

The streaming modes are for testing. They decoded PCM earlier in some trials, but buffering and decoder overhead made estimated playback start later than complete-sentence mode on both tested GPUs.

See `V7.2-Optimization-Report.md` for matched hardware results and `V7.2-Benchmark.json` in the release handoff for the raw measurements. `build-stream-decoder.py` regenerates the streaming graph from the ONNX model stored in `decoder.js`; the browser reuses the original model initializers.
