# VieNeu Turbo B Compact WebGPU V6.9 — sentence batching experiment

V6.9 branches from the verified V6.4 runtime. Apply `Turbo-B-GPU-V6.9-Patch.zip` to an extracted **V6.4** build. Alternatively, extract `Turbo-B-GPU-V6.9.zip` and open `index.html` in a WebGPU-capable Chrome or Edge. The full archive includes the models and runs offline. See `HANDOFF-V6.4.md` for the verified per-GPU backbone settings.

1. Set the backbone to **WebGPU V3 · Auto**, the acoustic engine to **WebGPU · Experimental**, the acoustic kernel to **Parallel projection + sampling · tile8**, and **GPU scheduling** to **One device, one submission**. Enable **One submit per batch** and set **Joint GPU frame readback** to **4 frames**.
2. Choose **2 sentences**, **4 sentences**, or **8 sentences** under **Parallel GPU sentences**. Paste a document with multiple pronunciation chunks and select **Generate voice**. Serial is the default; a single chunk continues to use the V6.4 path.
3. Select **Save JSON report** to export the actual slot count, per-sentence frame/stop data, refill and submission counts, wall time, and optional GPU timestamps. Both decoder modes were included in parity checks. **Save WAV** exports sentences in document order with the existing 150 ms pauses.

Each slot has its own causal KV, repetition history, and RNG (`seed + sentence index`). The batch replaces completed slots at the next readback, so each slot can submit up to three discarded frames beyond its stop when the readback interval is four. The parallel path prefills each newly admitted prompt once; V6.4 prompt-cache reuse still applies to serial mode. Unsupported settings use the serial path. A failed parallel run retries serial from the original seeds; the exported profile records the fallback.

`V6.9-Benchmark.json` contains the raw benchmark samples and diagnostic replays. `V6.9-Optimization-Report.md` gives the comparison and tested hardware. The RTX 3060 was not tested. Prefill tiling, decoder changes, and streaming playback are separate follow-ups.
