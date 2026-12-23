# VieNeu Turbo B Compact WebGPU V6.4 handoff

Open the full offline ZIP directly after extraction, or overlay the patch onto the extracted `Turbo-B-GPU-V6.3.zip` build (SHA-256 `53d20b675222723437db078377f250cd34f7b707ccbf5a7fe172930e32edd228`). The weights, frontend, and decoder carry over from V6.3. The updated files are under `experiments/vieneu-turbo-v6.4/`.

## Reproduce the release workload

Use `Xin chào, hôm nay trời đẹp quá.`, Adam, seed 198, temperature 0.8, 4-frame joint readback, merged submissions, and the WebGPU decoder. For the RX 580 use Packed 64 / 16. On the GTX 1050 Ti start with Packed 512 / 32 and the verified V6.3 per-site hybrid for that reference. Its QKV, attention output, gate/up and down shapes are `32/32`, `64/32`, `512/32`, `128/32` respectively, all one accumulator, `vec4` loads and tree reductions. Retune only if reproducing the V6.3 reference on different hardware.

The benchmark selector measures sampling, prompt prefill, INT8 matrices and prompt reuse separately. For the RX 580 use fused scoring/local top-25 and `8/256/32` prefill; for the GTX 1050 Ti use truncated bitonic and `8/64/64`. Keep the original 8-column INT8 kernel on both. Leave prompt reuse off for first-request benchmarking and enable it for exact repeats. Save JSON after each run. The complete report keeps the comparisons separate. Rankings can change with driver, clocks and workload.

To reproduce the fixed controls without running the tuner, run this in Chrome DevTools on the extracted page after the controls load. Set `nvidia` according to the active adapter; verify the exported adapter before comparing timings.

```js
const nvidia = false; // true for the GTX 1050 Ti
await init(4, 'v2', () => {});
backbone.choice = await backbone.candidate(nvidia ? 512 : 64, nvidia ? 32 : 16, false);
const shapes = nvidia ? {qkv: 32, attentionOut: 64, gateUp: 512, down: 128} : {};
backbone.hybrid = Object.fromEntries(await Promise.all(Object.entries(shapes).map(async ([kind, size]) => [
  kind, await backbone.projectionCandidate63(kind, {size, width: 32, accum: 1, load: 4, reduction: 'tree'}),
])));
document.getElementById('projectionMode63').value = nvidia ? 'manual' : 'baseline';
```

For **Current combination vs. V6.3**, set the candidate options first, then run the comparison once with prompt reuse off and once with prompt reuse on. The control arm uses the original sampler, prefill and INT8 kernels in both runs. Keep the tab visible during measurements.

## Where to work next

- `acoustic64.js` provides exact rank merge, truncated bitonic and fused scoring/local top-25. The latter still uses a final merge; its two costs are visible under token scoring and sampling. Keep the standard softmax/nucleus loop, tie order, and RNG draws.
- `gpu.js` compiles prompt-only matrix variants from the existing packed weights; resident single-row decoding still runs the V6.3 hybrid or reference. Prefill and acoustic optimizations can be combined without altering the model.
- `acGPU.js` holds resident acoustic operators, diagnostics, and the latest prompt's causal state. Exact prompt reuse skips all prompt computation. On text change it reuses only the first two rows with identical embeddings. The voice-reference suffix is after the sentence, so it cannot reuse its deep KV state across unrelated texts.
- V6.5–V6.8 evaluated acoustic input fusion, vector INT8 loads, shared passes, adaptive readback, register-blocked reductions and query caching during prompt attention. None replaced the selected V6.4 settings. See `HANDOFF-V6.8.md` and the version reports for the measured results.
