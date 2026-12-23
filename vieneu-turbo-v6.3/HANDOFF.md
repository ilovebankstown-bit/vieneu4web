# VieNeu Turbo GPU V6.3 handoff

Resume with the V6.3 full ZIP or overlay the V6.3 patch on a complete V6.2 copy. The source overlay in `experiments/vieneu-turbo-v6.3/` does not include the model. Use the offline Chrome/Edge page and keep it visible. The production simulator's TTS runtime is separate.

Transfer `Turbo-B-GPU-V6.3.zip`, `Turbo-B-GPU-V6.3-Patch.zip`, `V6.3-Benchmark.json`, and `V6.3-Optimization-Report.md` with this handoff. The benchmark JSON contains the raw exports, including the faster V6.2 NVIDIA reference and the alternate-reference run. Do not pool runs across those sessions.

The patch base is `Turbo-B-GPU-V6.2.zip` with SHA-256 `43d9874ef4fe83c18ab1ebf24d2284033cce71c1f8ab45413a3b7896131725ac`. Extract V6.2, unpack the patch directly into the directory containing `index.html`, and allow replacement. The full archive includes the model and runtime and requires no other download.

The reference phrase is `Xin chào, hôm nay trời đẹp quá.`, Adam, seed 198, T=0.8. Expect 24 emitted frames on verified hardware. Set 4-frame joint readback and note submission mode. Use **Tune hybrid backbone** to collect known-good versus hybrid measurements inside one browser session. Save JSON directly afterward. `hybridTest.tests` has final performance, `hybridTest.projections` has screening data, and `hybridTest.diagnostics` has prompt-inclusive versus steady-state whole-pass times. `hybridTest.acousticDiagnostic` contains split-pass data for the second frame. These pass costs include instrumentation effects, and the first frame contains prompt plus acoustic work.

Against the strongest measured V6.2 NVIDIA width, V6.3 reduced median joint generation from 382.95 to 367.60 ms and median total from 447.15 to 435.45 ms. The RX 580 retained its V6.2 kernel. The acoustic register-reduction and split-normalization comparisons retained the existing acoustic path on both GPUs. Consult the report before changing any defaults.

## Code map

- `gpu.js`: normal prompt and generation dispatches. `projectionParams` is shared by inference and the projection trial. Overrides apply after prefill, during single-row autoregressive generation. The packed storage buffer is bound with scalar and vector read-only views. Dynamic parameters remain in 32 KiB slots with 256-byte offsets; a batch of four needs all four slots.
- `projection63.js`: shape-specialized WGSL; v3 mixed compressed matrices; scalar, `vec2`, or `vec4` loads across adjacent output channels; 1, 2, or 4 register accumulators; shared reduction or a one-barrier register reduction. The screen uses the 12 shipped matrix groups on a deterministic input, first sweeping workgroup and width, then trying register, load, and reduction variants at the strongest shape. Timestamps rank the diagnostic screen when available. Full inference runs with timestamps off determine selection.
- `studio.js`: benchmark and cache lifecycle, verified GPU runs, exact token/stop parity, UI controls. `restoreHybrid63` compiles only saved selections. Baseline mode bypasses the cache. Manual overrides are session-local. GPU fallback and export paths are retained.
- `acGPU.js`: optional acoustic diagnostic pass ranges and independent, off-by-default register-reduction and split normalization/quantization candidates for the existing `tile8-merge-int` path. `acousticReductionTest` and `acousticFusionTest` each hold an isolated same-session comparison. The frame's split acoustic time is omitted from ordinary acoustic pass statistics.

## Next optimization experiments

1. Start with the most expensive measured projection and acoustic category in the optimization report. Use the same device/browser session for controls, six or more interleaved samples, and code/stop parity. If acoustic matrix multiplication dominates, first vary its tiling and row reuse independently, preserving the INT8 correction and sampling order.
2. Current backbone already joins QKV and gate/up projections, folds projection residual adds, combines rotary with KV cache writes, scales attention logits and softmax in one pass, and combines FFN activation and multiplication. Benchmark additional fusion individually: the cross-workgroup dependencies in RMSNorm and residual normalization make naive fusion unsafe.
3. For additional packed variants, test adjacent-channel vector loads separately from codebook vector loads or a different upload layout. Confirm register and shared-storage use; do not assume a subgroup or more outputs per invocation helps. Evolve the shader cache version when changing generated WGSL.
4. Keep future work independently selectable: compute-pass reuse, fused packed matvec, more GPU-resident intermediates, adaptive batches, verified speculative decoding, GPU decoder stages, and streaming audio. Streaming or decoder changes need first-audio latency and waveform verification in addition to token parity.
