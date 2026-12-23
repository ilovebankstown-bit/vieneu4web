# VieNeu Turbo B Compact WebGPU optimization handoff

Use **V6.4** for deployment. V6.5–V6.8 are offline experimental builds; their reports and benchmark JSON record why the V6.4 settings were retained. See `HANDOFF-V6.4.md` for the exact GPU settings and reproduction steps.

Each version has a full ZIP and a patch ZIP. Use the full ZIP by itself or extract the patch over the preceding full build's directory (`V6.8` over `V6.7`, through `V6.4` over `V6.3`). Open `index.html` from the resulting folder. Preserve the folder contents so the local weights, frontend and WASM decoder can load. The reports and benchmark JSON are also available alongside the archives.

The benchmark compares the same 24-frame Adam sample with the same seed, temperature, and GPU per session; the settings under test are the only differences. Each candidate needs greater than 3% improvement in both the joint median and median within-round joint change, no increase in median total, and output parity. Timestamp replay is diagnostic. Offline parity compares codec IDs, stop positions, pronunciation and common WASM PCM against V6.3. CPU/WASM is also verified with WebGPU unavailable.

| Version | Main experiments |
|---|---|
| V6.4 | Exact acoustic top-k, multi-row prompt prefill, INT8 tiles, prompt reuse |
| V6.5 | Fused acoustic input/normalization/quantization, aligned INT8 loads |
| V6.6 | Shared compute passes, adaptive 4/8-frame readback |
| V6.7 | Register-blocked acoustic reductions |
| V6.8 | Cached query heads for multi-row prompt attention |
