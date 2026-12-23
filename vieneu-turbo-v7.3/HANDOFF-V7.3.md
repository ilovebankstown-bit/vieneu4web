# VieNeu Turbo B Compact WebGPU V7.3

Open `index.html` from the extracted full ZIP in Chrome. Apply the patch ZIP over a clean extracted **V7.2** release. **Load V6.9 GPU settings** selects the established RX 580 or GTX 1050 Ti settings. Full-sentence playback is the default.

- **Playback decoder**: select 2-, 4-, or 8-frame stateful decoding or the hybrid four-frame preview. Streaming only applies to the first sentence and requires the joint WebGPU path. The hybrid finishes with the complete decoder. CPU/WASM always uses the complete decoder.
- **Keep streaming KV on WebGPU** and **Decoder attention setup** are independent. The latter selects the original graph, shared RoPE/masks, or shared RoPE with a WebGPU mask kernel. The original graph is the default selection.
- **Warm up full WebGPU decoder during startup** overlaps one synthetic 24-frame run with model preparation when possible. It is off by default.
- **Trim verified leading quiet audio in live playback** skips up to 150 ms of the first sentence only, using a per-sample threshold. It does not change the exported WAV or the speech offset reported for its PCM. JSON reports also include the estimated speech output time.
- **V7.3 asset experiments**: choose three workers or use the optional binary files with the file pickers. Pick one `mixed-*.bin` and optionally `voices-fp32.bin`. A GPU-ready file is used only by the tiled WebGPU backbone; the original model asset remains available for CPU/WASM. `voices-fp16.bin` is a separate lossy experiment. The file picker works offline and may be needed again after reopening the page.

**Stop** cancels synthesis and playback; **Stop playback** lets synthesis and export finish. The experiment uses the V7.2 model, pronunciation and vocabulary assets. See `V7.3-Optimization-Report.md` for measurements, acceptance criteria and limitations.

To regenerate the optional files, run `python build-binary-assets.py <extracted-full-release> <output-directory>` with NumPy installed. To rebuild the decoder graph overlays, use V7.2's `build-stream-decoder.py --onnx`, then run `build-shared-decoder.py` on that model with and without `--external-mask`.
