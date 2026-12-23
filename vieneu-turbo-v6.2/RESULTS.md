# VieNeu Turbo GPU V6.2

The files in this directory are an overlay for the complete `Turbo-B-GPU-V6.1` build. Copy them into a fresh copy of V6.1 and open `index.html` to run offline.

## Reference measurements

The supplied V6.1 AMD export contained five verified 24-frame runs with four frames per batch, merging and timestamps enabled, and Packed 64 / 16. Median joint generation was 539.8 ms (512.3–572.6), decoder 147.0 ms (138.1–209.6), and total 711.9 ms (658.3–750.7). The pooled steady-state medians were about 11.3 ms backbone and 7.3 ms acoustic. The export has no merge-off arm, so the earlier V6.0 and V5.9 session timings cannot isolate the effect of merging.

## V6.2 hardware comparisons

Windows Chrome 154 headless, with adapter identity verified in the reports. Input: “Xin chào, hôm nay trời đẹp quá.”, Adam, seed 198, temperature 0.8, one segment, 24 audio frames. Timestamps were off. Values are medians of warmed, interleaved runs on the same adapter in each comparison. All rows matched the complete reference audio-code stream and stop flags.

| GPU | Comparison | Configuration | Joint (ms) | Total (ms) |
|---|---|---|---:|---:|
| Radeon RX 580 | Submission, 4 frames | One submit per batch | 684.2 | 749.6 |
| Radeon RX 580 | Submission, 4 frames | One submit per frame | 686.8 | 752.1 |
| GTX 1050 Ti | Submission, 4 frames | One submit per batch | 648.0 | 735.6 |
| GTX 1050 Ti | Submission, 4 frames | One submit per frame | 631.5 | 717.4 |
| Radeon RX 580 | Width, 4 frames merged | Packed 64 / 16 (reference) | 690.3 | 762.0 |
| Radeon RX 580 | Width, 4 frames merged | Packed 64 / 8 | 675.8 | 750.3 |
| Radeon RX 580 | Width, 4 frames merged | Packed 64 / 32 | 696.7 | 765.0 |
| GTX 1050 Ti | Width, 4 frames merged | Shared 512 / 8 (reference) | 657.7 | 743.5 |
| GTX 1050 Ti | Width, 4 frames merged | Packed 512 / 16 | 628.3 | 717.3 |
| GTX 1050 Ti | Width, 4 frames merged | Packed 512 / 32 | 602.3 | 689.4 |

The submission test used four timed runs per arm; the width sweep used six. The RX 580 changes fell short of the 3% selection rule. Packed 512 / 32 reduced the GTX 1050 Ti joint median by 8.4% and the total median by 7.3% against the 512 / 8 configuration in that sweep. The automatic V3 kernel can vary between browser sessions, and this sweep does not establish a new adapter-wide default. A separate RX 580 batch comparison measured 689.9 ms at baseline, 697.5 ms at 2 frames and 684.2 ms at 4 frames, all within the selection margin.

The extracted release passed offline GPU synthesis and JSON export with timestamps on and off, and CPU/WASM synthesis. A repeat batch comparison on the RX 580 picked 4 frames (548.3 ms joint versus 580.2 ms at baseline); the different outcome across sessions is a reason to keep the batch setting selectable. Against the untouched V6.1 build on the RX 580, three fixed inputs matched 1,136 codes and all stop positions. These covered both submission modes, a two-segment input, and early stops that discarded speculative frames.
