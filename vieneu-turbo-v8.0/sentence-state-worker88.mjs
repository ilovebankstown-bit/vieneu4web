/* Worker-loadable CPU sentence state. No DOM/page globals are referenced.
 * Assets: backbone.wasm, heads.bin, mixed.bin, acoustic.onnx, decoder.onnx.
 * Config: { ortModuleUrl, ortMjsUrl, ortWasm, bits, vocab, merges, voiceAnchor,
 *          voiceCodes, seed, temperature }. This module is intentionally not
 * selected by the production scheduler until parity/resource gates pass.
 */
'use strict';

const H = 768, TXT = 419;

function requireBuffer(assets, name) {
  const value = assets?.[name];
  if (!(value instanceof ArrayBuffer) && !ArrayBuffer.isView(value)) throw new Error(`missing worker model asset: ${name}`);
  return value instanceof ArrayBuffer ? new Uint8Array(value) : new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
}

function tokenize(text, vocab, merges) {
  const alphabet = Array(256); let extra = 256;
  for (let i = 0; i < 256; i++) alphabet[i] = String.fromCodePoint((i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : extra++);
  const ranks = new Map(merges.map(([a, b], i) => [`${a} ${b}`, i]));
  const encoder = new TextEncoder(), ids = [];
  for (const part of text.normalize('NFC').match(/'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu) || []) {
    const pieces = Array.from(encoder.encode(part), byte => alphabet[byte]);
    for (;;) {
      let at = -1, best = Infinity;
      for (let i = 1; i < pieces.length; i++) { const rank = ranks.get(`${pieces[i - 1]} ${pieces[i]}`); if (rank < best) { best = rank; at = i; } }
      if (at < 0) break;
      pieces.splice(at - 1, 2, pieces[at - 1] + pieces[at]);
    }
    for (const token of pieces) ids.push(vocab[token] ?? 43);
  }
  return ids;
}

async function createSentenceState(config, assets) {
  const wasmBytes = requireBuffer(assets, 'backbone.wasm');
  const headBytes = requireBuffer(assets, 'heads.bin');
  const mixedBytes = requireBuffer(assets, 'mixed.bin');
  const acousticBytes = requireBuffer(assets, 'acoustic.onnx');
  const decoderBytes = requireBuffer(assets, 'decoder.onnx');
  if (!config?.ortModuleUrl || !config?.ortMjsUrl || !config?.ortWasm) throw new Error('worker state requires ORT module, mjs and wasm URLs');
  if (!Array.isArray(config.merges) || !config.vocab || !(config.voiceAnchor instanceof Float32Array) || !Array.isArray(config.voiceCodes)) {
    throw new Error(`worker state requires tokenizer and voice data (merges=${Array.isArray(config.merges)} vocab=${Boolean(config.vocab)} anchor=${config.voiceAnchor?.constructor?.name ?? typeof config.voiceAnchor} voiceCodes=${Array.isArray(config.voiceCodes)})`);
  }

  const ort = await import(config.ortModuleUrl);
  // ORT expects a path map; a bare string is concatenated with the wasm glue
  // filename and produces an invalid blob URL in worker realms.
  ort.env.wasm.wasmPaths = { mjs: config.ortMjsUrl };
  ort.env.wasm.wasmBinary = requireBuffer(assets, 'ort.wasm');
  ort.env.wasm.numThreads = 1;
  const sessions = await Promise.allSettled([
    ort.InferenceSession.create(acousticBytes, { executionProviders: ['wasm'], intraOpNumThreads: 1 }),
    ort.InferenceSession.create(decoderBytes, { executionProviders: ['wasm'], intraOpNumThreads: 1 }),
  ]);
  const acoustic = sessions[0].status === 'fulfilled' ? sessions[0].value : null;
  const decoder = sessions[1].status === 'fulfilled' ? sessions[1].value : null;
  const sessionFailure = sessions.find(result => result.status === 'rejected');
  if (sessionFailure) {
    await Promise.allSettled([acoustic?.release?.(), decoder?.release?.()]);
    throw sessionFailure.reason;
  }
  const knownAssetBytes = Object.values(assets).reduce((total, value) => total + (value instanceof ArrayBuffer ? value.byteLength : ArrayBuffer.isView(value) ? value.byteLength : 0), 0);
  let api, closed = false, seed = config.seed >>> 0, peakWasmBytes = 0, peakKnownBytes = knownAssetBytes, lastPcmBytes = 0;
  try {
    const instance = await WebAssembly.instantiate(wasmBytes, { env: { powf: Math.pow, expf: Math.exp, cosf: Math.cos, sinf: Math.sin } });
    api = instance.instance.exports;
    peakWasmBytes = api.memory.buffer.byteLength;
    const heads = api.__heap_base.value, out = heads + headBytes.byteLength, weights = out + 4096;
    const need = weights + mixedBytes.byteLength - api.memory.buffer.byteLength;
    if (need > 0) api.memory.grow(Math.ceil(need / 65536));
    peakWasmBytes = Math.max(peakWasmBytes, api.memory.buffer.byteLength);
    new Uint8Array(api.memory.buffer, heads, headBytes.byteLength).set(headBytes);
    new Uint8Array(api.memory.buffer, weights, mixedBytes.byteLength).set(mixedBytes);
    const metadata = config.mixedMetadata;
    if (!Array.isArray(metadata) || metadata.length !== 84) throw new Error('worker state requires 84 mixed metadata entries');
    const metaPtr = api.setup(weights, config.bits);
    new Uint32Array(api.memory.buffer, metaPtr, 336).set(metadata.flat());
    api.prepare?.(1);
    const histories = Array.from({ length: 16 }, () => []), anchor = config.voiceAnchor, voiceCodes = config.voiceCodes;
    const block = ch => ch < 0 ? heads : heads + 1024 + TXT * 432 + ch * (1024 + 1024 * 432);
    const embedding = token => { const ch = token < TXT ? -1 : Math.floor((token - TXT) / 1024), id = ch < 0 ? token : (token - TXT) % 1024; api.row(block(ch), ch < 0 ? TXT : 1024, id, out); return new Float32Array(api.memory.buffer, out, H).slice(); };
    const embed = (id, codes) => { const vector = embedding(id); if (codes) for (let ch = 0; ch < 16; ch++) { if (codes[ch] === 1024) continue; const row = embedding(TXT + ch * 1024 + codes[ch]); for (let i = 0; i < H; i++) vector[i] += row[i]; } for (let i = 0; i < H; i++) vector[i] += anchor[i]; return vector; };
    const project = (hidden, ch) => { new Float32Array(api.memory.buffer, api.input(), H).set(hidden); api.packedScores(api.input(), block(ch), out, ch < 0 ? TXT : 1024); return new Float32Array(api.memory.buffer, out, ch < 0 ? TXT : 1024).slice(); };
    const random = () => { seed = (Math.imul(1664525, seed) + 1013904223) >>> 0; return (seed + .5) / 4294967296; };
    function pick(scores, history, draw, temp) {
      for (const id of new Set(history)) scores[id] = scores[id] < 0 ? scores[id] * 1.2 : scores[id] / 1.2;
      const ids = [];
      for (let i = 0; i < scores.length; i++) { if (ids.length === 25 && scores[i] <= scores[ids[24]]) continue; let j = Math.min(ids.length, 24); while (j > 0 && scores[i] > scores[ids[j - 1]]) { if (j < 25) ids[j] = ids[j - 1]; j--; } ids[j] = i; }
      if (!temp) return ids[0];
      const probs = ids.map(i => Math.exp((scores[i] - scores[ids[0]]) / temp)), total = probs.reduce((a, b) => a + b, 0); let sum = 0, k = 0;
      while (k < 25 && sum < total * .95) sum += probs[k++];
      let r = draw() * sum; for (let i = 0; i < k; i++) if ((r -= probs[i]) <= 0) return ids[i]; return ids[k - 1];
    }
    async function frame(input, position, temp, control) {
      const draws = Array.from({ length: 16 }, random), h = new Float32Array(2 * H);
      new Float32Array(api.memory.buffer, api.input(), input.length).set(input);
      const backbone = new Float32Array(api.memory.buffer, api.forward(input.length / H, position), H).slice();
      h.set(backbone); h.set(embedding(5), H);
      let kv = null, ended = false; const codes = [];
      let acousticInput = h;
      for (let ch = 0; ch < 16; ch++) {
        if (control.cancelled()) throw new Error('Generation stopped.');
        const positions = ch ? [BigInt(ch + 1)] : [0n, 1n];
        const result = await acoustic.run({ token_emb: new ort.Tensor('float32', acousticInput, [1, positions.length, H]), position_ids: new ort.Tensor('int64', BigInt64Array.from(positions), [1, positions.length]), past_k_0: kv?.k ?? new ort.Tensor('float32', new Float32Array(0), [1, 8, 0, 96]), past_v_0: kv?.v ?? new ort.Tensor('float32', new Float32Array(0), [1, 8, 0, 96]) });
        kv = { k: result.present_k_0, v: result.present_v_0 }; const hidden = result.hidden.data;
        if (!ch) { const stop = project(hidden.subarray(0, H), -1); ended = stop[6] === Math.max(...stop); }
        const scores = project(hidden.subarray((positions.length - 1) * H), ch), code = pick(scores, histories[ch], () => draws[ch], temp);
        histories[ch].push(code); if (histories[ch].length > 64) histories[ch].shift(); codes.push(code);
        acousticInput = embedding(TXT + ch * 1024 + code);
      }
      // Yield a task (not merely a microtask) after each full frame so worker
      // message events, especially CANCEL, can run during long synthesis.
      await new Promise(resolve => setTimeout(resolve, 0));
      return { codes, ended };
    }
    return {
      resourceSnapshot() {
        const wasmBytes = api?.memory?.buffer?.byteLength ?? 0;
        const knownResidentBytes = knownAssetBytes + wasmBytes + lastPcmBytes;
        peakKnownBytes = Math.max(peakKnownBytes, knownResidentBytes);
        return { wasmBytes, peakWasmBytes, assetBytes: knownAssetBytes, lastPcmBytes, knownResidentBytes,
          peakKnownBytes, knownBytesAreLowerBound: true, ortHeapBytes: null, ortHeapObservable: false,
          acousticSession: Boolean(acoustic), decoderSession: Boolean(decoder) };
      },
      async run(job, control) {
        if (closed) throw new Error('sentence state closed');
        seed = job.seed >>> 0; for (const history of histories) history.length = 0;
        const tokens = [16, 3, ...tokenize(job.phonemes, config.vocab, config.merges), 4];
        const rows = new Float32Array((tokens.length + voiceCodes.length) * H);
        tokens.forEach((token, i) => rows.set(embed(token), i * H));
        voiceCodes.forEach((codes, i) => rows.set(embed(7, codes), (tokens.length + i) * H));
        const frames = []; let input = rows, position = 0, ended = false;
        const cap = Math.min(240, 24 + 2 * job.phonemes.length), temperature = job.temperature ?? config.temperature ?? .8;
        for (let t = 0; t < cap; t++) { if (control.cancelled()) throw new Error('Generation stopped.'); const next = await frame(input, position, temperature, control); frames.push(next.codes); position += input.length / H; if (next.ended) { ended = true; break; } input = embed(5, next.codes); }
        if (control.cancelled()) throw new Error('Generation stopped.');
        const codes = Int32Array.from(frames.flat());
        const decoded = await decoder.run({ audio_codes: new ort.Tensor('int32', codes, [1, frames.length, 16]), audio_code_lengths: new ort.Tensor('int32', Int32Array.of(frames.length), [1]) });
        const data = decoded.audio.data, length = decoded.audio.dims.at(-1), channels = data.length / length, pcm = channels === 1 ? Float32Array.from(data) : new Float32Array(length);
        if (channels !== 1) for (let c = 0; c < channels; c++) for (let i = 0; i < length; i++) pcm[i] += data[c * length + i] / channels;
        lastPcmBytes = pcm.byteLength;
        return { codes, ended, pcm };
      },
      async close() { if (closed) return; closed = true; await Promise.allSettled([acoustic.release?.(), decoder.release?.()]); api = null; },
    };
  } catch (error) {
    await Promise.allSettled([acoustic.release?.(), decoder.release?.()]);
    throw error;
  }
}

export { createSentenceState, tokenize };
