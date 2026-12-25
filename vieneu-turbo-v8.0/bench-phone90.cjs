'use strict';
/*
 * Times the built release folder in Chrome on an Android phone connected by adb.
 *   SERIAL=<adb serial> node bench-phone90.cjs
 * BROWSER is the Android package, by default Chrome. A WebView browser also works
 * if it allows remote debugging.
 * THREADS=4+2 forces backbone and ONNX threads; the page must be fresh, so use one
 * value per run of this script.
 * VARIANTS is a JSON list of {label, set: {elementId: value}, click, text, runs}.
 * It opens one tab of its own, closes it afterwards and touches no other tab.
 */
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const DIR = path.resolve(__dirname, '..', 'dist', 'vieneu-turbo-v8.0');
const { SERIAL, ADB = 'adb', RUNS = '3', MODES = 'auto', BROWSER = 'com.android.chrome', TEXT = 'Xin chào, hôm nay trời đẹp quá.' } = process.env;
const OUT = process.env.OUT || path.join(__dirname, 'Phone-Report.json');
const PORT = 9347, CDP = 9348;
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.wasm': 'application/wasm' };
if (!SERIAL) throw Error('Set SERIAL to the phone\'s adb serial');
const adb = (...args) => execFileSync(ADB, ['-s', SERIAL, ...args], { encoding: 'utf8', timeout: 20000 });
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

const server = http.createServer((req, res) => {
  const name = path.basename(decodeURIComponent(new URL(req.url, 'http://x').pathname)) || 'index.html', file = path.join(DIR, name);
  if (!fs.existsSync(file)) { res.writeHead(name === 'favicon.ico' ? 204 : 404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(name)] || 'application/octet-stream', 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' });
  fs.createReadStream(file).pipe(res);
});

(async () => {
  await new Promise(resolve => server.listen(PORT, '127.0.0.1', resolve));
  let socket, tab;
  try {
    adb('reverse', `tcp:${PORT}`, `tcp:${PORT}`);
    const token = 'bench' + Date.now(), url = `http://localhost:${PORT}/index.html?${token}`;
    adb('shell', 'am', 'start', '-a', 'android.intent.action.VIEW', '-d', url, BROWSER);
    for (let i = 0; i < 40 && !tab; i++) {
      await sleep(500);
      const pid = BROWSER === 'com.android.chrome' ? '' : adb('shell', `pidof ${BROWSER} || true`).trim().split(' ')[0];
      adb('forward', `tcp:${CDP}`, `localabstract:${pid ? 'webview_devtools_remote_' + pid : 'chrome_devtools_remote'}`);
      const tabs = await fetch(`http://127.0.0.1:${CDP}/json/list`).then(r => r.json()).catch(() => []);
      tab = tabs.find(t => t.url.includes(token)); // only ever our own tab
    }
    if (!tab) throw Error('The page did not open in the browser on the phone');
    socket = new WebSocket(`ws://127.0.0.1:${CDP}/devtools/page/${tab.id}`);
    await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = () => reject(Error('Cannot reach the tab')); });
    let id = 0; const waiting = new Map();
    socket.onmessage = ({ data }) => { const m = JSON.parse(data); waiting.get(m.id)?.(m); waiting.delete(m.id); };
    // A crashed page closes the connection, or simply never answers.
    const gone = new Promise((_, reject) => { socket.onclose = () => reject(Error('The page crashed or was closed')); });
    gone.catch(() => {});
    const send = (method, params = {}) => Promise.race([gone, sleep(60000).then(() => { throw Error('The page stopped answering'); }), new Promise(resolve => { waiting.set(++id, resolve); socket.send(JSON.stringify({ id, method, params })); })]);
    const evaluate = async expression => {
      const { result, error } = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      if (error || result.exceptionDetails) throw Error(error?.message || result.exceptionDetails.exception?.description || 'page error');
      return result.result.value;
    };
    const until = async (expression, seconds) => {
      for (const end = Date.now() + seconds * 1000; Date.now() < end; await sleep(400)) if (await evaluate(expression)) return;
      throw Error('Timed out: ' + await evaluate("document.querySelector('#status')?.textContent + ' | hidden ' + document.hidden"));
    };
    await until("!!document.querySelector('#go') && !document.querySelector('#go').disabled", 60);
    if (process.env.THREADS) {
      const [backbone, onnx] = process.env.THREADS.split('+').map(Number);
      await evaluate(`globalThis.V85_BACKBONE_THREADS=${backbone};globalThis.V80_CPU_THREADS=${onnx};true`);
    }
    const runs = [];
    const variants = process.env.VARIANTS ? JSON.parse(process.env.VARIANTS) : [{ label: '' }];
    for (const mode of MODES.split(',')) for (const variant of variants) {
     await evaluate(`(()=>{for(const [id,value] of Object.entries(${JSON.stringify(variant.set || {})})){const e=document.getElementById(id);if(e.type==='checkbox')e.checked=value;else e.value=value}})()`);
     if (variant.click) {
      await evaluate(`document.getElementById(${JSON.stringify(variant.click)}).click()`);
      await until("!document.querySelector('#go').disabled", 180);
      console.log(variant.label, await evaluate("document.querySelector('#resultsV2').textContent"));
     }
     for (let i = 0; i < +(variant.runs ?? RUNS); i++) {
      const at = await evaluate(`(()=>{const $=s=>document.querySelector(s);$('#live70').checked=false;$('#line').value=${JSON.stringify(variant.text || TEXT)};if($('#mode90').value!==${JSON.stringify(mode)}){$('#mode90').value=${JSON.stringify(mode)};$('#mode90').onchange()}globalThis.__v80LastReport=null;globalThis.__v88LastStopState70=null;$('#go').scrollIntoView({block:'center'});const b=$('#go').getBoundingClientRect();return{x:b.x+b.width/2,y:b.y+b.height/2}})()`);
      for (const type of ['mousePressed', 'mouseReleased']) await send('Input.dispatchMouseEvent', { type, ...at, button: 'left', clickCount: 1 });
      await until("!!globalThis.__v88LastStopState70 && !document.querySelector('#go').disabled", 180);
      const report = await evaluate("(()=>{const r=globalThis.__v80LastReport;return r?JSON.parse(JSON.stringify(r)):{error:document.querySelector('#status').textContent}})()");
      runs.push({ mode, variant, run: i + 1, hidden: await evaluate('document.hidden'), report });
      const p = report.profile;
      console.log(mode, variant.label, i + 1, report.error || JSON.stringify({ used: report.autoMode90?.mode ?? report.device, recoveredFrom: report.autoMode90?.recoveredFrom, load: Math.round(report.timing.modelInitMS), synth: Math.round(report.total), speed: +report.realTime.toFixed(2), jointGPU: Math.round(p.jointGPU), acousticCPU: Math.round(p.acoustic), backboneCPU: Math.round(p.prompt + p.generation), decoder: Math.round(p.decoder), frames: p.frames, promptMS: p.batches && Math.round(p.batches[0].wait), reusedRows: p.batchSegments?.[0]?.reusedPromptRows, codes: require('node:crypto').createHash('sha256').update(JSON.stringify(report.acousticCodes)).digest('hex').slice(0, 8) }));
     }
    }
    fs.writeFileSync(OUT, JSON.stringify({ timestamp: new Date().toISOString(), phone: adb('shell', 'getprop', 'ro.product.model').trim(), text: TEXT, runs }, null, 1) + '\n');
  } finally {
    socket?.close();
    if (tab) await fetch(`http://127.0.0.1:${CDP}/json/close/${tab.id}`).catch(() => {});
    try { adb('forward', '--remove', `tcp:${CDP}`); } catch {}
    try { adb('reverse', '--remove', `tcp:${PORT}`); } catch {}
    server.close(); server.closeAllConnections();
  }
})().catch(error => { console.error(error.message); process.exit(1); }).then(() => process.exit());
