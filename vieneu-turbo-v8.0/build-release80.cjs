'use strict';
/*
 * Assembles a complete, uploadable V8.0 app in dist/vieneu-turbo-v8.0.
 * V8.0 is an overlay: most of its files live in earlier version folders. Each
 * file is taken from the newest folder that has it, the same order the browser
 * tests use. The build fails if anything the app loads is missing.
 *
 *   node vieneu-turbo-v8.0/build-release80.cjs
 */
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'dist', 'vieneu-turbo-v8.0');
const BASE = 'Turbo-B-GPU-V6.1';
const FOLDERS = [
  path.basename(__dirname),
  ...fs.readdirSync(ROOT).filter(name => /^vieneu-turbo-v[67]\.\d+$/.test(name)).sort((a, b) => b.localeCompare(a, undefined, { numeric: true })),
  BASE,
];
// Loaded by name at run time through bytes() in assets70.js.
const PAYLOADS = ['heads', 'mixed', 'acoustic', 'decoder', 'ort', 'mjs', 'wasm', 'seacore', 'seadict'].map(name => name + '.js');
// Requested only when an off-by-default diagnostic flag is set.
const ON_DEMAND = ['sentence-worker88.js', 'sentence-state-worker88.mjs', 'acoustic87.wasm'];
const NOTICES = ['LICENSE', 'NOTICE', 'Brotli-license.txt', 'ORT-LICENSE.txt', 'ORT-Notices.txt', 'SEA-LICENSE.txt', 'SEA-Dependencies.txt'];
const HEADERS = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

function locate(name) {
  const folder = FOLDERS.find(candidate => fs.existsSync(path.join(ROOT, candidate, name)));
  if (!folder) throw Error(`Release file not found in any version folder: ${name}`);
  return folder;
}

const html = fs.readFileSync(path.join(__dirname, 'index.html'), 'utf8');
const scripts = [...html.matchAll(/<script\b[^>]*\bsrc="([^"]+)"/g)].map(match => match[1]);
if (scripts.length < 20 || scripts.some(name => /[\\/:]/.test(name))) throw Error('Unexpected script list in index.html');
const files = new Map();
for (const name of ['index.html', ...scripts, ...PAYLOADS, ...ON_DEMAND]) files.set(name, locate(name));
for (const name of NOTICES) files.set(name, BASE);

const partial = OUT + '.partial';
fs.rmSync(partial, { recursive: true, force: true });
fs.mkdirSync(partial, { recursive: true });
const manifest = [];
for (const [name, folder] of files) {
  const data = fs.readFileSync(path.join(ROOT, folder, name));
  fs.writeFileSync(path.join(partial, name), data);
  manifest.push({ name, from: folder, bytes: data.length, sha256: crypto.createHash('sha256').update(data).digest('hex') });
}
// Read by Netlify and Cloudflare Pages; ignored elsewhere.
fs.writeFileSync(path.join(partial, '_headers'), '/*\n' + Object.entries(HEADERS).map(([key, value]) => `  ${key}: ${value}\n`).join(''));
fs.writeFileSync(path.join(partial, 'README.txt'), `VieNeu Turbo Voice Studio - V8.0

Upload every file in this folder to one directory on an HTTPS site and open
index.html. Desktop Chrome is the tested browser.

For full CPU speed the server must send these headers with every file:
${Object.entries(HEADERS).map(([key, value]) => `  ${key}: ${value}`).join('\n')}
Without them the app still works, but CPU generation uses one thread.
_headers sets them on Netlify and Cloudflare Pages. Other hosts need their own
configuration. Largest file: mixed.js, about 63 MB; check your host's limit.
`);
fs.writeFileSync(path.join(partial, 'manifest.json'), JSON.stringify({ version: '8.0', files: manifest }, null, 2) + '\n');
fs.rmSync(OUT, { recursive: true, force: true });
fs.renameSync(partial, OUT);
console.log(JSON.stringify({ output: OUT, files: manifest.length, megabytes: Math.round(manifest.reduce((sum, file) => sum + file.bytes, 0) / 1e6) }));
