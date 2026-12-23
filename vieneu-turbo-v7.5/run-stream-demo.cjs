'use strict';

// Serves the complete overlaid V7.5 build with stream-demo.html as the entry page.
// Usage: node vieneu-turbo-v7.5/run-stream-demo.cjs [port]
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { exec } = require('node:child_process');

const ROOT = path.resolve(__dirname, '..');
const PORT = Number(process.argv[2] || 8790);

const LAYERS = [
  'Turbo-B-GPU-V6.1',
  'vieneu-turbo-v6.2',
  'vieneu-turbo-v6.3',
  'vieneu-turbo-v6.4',
  'vieneu-turbo-v6.9',
  'vieneu-turbo-v7.0',
  'vieneu-turbo-v7.1',
  'vieneu-turbo-v7.2',
  'vieneu-turbo-v7.3',
  'vieneu-turbo-v7.5',
];

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.bin': 'application/octet-stream',
  '.css': 'text/css; charset=utf-8',
};

function resolveLayeredFile(relPath) {
  for (let i = LAYERS.length - 1; i >= 0; i--) {
    const candidate = path.join(ROOT, LAYERS[i], relPath);
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      return candidate;
    }
  }
  return null;
}

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  const rel = urlPath === '/' ? 'stream-demo.html' : decodeURIComponent(urlPath).replace(/^\/+/, '');
  const full = resolveLayeredFile(rel);
  if (!full) {
    res.writeHead(404);
    res.end('Not found: ' + rel);
    return;
  }
  const ext = path.extname(full).toLowerCase();
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  fs.createReadStream(full).pipe(res);
});

server.listen(PORT, '127.0.0.1', () => {
  const url = `http://127.0.0.1:${PORT}/`;
  console.log(`VieNeu V7.5 Streaming Demo running at ${url}`);
  if (process.platform === 'win32') {
    exec(`start "" "${url}"`);
  }
});
