import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, normalize, resolve } from 'node:path';
import { parseArgs } from 'node:util';

const { values } = parseArgs({
  options: {
    port: { type: 'string', default: '8080' },
    models: { type: 'string', default: '../imgrectifier/src/imgrectifier/models' },
  },
});

const ROOT = resolve(new URL('..', import.meta.url).pathname);
const MODELS = resolve(values.models);
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
  '.onnx': 'application/octet-stream',
  '.txt': 'text/plain; charset=utf-8',
};

function locate(pathname) {
  if (pathname.startsWith('/models/')) return join(MODELS, normalize(pathname.slice('/models/'.length)).replace(/^(\.\.[/\\])+/, ''));
  const relative = normalize(decodeURIComponent(pathname)).replace(/^(\.\.[/\\])+/, '');
  return join(ROOT, relative.endsWith('/') ? `${relative}index.html` : relative);
}

createServer(async (request, response) => {
  const { pathname } = new URL(request.url, 'http://localhost');
  const path = locate(pathname);
  if (!path.startsWith(ROOT) && !path.startsWith(MODELS)) {
    response.writeHead(403).end();
    return;
  }
  try {
    const info = await stat(path);
    if (!info.isFile()) throw new Error('not a file');
    response.writeHead(200, {
      'Content-Type': TYPES[extname(path)] ?? 'application/octet-stream',
      'Content-Length': info.size,
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cache-Control': 'no-cache',
    });
    createReadStream(path).pipe(response);
  } catch {
    response.writeHead(404, { 'Content-Type': 'text/plain' }).end('Not found');
  }
}).listen(Number(values.port), () => {
  console.log(`http://localhost:${values.port}/`);
});
