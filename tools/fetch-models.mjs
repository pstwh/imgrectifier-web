import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

import { MODELS_RELEASE, MODELS_REPOSITORY } from '../js/config.js';

const { values } = parseArgs({
  options: {
    out: { type: 'string', default: 'models' },
    release: { type: 'string', default: MODELS_RELEASE },
  },
});

const folder = resolve(values.out);
const settingsUrl = `https://raw.githubusercontent.com/${MODELS_REPOSITORY}/${values.release}/src/imgrectifier/models`;
const filesUrl = `https://github.com/${MODELS_REPOSITORY}/releases/download/${values.release}`;

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return Buffer.from(await response.arrayBuffer());
}

function sha256(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

async function existing(path) {
  try {
    return await readFile(path);
  } catch {
    return null;
  }
}

await mkdir(folder, { recursive: true });
const manifestBytes = await download(`${settingsUrl}/manifest.json`);
const manifest = JSON.parse(manifestBytes.toString('utf8'));
await writeFile(join(folder, 'manifest.json'), manifestBytes);
await writeFile(join(folder, 'pipeline.json'), await download(`${settingsUrl}/pipeline.json`));
for (const [name, entry] of Object.entries(manifest.files)) {
  const path = join(folder, name);
  const current = await existing(path);
  if (current && current.length === entry.bytes && sha256(current) === entry.sha256) continue;
  const bytes = await download(`${filesUrl}/${name}`);
  if (bytes.length !== entry.bytes || sha256(bytes) !== entry.sha256) throw new Error(`${name}: does not match the manifest`);
  await writeFile(path, bytes);
  console.log(`${name} ${(bytes.length / 1e6).toFixed(1)} MB`);
}
console.log(`models ${manifest.version} from ${values.release} in ${folder}`);
