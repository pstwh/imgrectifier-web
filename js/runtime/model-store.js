const CACHE_PREFIX = 'imgrectifier-models-';

function toHex(buffer) {
  return Array.from(new Uint8Array(buffer), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

export class ModelStore {
  constructor(baseUrl, onProgress = () => {}) {
    this.baseUrl = baseUrl;
    this.onProgress = onProgress;
    this.pending = new Map();
    this.cache = null;
    this.files = {};
    this.version = null;
  }

  async open() {
    const response = await fetch(`${this.baseUrl}manifest.json`, { cache: 'no-cache' });
    if (!response.ok) throw new Error(`Could not read the model manifest (HTTP ${response.status}) from ${this.baseUrl}`);
    const manifest = await response.json();
    this.files = manifest.files;
    this.version = manifest.version;
    if (globalThis.caches) {
      const name = `${CACHE_PREFIX}${manifest.version}`;
      const stale = (await caches.keys()).filter((key) => key.startsWith(CACHE_PREFIX) && key !== name);
      await Promise.all(stale.map((key) => caches.delete(key)));
      this.cache = await caches.open(name);
    }
    return manifest;
  }

  async json(file) {
    const response = await fetch(`${this.baseUrl}${file}`, { cache: 'no-cache' });
    if (!response.ok) throw new Error(`Could not read ${file} (HTTP ${response.status})`);
    return response.json();
  }

  bytes(files) {
    return files.reduce((total, file) => total + (this.files[file]?.bytes ?? 0), 0);
  }

  async cached(file) {
    if (!this.cache) return false;
    return Boolean(await this.cache.match(`${this.baseUrl}${file}`));
  }

  load(file) {
    if (!this.pending.has(file)) {
      const loading = this.fetchModel(file);
      loading.catch(() => this.pending.delete(file));
      this.pending.set(file, loading);
    }
    return this.pending.get(file);
  }

  async fetchModel(file) {
    const url = `${this.baseUrl}${file}`;
    const expected = this.files[file];
    if (!expected) throw new Error(`${file} is not listed in the model manifest`);
    const hit = this.cache && await this.cache.match(url);
    if (hit) {
      const buffer = await hit.arrayBuffer();
      this.onProgress({ file, loaded: expected.bytes, total: expected.bytes, cached: true });
      return new Uint8Array(buffer);
    }
    const response = await fetch(url);
    if (!response.ok || !response.body) throw new Error(`Could not download ${file} (HTTP ${response.status})`);
    const data = new Uint8Array(expected.bytes);
    const reader = response.body.getReader();
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (loaded + value.length > data.length) throw new Error(`${file} is larger than the manifest says`);
      data.set(value, loaded);
      loaded += value.length;
      this.onProgress({ file, loaded, total: expected.bytes, cached: false });
    }
    if (loaded !== expected.bytes) throw new Error(`${file} arrived incomplete (${loaded} of ${expected.bytes} bytes)`);
    if (globalThis.crypto?.subtle) {
      const digest = toHex(await crypto.subtle.digest('SHA-256', data));
      if (digest !== expected.sha256) throw new Error(`${file} failed its sha256 check`);
    }
    if (this.cache) await this.cache.put(url, new Response(data, { headers: { 'Content-Type': 'application/octet-stream' } }));
    return data;
  }
}
