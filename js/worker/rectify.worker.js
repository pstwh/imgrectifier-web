import { ORT_BASE_URL } from '../config.js';
import { fromRGBA, toRGBA } from '../pipeline/image.js';
import { ESSENTIAL_MODELS, modelFiles } from '../pipeline/models.js';
import { Rectifier } from '../pipeline/rectifier.js';
import { ModelStore } from '../runtime/model-store.js';
import { OrtRunner } from '../runtime/runner.js';

let ready = null;
let queue = Promise.resolve();
let lastPhoto = null;

function post(message, transfer = []) {
  self.postMessage(message, transfer);
}

async function webgpuAvailable() {
  if (!navigator.gpu) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    return Boolean(adapter) && !adapter.info?.isFallbackAdapter;
  } catch {
    return false;
  }
}

function sessionOptions(backend) {
  return { executionProviders: [backend], graphOptimizationLevel: 'all' };
}

function wasmThreads() {
  if (!self.crossOriginIsolated) return 1;
  return Math.max(1, Math.min(16, navigator.hardwareConcurrency || 4));
}

async function wasmRunner(config, store) {
  const ort = await import(`${ORT_BASE_URL}ort.wasm.min.mjs`);
  const threads = wasmThreads();
  ort.env.wasm.wasmPaths = ORT_BASE_URL;
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = 'error';
  const runner = new OrtRunner(
    ort,
    config,
    async (name, file) => ort.InferenceSession.create(await store.load(file), sessionOptions('wasm')),
    { batch: 1, device: 'wasm' },
  );
  return { runner, threads };
}

async function webgpuRunner(config, store, onFallback) {
  const ort = await import(`${ORT_BASE_URL}ort.webgpu.min.mjs`);
  const threads = wasmThreads();
  ort.env.wasm.wasmPaths = ORT_BASE_URL;
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = 'error';
  const runner = new OrtRunner(
    ort,
    config,
    async (name, file) => {
      const bytes = await store.load(file);
      try {
        return await ort.InferenceSession.create(bytes, sessionOptions('webgpu'));
      } catch {
        onFallback();
        return ort.InferenceSession.create(bytes, sessionOptions('wasm'));
      }
    },
    { batch: 5, device: 'webgpu' },
  );
  return { runner, threads };
}

async function openStore(urls, onProgress) {
  const failures = [];
  for (const url of urls) {
    const store = new ModelStore(url, onProgress);
    try {
      return { store, manifest: await store.open() };
    } catch (error) {
      failures.push(error.message);
    }
  }
  throw new Error(`The models were not found. ${failures.join(' ')} Run "npm run models" in the project folder to download them.`);
}

async function setup({ engine, modelsUrls }) {
  const backend = engine === 'wasm' || !(await webgpuAvailable()) ? 'wasm' : 'webgpu';
  if (engine === 'webgpu' && backend !== 'webgpu') post({ type: 'notice', message: 'WebGPU is not available here, running on WebAssembly.' });
  const progress = new Map();
  let expected = 0;
  let store = null;
  const reportProgress = ({ file, loaded, cached }) => {
    progress.set(file, loaded);
    const total = Math.max(expected, store.bytes([...progress.keys()]));
    const done = [...progress.values()].reduce((sum, value) => sum + value, 0);
    post({ type: 'download', file, loaded: done, total, cached });
  };
  const opened = await openStore(modelsUrls, reportProgress);
  store = opened.store;
  const { manifest } = opened;
  const config = await store.json('pipeline.json');
  const files = modelFiles(config);
  const { runner, threads } = backend === 'webgpu'
    ? await webgpuRunner(config, store, () => post({ type: 'notice', message: 'WebGPU could not run one of the models, it runs on WebAssembly.' }))
    : await wasmRunner(config, store);
  const essentials = ESSENTIAL_MODELS.filter((name) => name in files);
  expected = store.bytes(essentials.map((name) => files[name]));
  const cached = (await Promise.all(essentials.map((name) => store.cached(files[name])))).every(Boolean);
  post({ type: 'models', version: manifest.version, bytes: expected, cached });
  for (const name of essentials) await runner.session(name);
  post({ type: 'engine', engine: backend, workers: 1, threads });
  return { runner, rectifier: new Rectifier(runner, config) };
}

function photoFor(key, rgba, width, height) {
  if (lastPhoto?.key !== key) lastPhoto = { key, image: fromRGBA(new Uint8ClampedArray(rgba), width, height) };
  return lastPhoto.image;
}

async function rectify({ id, key, width, height, rgba, options }) {
  const { rectifier } = await ready;
  const image = photoFor(key, rgba, width, height);
  const result = await rectifier.rectify(image, {
    outputSize: options.outputSize,
    refine: options.refine,
    orientation: options.orientation,
    fast: options.fast,
    onStage: (stage) => post({ type: 'stage', id, stage }),
  });
  const output = toRGBA(result.image);
  const flow = result.flow.data.slice();
  post({
    type: 'result',
    id,
    width: result.image.width,
    height: result.image.height,
    rgba: output.buffer,
    flow: { width: result.flow.width, height: result.flow.height, data: flow.buffer },
    info: result.info,
  }, [output.buffer, flow.buffer]);
}

self.addEventListener('message', ({ data }) => {
  if (data.type === 'init') {
    ready = setup(data);
    ready.then(() => post({ type: 'ready' }), (error) => post({ type: 'fatal', message: error.message }));
    return;
  }
  if (data.type === 'rectify') {
    queue = queue.then(() => rectify(data)).catch((error) => post({ type: 'error', id: data.id, message: error.message }));
  }
});
