import { ORT_BASE_URL } from '../config.js';

const sessions = new Map();
let ort = null;

async function setup(threads) {
  ort = await import(`${ORT_BASE_URL}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = ORT_BASE_URL;
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = 'error';
}

async function load(name, bytes) {
  const session = await ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  sessions.set(name, session);
}

async function run(name, feeds) {
  const session = sessions.get(name);
  if (!session) throw new Error(`${name} is not loaded in this worker`);
  const tensors = Object.fromEntries(Object.entries(feeds).map(([key, { data, dims }]) => [key, new ort.Tensor('float32', data, dims)]));
  const outputs = await session.run(tensors);
  const result = {};
  const transfer = [];
  for (const [key, tensor] of Object.entries(outputs)) {
    const data = Float32Array.from(tensor.data);
    result[key] = { data, dims: tensor.dims };
    transfer.push(data.buffer);
    tensor.dispose?.();
  }
  return { result, transfer };
}

self.addEventListener('message', async ({ data }) => {
  try {
    if (data.type === 'init') {
      await setup(data.threads);
      self.postMessage({ id: data.id });
    } else if (data.type === 'load') {
      await load(data.name, data.bytes);
      self.postMessage({ id: data.id });
    } else if (data.type === 'run') {
      const { result, transfer } = await run(data.name, data.feeds);
      self.postMessage({ id: data.id, outputs: result }, transfer);
    }
  } catch (error) {
    self.postMessage({ id: data.id, error: error.message });
  }
});
