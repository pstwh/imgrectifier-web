import { modelFiles } from '../pipeline/models.js';

const INPUT_SIZE = 448;

function stack(inputs, channels) {
  const plane = channels * INPUT_SIZE * INPUT_SIZE;
  const batch = new Float32Array(inputs.length * plane);
  inputs.forEach((input, index) => batch.set(input, index * plane));
  return batch;
}

function chunks(items, size) {
  const groups = [];
  for (let first = 0; first < items.length; first += size) groups.push(items.slice(first, first + size));
  return groups;
}

class Runner {
  constructor(config, { batch = 1 } = {}) {
    this.files = modelFiles(config);
    this.batch = batch;
    this.timings = {};
    this.inFlight = 0;
    this.waitStarted = 0;
    this.waiting = 0;
  }

  names() {
    return Object.keys(this.files);
  }

  has(name) {
    return name in this.files;
  }

  async timed(name, work) {
    const started = performance.now();
    if (this.inFlight === 0) this.waitStarted = started;
    this.inFlight += 1;
    try {
      return await work();
    } finally {
      const finished = performance.now();
      this.inFlight -= 1;
      if (this.inFlight === 0) this.waiting += finished - this.waitStarted;
      this.timings[name] = (this.timings[name] ?? 0) + finished - started;
    }
  }

  takeTimings() {
    const timings = Object.fromEntries(Object.entries(this.timings).map(([name, value]) => [name, Math.round(value)]));
    timings.modelsWall = Math.round(this.waiting);
    this.timings = {};
    this.waiting = 0;
    return timings;
  }

  async images(name, inputs) {
    const groups = chunks(inputs, this.batch);
    const outputs = await Promise.all(groups.map((group) => this.timed(name, () => this.execute(name, {
      image: { data: stack(group, 3), dims: [group.length, 3, INPUT_SIZE, INPUT_SIZE] },
    }))));
    return groups.map((group, index) => ({ group, outputs: outputs[index] }));
  }

  async mesh(name, inputs) {
    const results = [];
    for (const { group, outputs } of await this.images(name, inputs)) {
      const meshes = outputs.mesh?.data;
      const stride = meshes ? meshes.length / group.length : 0;
      group.forEach((_, index) => results.push({
        aspect: outputs.aspect.data[index],
        mesh: meshes ? meshes.slice(index * stride, (index + 1) * stride) : null,
      }));
    }
    return results;
  }

  async classify(name, inputs) {
    const rows = [];
    for (const { group, outputs } of await this.images(name, inputs)) {
      const logits = Object.values(outputs)[0];
      const classes = logits.dims[1];
      group.forEach((_, index) => rows.push(Array.from(logits.data.subarray(index * classes, (index + 1) * classes))));
    }
    return rows;
  }

  async refine(name, rectified, flow) {
    const outputs = await this.timed(name, () => this.execute(name, {
      rectified: { data: rectified, dims: [1, 3, INPUT_SIZE, INPUT_SIZE] },
      flow: { data: flow, dims: [1, 2, INPUT_SIZE, INPUT_SIZE] },
    }));
    const [, channels, height, width] = outputs.residual.dims;
    return { channels, height, width, data: outputs.residual.data };
  }
}

export class OrtRunner extends Runner {
  constructor(ort, config, openSession, options) {
    super(config, options);
    this.ort = ort;
    this.openSession = openSession;
    this.sessions = new Map();
    this.queue = Promise.resolve();
  }

  session(name) {
    if (!this.sessions.has(name)) {
      const pending = this.openSession(name, this.files[name]);
      pending.catch(() => this.sessions.delete(name));
      this.sessions.set(name, pending);
    }
    return this.sessions.get(name);
  }

  execute(name, feeds) {
    const work = this.queue.then(async () => {
      const session = await this.session(name);
      const tensors = Object.fromEntries(Object.entries(feeds).map(([key, { data, dims }]) => [key, new this.ort.Tensor('float32', data, dims)]));
      const outputs = await session.run(tensors);
      const result = {};
      for (const [key, tensor] of Object.entries(outputs)) {
        result[key] = { data: Float32Array.from(tensor.data), dims: tensor.dims };
        tensor.dispose?.();
      }
      Object.values(tensors).forEach((tensor) => tensor.dispose?.());
      return result;
    });
    this.queue = work.catch(() => {});
    return work;
  }

  async release() {
    const sessions = await Promise.allSettled(this.sessions.values());
    this.sessions.clear();
    await Promise.all(sessions.filter(({ status }) => status === 'fulfilled').map(({ value }) => value.release?.()));
  }
}

class PoolWorker {
  constructor(url) {
    this.worker = new Worker(url, { type: 'module' });
    this.pending = new Map();
    this.nextId = 1;
    this.busy = 0;
    this.models = new Map();
    this.worker.addEventListener('message', ({ data }) => {
      const job = this.pending.get(data.id);
      this.pending.delete(data.id);
      if (data.error) job.reject(new Error(data.error));
      else job.resolve(data.outputs);
    });
    this.worker.addEventListener('error', (event) => {
      event.preventDefault();
      const error = new Error(event.message || 'An inference worker stopped.');
      for (const job of this.pending.values()) job.reject(error);
      this.pending.clear();
    });
  }

  call(message, transfer = []) {
    const id = this.nextId;
    this.nextId += 1;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id }, transfer);
    });
  }

  load(name, bytes) {
    if (!this.models.has(name)) {
      const loading = bytes.then((data) => this.call({ type: 'load', name, bytes: data.slice().buffer }));
      loading.catch(() => this.models.delete(name));
      this.models.set(name, loading);
    }
    return this.models.get(name);
  }

  async run(name, feeds) {
    this.busy += 1;
    try {
      const transfer = [];
      const copies = Object.fromEntries(Object.entries(feeds).map(([key, { data, dims }]) => {
        const copy = data.slice();
        transfer.push(copy.buffer);
        return [key, { data: copy, dims }];
      }));
      return await this.call({ type: 'run', name, feeds: copies }, transfer);
    } finally {
      this.busy -= 1;
    }
  }
}

export class PoolRunner extends Runner {
  constructor(config, loadBytes, { workers, threads }) {
    super(config, { batch: 1 });
    this.loadBytes = loadBytes;
    this.bytes = new Map();
    this.warm = new Map();
    const url = new URL('../worker/inference.worker.js', import.meta.url);
    this.pool = Array.from({ length: workers }, () => new PoolWorker(url));
    this.ready = Promise.all(this.pool.map((worker) => worker.call({ type: 'init', threads })));
  }

  modelBytes(name) {
    if (!this.bytes.has(name)) this.bytes.set(name, this.loadBytes(name, this.files[name]));
    return this.bytes.get(name);
  }

  warmupFeeds(name) {
    const plane = INPUT_SIZE * INPUT_SIZE;
    if (name.startsWith('refiner')) {
      return {
        rectified: { data: new Float32Array(3 * plane), dims: [1, 3, INPUT_SIZE, INPUT_SIZE] },
        flow: { data: new Float32Array(2 * plane), dims: [1, 2, INPUT_SIZE, INPUT_SIZE] },
      };
    }
    return { image: { data: new Float32Array(3 * plane), dims: [1, 3, INPUT_SIZE, INPUT_SIZE] } };
  }

  session(name) {
    if (!this.warm.has(name)) {
      const warming = this.ready.then(() => Promise.all(this.pool.map(async (worker) => {
        await worker.load(name, this.modelBytes(name));
        await worker.run(name, this.warmupFeeds(name));
      }))).then(() => {
        this.bytes.delete(name);
      });
      warming.catch(() => this.warm.delete(name));
      this.warm.set(name, warming);
    }
    return this.warm.get(name);
  }

  async execute(name, feeds) {
    await this.session(name);
    const worker = this.pool.reduce((best, candidate) => (candidate.busy < best.busy ? candidate : best));
    return worker.run(name, feeds);
  }

  async release() {
    this.pool.forEach(({ worker }) => worker.terminate());
  }
}
