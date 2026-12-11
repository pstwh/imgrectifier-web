import { modelFiles } from '../pipeline/models.js';

const INPUT_SIZE = 448;

function stack(inputs, channels, size = INPUT_SIZE) {
  const plane = channels * size * size;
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
  constructor(config, { batch = 1, device = 'wasm' } = {}) {
    this.files = modelFiles(config);
    this.batch = batch;
    this.device = device;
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

  async stage1(input, size = INPUT_SIZE) {
    const outputs = await this.timed('stage1', () => this.execute('stage1', {
      image: { data: input, dims: [1, 3, size, size] },
    }));
    return outputs.mesh.data;
  }

  async classify(name, inputs, size = INPUT_SIZE) {
    const groups = chunks(inputs, this.batch);
    const outputs = await Promise.all(groups.map((group) => this.timed(name, () => this.execute(name, {
      image: { data: stack(group, 3, size), dims: [group.length, 3, size, size] },
    }))));
    const rows = [];
    groups.forEach((group, groupIndex) => {
      const logits = Object.values(outputs[groupIndex])[0];
      const classes = logits.dims[1];
      group.forEach((_, index) => rows.push(Array.from(logits.data.subarray(index * classes, (index + 1) * classes))));
    });
    return rows;
  }

  async refine(name, rectified, flow, viewSize = 512) {
    const outputs = await this.timed(name, () => this.execute(name, {
      rectified: { data: rectified, dims: [1, 3, viewSize, viewSize] },
      flow: { data: flow, dims: [1, 2, viewSize, viewSize] },
    }));
    const [, channels, height, width] = outputs.residual.dims;
    return { channels, height, width, data: outputs.residual.data };
  }

  async physnet(rectified, flow, viewSize = 448) {
    const outputs = await this.timed('physnet', () => this.execute('physnet', {
      rectified: { data: rectified, dims: [1, 3, viewSize, viewSize] },
      flow: { data: flow, dims: [1, 2, viewSize, viewSize] },
    }));
    return {
      orient: { data: outputs.orient.data, height: outputs.orient.dims[2], width: outputs.orient.dims[3] },
      orientV: { data: outputs.orient_v.data, height: outputs.orient_v.dims[2], width: outputs.orient_v.dims[3] },
      orientConf: { data: outputs.orient_conf.data, height: outputs.orient_conf.dims[2], width: outputs.orient_conf.dims[3] },
      logStretch: { data: outputs.log_stretch.data, height: outputs.log_stretch.dims[2], width: outputs.log_stretch.dims[3] },
      crease: { data: outputs.crease.data, height: outputs.crease.dims[2], width: outputs.crease.dims[3] },
      paperProb: { data: outputs.paper_prob.data, height: outputs.paper_prob.dims[2], width: outputs.paper_prob.dims[3] },
      occProb: { data: outputs.occ_prob.data, height: outputs.occ_prob.dims[2], width: outputs.occ_prob.dims[3] },
    };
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
        const raw = tensor.getData ? await tensor.getData() : tensor.data;
        result[key] = { data: Float32Array.from(raw), dims: tensor.dims };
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
