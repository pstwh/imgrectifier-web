export class EngineClient extends EventTarget {
  constructor({ engine, modelsUrls }) {
    super();
    this.jobs = new Map();
    this.nextId = 1;
    this.worker = new Worker(new URL('../worker/rectify.worker.js', import.meta.url), { type: 'module' });
    this.worker.addEventListener('message', ({ data }) => this.receive(data));
    this.worker.addEventListener('error', (event) => {
      this.emit('fatal', { message: event.message || 'The rectifier worker could not start.' });
    });
    this.worker.postMessage({ type: 'init', engine, modelsUrls });
  }

  emit(type, detail) {
    this.dispatchEvent(new CustomEvent(type, { detail }));
  }

  receive(message) {
    const job = this.jobs.get(message.id);
    if (message.type === 'stage') {
      job?.onStage(message.stage);
    } else if (message.type === 'result') {
      this.jobs.delete(message.id);
      job?.resolve({
        width: message.width,
        height: message.height,
        rgba: new Uint8ClampedArray(message.rgba),
        flow: { width: message.flow.width, height: message.flow.height, data: new Float32Array(message.flow.data) },
        info: message.info,
      });
    } else if (message.type === 'error') {
      this.jobs.delete(message.id);
      job?.reject(new Error(message.message));
    } else {
      if (message.type === 'fatal') this.failAll(new Error(message.message));
      this.emit(message.type, message);
    }
  }

  failAll(error) {
    for (const job of this.jobs.values()) job.reject(error);
    this.jobs.clear();
  }

  rectify(photo, options, onStage = () => {}) {
    const id = this.nextId;
    this.nextId += 1;
    const rgba = photo.rgba.slice().buffer;
    return new Promise((resolve, reject) => {
      this.jobs.set(id, { resolve, reject, onStage });
      this.worker.postMessage({ type: 'rectify', id, key: photo.url, width: photo.width, height: photo.height, rgba, options }, [rgba]);
    });
  }

  terminate() {
    this.failAll(new Error('The engine was restarted.'));
    this.worker.terminate();
  }
}
