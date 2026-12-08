import { GeometryEstimator, outputShape } from './geometry.js';
import { MeshRefiner } from './refine.js';
import { decide, orientationInputs } from './orientation.js';
import { rotateImage, unwarp } from './image.js';

function toBytes(image) {
  const data = new Uint8Array(image.data.length);
  for (let index = 0; index < data.length; index += 1) data[index] = Math.trunc(Math.min(Math.max(image.data[index], 0), 1) * 255);
  return { width: image.width, height: image.height, data };
}

export class Rectifier {
  constructor(runner, config) {
    this.runner = runner;
    this.config = config;
    this.geometry = new GeometryEstimator(runner, config);
    this.fastGeometry = new GeometryEstimator(runner, { ...config, tta: false });
    this.cache = new WeakMap();
    this.refiner = new MeshRefiner(runner, config);
  }

  cacheFor(image) {
    if (!this.cache.has(image)) this.cache.set(image, { geometry: new Map(), refined: new Map() });
    return this.cache.get(image);
  }

  async rectify(image, {
    outputSize = this.config.output_size ?? 1280, refine = true, orientation = true, fast = false, onStage = () => {},
  } = {}) {
    const started = performance.now();
    const stages = {};
    let stageName = 'start';
    let stageStarted = started;
    const report = onStage;
    onStage = (next) => {
      const now = performance.now();
      stages[stageName] = Math.round(now - stageStarted);
      stageName = next;
      stageStarted = now;
      report(next);
    };
    this.runner.takeTimings?.();
    const refined = refine && this.refiner.available;
    const cache = this.cacheFor(image);
    const geometryKey = fast ? 'fast' : 'best';
    if (!cache.geometry.has(geometryKey)) {
      const estimator = fast ? this.fastGeometry : this.geometry;
      cache.geometry.set(geometryKey, await estimator.estimate(image, onStage, () => refined && this.refiner.prepare(image)));
    }
    const geometry = cache.geometry.get(geometryKey);
    let { flow } = geometry;
    if (refined) {
      onStage('refine');
      if (!cache.refined.has(geometryKey)) cache.refined.set(geometryKey, await this.refiner.refine(image, flow));
      flow = cache.refined.get(geometryKey);
    }
    onStage('unwarp');
    const [outH, outW] = outputShape(geometry.aspect, outputSize);
    const { image: flat } = unwarp(image, flow, outH, outW);
    let turns = 0;
    let confidence = 1;
    if (orientation && this.runner.has('orientation')) {
      onStage('orient');
      const logits = await this.runner.classify('orientation', orientationInputs(flat));
      ({ turns, confidence } = decide(logits, this.config.orientation_confidence ?? 0, this.config.orientation_flip_confidence));
    }
    const result = rotateImage(toBytes(flat), turns);
    stages[stageName] = Math.round(performance.now() - stageStarted);
    const models = this.runner.takeTimings?.() ?? {};
    return {
      image: result,
      flow,
      turns,
      info: {
        ...geometry.info,
        refined,
        fast,
        orientation: turns,
        orientationConfidence: Number(confidence.toFixed(3)),
        milliseconds: Math.round(performance.now() - started),
        timings: { stages, models },
      },
    };
  }
}
