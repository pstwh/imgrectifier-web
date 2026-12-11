import { GeometryEstimator, estimateAspectFromFlow, outputShape, roundCorners } from './geometry.js';
import { resizeRgb, rotateImage, unwarpBytes } from './image.js';
import { predictOrientation } from './orientation.js';
import { MeshRefiner } from './refine.js';

export class Rectifier {
  constructor(runner, config) {
    this.runner = runner;
    this.config = config;
    this.geometry = new GeometryEstimator(runner, config);
    this.refiner = new MeshRefiner(runner, config);
    this.cache = new WeakMap();
  }

  cacheFor(image) {
    if (!this.cache.has(image)) {
      const size = this.config.refine_photo ?? 960;
      const photo = resizeRgb(image, size, size, Math.max(image.width, image.height) > size);
      this.cache.set(image, { photo, geometry: new Map(), refined: new Map(), orient: new Map() });
    }
    return this.cache.get(image);
  }

  orientationPreview(image, flow, aspect, flatGuard) {
    const previewDim = this.config.orientation_preview_size ?? 640;
    if (flatGuard) {
      if (Math.max(image.width, image.height) <= previewDim) return image;
      const scale = previewDim / Math.max(image.width, image.height);
      return resizeRgb(image, Math.max(1, Math.round(image.height * scale)), Math.max(1, Math.round(image.width * scale)), true);
    }
    const [prevH, prevW] = outputShape(aspect, previewDim);
    return unwarpBytes(image, flow, prevH, prevW, 255).image;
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
    const cache = this.cacheFor(image);
    const geomKey = fast ? 'fast' : 'best';
    if (!cache.geometry.has(geomKey)) {
      cache.geometry.set(geomKey, await this.geometry.estimate(image, {
        photo: cache.photo,
        allowZoom: !fast,
        onStage,
      }));
    }
    const baseGeometry = cache.geometry.get(geomKey);
    let { flow, aspect } = baseGeometry;
    let flatGuard = Boolean(baseGeometry.info.flat_guard);
    const useRefine = refine && this.refiner.available && !flatGuard;
    const refineKey = `${geomKey}:${useRefine ? (fast ? 'lite' : 'full') : 'none'}`;
    if (useRefine) {
      if (!cache.refined.has(refineKey)) {
        const refinedResult = await this.refiner.refine(image, flow, {
          photo: cache.photo,
          iterations: fast ? 2 : null,
          usePhysics: !fast,
          onStage,
        });
        cache.refined.set(refineKey, refinedResult);
      }
      const refinedResult = cache.refined.get(refineKey);
      flow = refinedResult.flow;
      flatGuard = refinedResult.guarded;
      aspect = flatGuard
        ? image.height / Math.max(image.width, 1)
        : estimateAspectFromFlow(flow, image.width, image.height, this.config.focal_scale ?? 0.8);
    }

    onStage('unwarp');
    const [outH, outW] = outputShape(aspect, outputSize);
    const flat = flatGuard
      ? resizeRgb(image, outH, outW, Math.max(image.width, image.height) > Math.max(outH, outW))
      : unwarpBytes(image, flow, outH, outW, 255).image;

    let turns = 0;
    let confidence = 1;
    if (orientation && this.runner.has('orientation')) {
      onStage('orient');
      if (!cache.orient.has(refineKey)) {
        const preview = this.orientationPreview(image, flow, aspect, flatGuard);
        cache.orient.set(refineKey, await predictOrientation(this.runner, preview, {
          minConfidence: this.config.orientation_confidence ?? 0,
          flipConfidence: this.config.orientation_flip_confidence,
          fastConfidence: this.config.orientation_fast_confidence ?? 0.985,
        }));
      }
      ({ turns, confidence } = cache.orient.get(refineKey));
    }

    const result = rotateImage(flat, turns);
    stages[stageName] = Math.round(performance.now() - stageStarted);
    const models = this.runner.takeTimings?.() ?? {};
    return {
      image: result,
      flow,
      turns,
      info: {
        ...baseGeometry.info,
        aspect: Number(aspect.toFixed(3)),
        refined: useRefine,
        flat_guard: flatGuard,
        fast,
        corners: roundCorners(flow),
        orientation: turns,
        orientationConfidence: Number(confidence.toFixed(3)),
        milliseconds: Math.round(performance.now() - started),
        timings: { stages, models },
      },
    };
  }
}
