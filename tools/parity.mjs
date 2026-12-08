import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

import ort from 'onnxruntime-node';

import { OrtRunner } from '../js/runtime/runner.js';
import { Rectifier } from '../js/pipeline/rectifier.js';

const { values } = parseArgs({
  options: {
    reference: { type: 'string' },
    models: { type: 'string', default: '../imgrectifier/src/imgrectifier/models' },
    ep: { type: 'string', default: 'cpu' },
  },
});

async function readFloats(path) {
  const buffer = await readFile(path);
  return new Float32Array(buffer.buffer, buffer.byteOffset, buffer.byteLength / 4);
}

function flowError(first, second, width, height) {
  const plane = first.length / 2;
  let sum = 0;
  let worst = 0;
  for (let index = 0; index < plane; index += 1) {
    const distance = Math.hypot((first[index] - second[index]) * width, (first[plane + index] - second[plane + index]) * height);
    sum += distance;
    worst = Math.max(worst, distance);
  }
  return { mean: sum / plane, max: worst };
}

function pixelError(first, second) {
  let sum = 0;
  for (let index = 0; index < first.length; index += 1) sum += Math.abs(first[index] - second[index]);
  return sum / first.length;
}

const config = JSON.parse(await readFile(join(values.models, 'pipeline.json'), 'utf8'));
const runner = new OrtRunner(ort, config, (name, file) => ort.InferenceSession.create(join(values.models, file), {
  executionProviders: [values.ep],
}));
const rectifier = new Rectifier(runner, config);
const cases = JSON.parse(await readFile(join(values.reference, 'cases.json'), 'utf8'));
let failures = 0;
for (const reference of cases) {
  const base = join(values.reference, reference.name);
  const image = { width: reference.width, height: reference.height, data: new Uint8Array(await readFile(`${base}.rgb`)) };
  const pythonGeometry = await readFloats(`${base}.geometry.f32`);
  const pythonRefined = await readFloats(`${base}.refined.f32`);
  const pythonResult = new Uint8Array(await readFile(`${base}.result.rgb`));
  const started = performance.now();
  const geometry = await rectifier.geometry.estimate(image);
  const geometryTime = performance.now() - started;
  const refinedFromPython = await rectifier.refiner.refine(image, { channels: 2, height: 448, width: 448, data: pythonGeometry });
  const result = await rectifier.rectify(image);
  const sameShape = result.image.width === reference.result_width && result.image.height === reference.result_height;
  const report = {
    case: reference.name,
    model: `${geometry.info.model}/${reference.geometry.model}`,
    elongated: `${geometry.info.elongated}/${reference.geometry.elongated}`,
    aspect: `${geometry.aspect.toFixed(4)}/${reference.aspect.toFixed(4)}`,
    geometryPx: flowError(geometry.flow.data, pythonGeometry, image.width, image.height),
    refineOnlyPx: flowError(refinedFromPython.data, pythonRefined, image.width, image.height),
    finalPx: flowError(result.flow.data, pythonRefined, image.width, image.height),
    orientation: `${result.turns}/${reference.orientation}`,
    size: `${result.image.width}x${result.image.height}/${reference.result_width}x${reference.result_height}`,
    pixelMAE: sameShape ? Number(pixelError(result.image.data, pythonResult).toFixed(3)) : null,
    seconds: Number(((performance.now() - started) / 1000).toFixed(2)),
    geometrySeconds: Number((geometryTime / 1000).toFixed(2)),
  };
  for (const key of ['geometryPx', 'refineOnlyPx', 'finalPx']) {
    report[key] = `${report[key].mean.toFixed(3)} (max ${report[key].max.toFixed(2)})`;
  }
  const ok = geometry.info.model === reference.geometry.model && result.turns === reference.orientation && sameShape;
  if (!ok) failures += 1;
  console.log(JSON.stringify(report));
}
await runner.release();
process.exitCode = failures ? 1 : 0;
