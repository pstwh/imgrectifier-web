import { modelInput } from './image.js';

export function orientationWindows(height, width) {
  const windows = [[0, 0, height, width]];
  const cropH = Math.trunc(height * 0.6);
  const cropW = Math.trunc(width * 0.6);
  for (const y0 of [0, height - cropH]) {
    for (const x0 of [0, width - cropW]) windows.push([y0, x0, cropH, cropW]);
  }
  return windows;
}

export function orientationInputs(image, windows = orientationWindows(image.height, image.width)) {
  return windows.map(([y0, x0, height, width]) => modelInput(image, [x0, y0, x0 + width - 1, y0 + height - 1]));
}

function logSoftmax(logits) {
  const peak = Math.max(...logits);
  const shifted = logits.map((value) => Math.fround(value - peak));
  const total = Math.log(shifted.reduce((sum, value) => sum + Math.exp(value), 0));
  return shifted.map((value) => value - total);
}

export function decide(logitRows, minConfidence = 0, flipConfidence = null) {
  const totals = [0, 0, 0, 0];
  for (const row of logitRows) logSoftmax(row).forEach((value, index) => { totals[index] += value; });
  let best = 0;
  for (let index = 1; index < 4; index += 1) if (totals[index] > totals[best]) best = index;
  const confidence = Math.exp(totals[best] / logitRows.length);
  const required = best === 2 && flipConfidence != null ? flipConfidence : minConfidence;
  return { turns: confidence >= required ? best : 0, confidence };
}

export async function predictOrientation(runner, image, {
  minConfidence = 0, flipConfidence = null, fastConfidence = 0.985,
} = {}) {
  const windows = orientationWindows(image.height, image.width);
  if (runner.batch === 1 && fastConfidence != null && fastConfidence < 1) {
    const firstLogits = await runner.classify('orientation', orientationInputs(image, windows.slice(0, 1)));
    const first = decide(firstLogits, minConfidence, flipConfidence);
    if (first.confidence >= fastConfidence) return first;
    const restLogits = await runner.classify('orientation', orientationInputs(image, windows.slice(1)));
    return decide([...firstLogits, ...restLogits], minConfidence, flipConfidence);
  }
  const logits = await runner.classify('orientation', orientationInputs(image, windows));
  return decide(logits, minConfidence, flipConfidence);
}
