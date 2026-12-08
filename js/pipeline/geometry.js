import { modelInput } from './image.js';
import {
  FLOW_SIZE,
  QUAD_INDEX,
  SIDE,
  alignRotation,
  canonicalK,
  combineFields,
  coveredArea,
  createField,
  flowCorners,
  flowToMesh,
  foldFraction,
  mapField,
  meshCorners,
  meshToFlow,
  outline,
  rot90,
  toFullFrame,
  ttaFlow,
  unrotateCoords,
} from './field.js';
import { colorDistance, dilate, labImage, maskedLabMedian, polygonMask, regionLabMedian } from './masks.js';

const INPUT_SIZE = 448;
const SIDES = ['top', 'bottom', 'left', 'right'];

function nextTask() {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

export function roundHalfEven(value) {
  const floor = Math.floor(value);
  const difference = value - floor;
  if (difference > 0.5) return floor + 1;
  if (difference < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

export function rotatedInputs(input) {
  const field = createField(3, INPUT_SIZE, INPUT_SIZE, input);
  return [0, 1, 2, 3].map((turns) => rot90(field, turns).data);
}

function concatMeshes(outputs) {
  const stride = SIDE * SIDE * 2;
  const meshes = new Float32Array(outputs.length * stride);
  outputs.forEach((output, index) => meshes.set(output.mesh, index * stride));
  return meshes;
}

function passFromOutputs(outputs, tta) {
  let flow;
  let mesh;
  if (tta) {
    flow = ttaFlow(concatMeshes(outputs), outputs.length);
    mesh = flowToMesh(flow);
  } else {
    mesh = outputs[0].mesh;
    flow = meshToFlow(mesh);
  }
  let aspect = outputs[0].aspect;
  if (canonicalK(meshCorners(mesh)) % 2 === 1) aspect = 1 / Math.max(aspect, 1e-3);
  return { flow, aspect, mesh, cropBox: null, extras: {} };
}

function contextBox(mesh, margin) {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (let node = 0; node < mesh.length / 2; node += 1) {
    x0 = Math.min(x0, mesh[node * 2]);
    x1 = Math.max(x1, mesh[node * 2]);
    y0 = Math.min(y0, mesh[node * 2 + 1]);
    y1 = Math.max(y1, mesh[node * 2 + 1]);
  }
  const marginX = (x1 - x0) * margin;
  const marginY = (y1 - y0) * margin;
  return [x0 - marginX, y0 - marginY, x1 + marginX, y1 + marginY];
}

function shrinkBox(box, side, amount) {
  const [x0, y0, x1, y1] = box;
  const width = x1 - x0;
  const height = y1 - y0;
  if (side === 'top') return [x0, y0 + amount * height, x1, y1];
  if (side === 'bottom') return [x0, y0, x1, y1 - amount * height];
  if (side === 'left') return [x0 + amount * width, y0, x1, y1];
  return [x0, y0, x1 - amount * width, y1];
}

function meshGap(flow, side) {
  const { width, height, data } = flow;
  const plane = width * height;
  let value = side === 'top' || side === 'left' ? Infinity : -Infinity;
  if (side === 'top') for (let x = 0; x < width; x += 1) value = Math.min(value, data[plane + x]);
  if (side === 'bottom') for (let x = 0; x < width; x += 1) value = Math.max(value, data[plane + (height - 1) * width + x]);
  if (side === 'left') for (let y = 0; y < height; y += 1) value = Math.min(value, data[y * width]);
  if (side === 'right') for (let y = 0; y < height; y += 1) value = Math.max(value, data[y * width + width - 1]);
  return side === 'top' || side === 'left' ? value : 1 - value;
}

function pixelBox(box, width, height) {
  return [
    roundHalfEven(box[0] * (width - 1)),
    roundHalfEven(box[1] * (height - 1)),
    roundHalfEven(box[2] * (width - 1)),
    roundHalfEven(box[3] * (height - 1)),
  ];
}

function cropFraction(box, width, height) {
  const [x0, y0, x1, y1] = box;
  return [x0 / (width - 1), y0 / (height - 1), (x1 - x0) / (width - 1), (y1 - y0) / (height - 1)];
}

function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function planeArcAspect(mesh, width, height, focalScale) {
  const focal = focalScale * Math.max(width, height);
  const count = mesh.length / 2;
  const rays = [];
  for (let node = 0; node < count; node += 1) {
    rays.push([(mesh[node * 2] * width - width / 2) / focal, (mesh[node * 2 + 1] * height - height / 2) / focal, 1]);
  }
  const [m1, m2, m3, m4] = QUAD_INDEX.map((node) => rays[node]);
  const denominator2 = dot(cross(m2, m4), m3);
  const denominator3 = dot(cross(m3, m4), m2);
  if (Math.abs(denominator2) < 1e-12 || Math.abs(denominator3) < 1e-12) return NaN;
  const k2 = dot(cross(m1, m4), m3) / denominator2;
  const k3 = dot(cross(m1, m4), m2) / denominator3;
  if (k2 <= 0 || k3 <= 0) return NaN;
  const p2 = m2.map((value) => value * k2);
  const p3 = m3.map((value) => value * k3);
  const normal = cross(p2.map((value, axis) => value - m1[axis]), p3.map((value, axis) => value - m1[axis]));
  const planeOffset = dot(normal, m1);
  const points = [];
  for (const ray of rays) {
    const projected = dot(ray, normal);
    const depth = planeOffset / (Math.abs(projected) < 1e-12 ? 1e-12 : projected);
    if (depth <= 0) return NaN;
    points.push(ray.map((value) => value * depth));
  }
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  let rows = 0;
  let columns = 0;
  for (let i = 0; i < SIDE; i += 1) {
    for (let j = 0; j < SIDE - 1; j += 1) {
      rows += distance(points[i * SIDE + j + 1], points[i * SIDE + j]);
      columns += distance(points[(j + 1) * SIDE + i], points[j * SIDE + i]);
    }
  }
  return columns / SIDE / Math.max(rows / SIDE, 1e-9);
}

function solveLinear(matrix, vector) {
  const size = vector.length;
  const rows = matrix.map((row, index) => [...row, vector[index]]);
  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(rows[row][column]) > Math.abs(rows[pivot][column])) pivot = row;
    }
    if (Math.abs(rows[pivot][column]) < 1e-300) return null;
    [rows[column], rows[pivot]] = [rows[pivot], rows[column]];
    for (let row = column + 1; row < size; row += 1) {
      const factor = rows[row][column] / rows[column][column];
      for (let entry = column; entry <= size; entry += 1) rows[row][entry] -= factor * rows[column][entry];
    }
  }
  const solution = new Array(size).fill(0);
  for (let row = size - 1; row >= 0; row -= 1) {
    let sum = rows[row][size];
    for (let entry = row + 1; entry < size; entry += 1) sum -= rows[row][entry] * solution[entry];
    solution[row] = sum / rows[row][row];
  }
  return solution;
}

export function homographyFlow(corners, size = FLOW_SIZE, ridge = 1e-6) {
  const source = [[0, 0], [1, 0], [0, 1], [1, 1]];
  const matrix = [];
  const targets = [];
  source.forEach(([x, y], index) => {
    const [u, v] = corners[index];
    matrix.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    matrix.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    targets.push(u, v);
  });
  matrix.forEach((row, index) => {
    row[index] += ridge;
  });
  const solution = solveLinear(matrix, targets);
  if (!solution) return null;
  const [a, b, c, d, e, f, g, h] = solution;
  const flow = createField(2, size, size);
  const plane = size * size;
  for (let i = 0; i < size; i += 1) {
    const y = i / (size - 1);
    for (let j = 0; j < size; j += 1) {
      const x = j / (size - 1);
      let denominator = g * x + h * y + 1;
      if (Math.abs(denominator) < 1e-6) denominator = 1e-6;
      const u = (a * x + b * y + c) / denominator;
      const v = (d * x + e * y + f) / denominator;
      if (!Number.isFinite(u) || !Number.isFinite(v)) return null;
      flow.data[i * size + j] = Math.min(Math.max(u, -1), 2);
      flow.data[plane + i * size + j] = Math.min(Math.max(v, -1), 2);
    }
  }
  return flow;
}

export function outputShape(aspect, outputSize) {
  if (aspect > 1) return [outputSize, Math.max(1, Math.trunc(outputSize / aspect))];
  return [Math.max(1, Math.trunc(outputSize * aspect)), outputSize];
}

function roundCorners(flow) {
  return flowCorners(flow).map(([x, y]) => [Number(x.toFixed(4)), Number(y.toFixed(4))]);
}

export class GeometryEstimator {
  constructor(runner, config) {
    this.runner = runner;
    this.config = config;
    this.labCache = new WeakMap();
  }

  lab(image) {
    if (!this.labCache.has(image)) this.labCache.set(image, labImage(image));
    return this.labCache.get(image);
  }

  async predict(name, inputs, tta) {
    return passFromOutputs(await this.runner.mesh(name, tta ? rotatedInputs(inputs) : [inputs]), tta);
  }

  async firstPass(image, tta) {
    const name = this.runner.has('localizer') ? 'localizer' : 'rectifier';
    return this.predict(name, modelInput(image), tta);
  }

  backgroundColor(image, flow) {
    const { width, height } = image;
    const mask = dilate(polygonMask(outline(flow, width, height), width, height), width, height, 15);
    let outside = 0;
    for (let pixel = 0; pixel < mask.length; pixel += 1) {
      mask[pixel] = mask[pixel] ? 0 : 1;
      outside += mask[pixel];
    }
    if (outside < 200) return null;
    return maskedLabMedian(this.lab(image), mask);
  }

  bandIsBackground(image, background, box, trial) {
    if (!background) return false;
    const { width, height } = image;
    const x0 = Math.trunc(Math.max(0, Math.min(box[0], trial[0])) * (width - 1));
    const y0 = Math.trunc(Math.max(0, Math.min(box[1], trial[1])) * (height - 1));
    const x1 = Math.trunc(Math.min(1, Math.max(box[2], trial[2])) * (width - 1));
    const y1 = Math.trunc(Math.min(1, Math.max(box[3], trial[3])) * (height - 1));
    let region;
    if (trial[1] > box[1]) {
      region = [x0, Math.trunc(Math.max(0, box[1]) * (height - 1)), x1, Math.trunc(trial[1] * (height - 1))];
    } else if (trial[3] < box[3]) {
      region = [x0, Math.trunc(trial[3] * (height - 1)), x1, Math.trunc(Math.min(1, box[3]) * (height - 1))];
    } else if (trial[0] > box[0]) {
      region = [Math.trunc(Math.max(0, box[0]) * (width - 1)), y0, Math.trunc(trial[0] * (width - 1)), y1];
    } else {
      region = [Math.trunc(trial[2] * (width - 1)), y0, Math.trunc(Math.min(1, box[2]) * (width - 1)), y1];
    }
    const [rx0, ry0, rx1, ry1] = region;
    const pixels = Math.max(0, rx1 - rx0) * Math.max(0, ry1 - ry0);
    if (pixels * 3 < 300) return false;
    const median = regionLabMedian(this.lab(image), rx0, ry0, rx1, ry1);
    return colorDistance(median, background) <= (this.config.box_fit_color ?? 15);
  }

  async fitBox(image, box, requiredGap, flow, amounts = [0.3, 0.15]) {
    const { width, height } = image;
    const background = this.backgroundColor(image, flow);
    if (!background) return box;
    const cuts = {};
    let pending = [...SIDES];
    for (const amount of amounts) {
      const candidates = [];
      for (const side of pending) {
        const trial = shrinkBox(box, side, amount);
        const pixels = pixelBox(trial, width, height);
        if (pixels[2] - pixels[0] < 32 || pixels[3] - pixels[1] < 32) continue;
        if (this.bandIsBackground(image, background, box, trial)) candidates.push({ side, pixels });
      }
      if (!candidates.length) continue;
      const outputs = await this.runner.mesh('rectifier', candidates.map(({ pixels }) => modelInput(image, pixels)));
      candidates.forEach(({ side }, index) => {
        if (meshGap(meshToFlow(outputs[index].mesh), side) >= requiredGap) cuts[side] = amount;
      });
      pending = pending.filter((side) => !(side in cuts));
    }
    let fitted = box;
    for (const side of SIDES) if (side in cuts) fitted = shrinkBox(fitted, side, cuts[side]);
    return fitted;
  }

  async crop(image, first) {
    const { config } = this;
    const { width, height } = image;
    let box = contextBox(first.mesh, config.crop_margin ?? 0.08);
    if (config.box_fit ?? true) box = await this.fitBox(image, box, config.box_fit_margin ?? 0.12, first.flow);
    let [px0, py0, px1, py1] = pixelBox(box, width, height);
    let elongated = false;
    const squareFrom = config.crop_square_min_aspect;
    if (squareFrom) {
      let boxW = px1 - px0;
      let boxH = py1 - py0;
      if (Math.max(boxW, boxH) >= squareFrom * Math.max(Math.min(boxW, boxH), 1)) {
        elongated = true;
        const centerX = (px0 + px1) / 2;
        const centerY = (py0 + py1) / 2;
        if (boxW > boxH) boxH = boxW;
        else if (boxH > boxW) boxW = boxH;
        px0 = roundHalfEven(centerX - boxW / 2);
        px1 = roundHalfEven(centerX + boxW / 2);
        py0 = roundHalfEven(centerY - boxH / 2);
        py1 = roundHalfEven(centerY + boxH / 2);
      }
    }
    return { box: [px0, py0, px1, py1], elongated };
  }

  members() {
    return this.runner.names().filter((name) => name.startsWith('member'));
  }

  fallbackPrefetch(box, tta) {
    return this.runner.has('fallback') && this.config.fallback_gate_margin != null && tta && (this.config.tta ?? true)
      && box[2] - box[0] >= 32 && box[3] - box[1] >= 32;
  }

  async secondPass(image, box, model, elongated, tta) {
    const { config } = this;
    const { width, height } = image;
    const [px0, py0, px1, py1] = box;
    const regionInput = modelInput(image, box);
    const mainModel = elongated && model === 'rectifier' && this.runner.has('elongated') ? 'elongated' : model;
    const jobs = [[mainModel, regionInput]];
    const scaledBoxes = [];
    if (mainModel === 'elongated') {
      const centerX = (px0 + px1) / 2;
      const centerY = (py0 + py1) / 2;
      for (const scale of config.elongated_scales ?? []) {
        const scaledW = (px1 - px0) * scale;
        const scaledH = (py1 - py0) * scale;
        const scaled = [
          roundHalfEven(centerX - scaledW / 2),
          roundHalfEven(centerY - scaledH / 2),
          roundHalfEven(centerX + scaledW / 2),
          roundHalfEven(centerY + scaledH / 2),
        ];
        scaledBoxes.push(scaled);
        jobs.push([mainModel, modelInput(image, scaled)]);
      }
    }
    const members = model === 'rectifier' && mainModel === 'rectifier' ? this.members() : [];
    for (const member of members) jobs.push([member, regionInput]);
    const prefetch = model === 'rectifier' && this.fallbackPrefetch(box, tta);
    const prefetching = prefetch
      ? this.runner.mesh('fallback', rotatedInputs(regionInput).filter((_, turns) => turns % 2 === 0))
      : Promise.resolve(null);
    const [prefetched, ...passes] = await Promise.all([prefetching, ...jobs.map(([name, inputs]) => this.predict(name, inputs, tta))]);
    const main = passes[0];
    let { flow } = main;
    if (scaledBoxes.length) {
      const flows = [flow];
      scaledBoxes.forEach(([qx0, qy0, qx1, qy1], index) => {
        const scaledFlow = passes[1 + index].flow;
        const mapped = mapField(scaledFlow, (x, y) => [
          Math.fround((qx0 + x * (qx1 - qx0) - px0) / Math.max(px1 - px0, 1)),
          Math.fround((qy0 + y * (qy1 - qy0) - py0) / Math.max(py1 - py0, 1)),
        ]);
        flows.push(alignRotation(mapped, flow));
      });
      flow = combineFields(flows, flows.map(() => 1 / flows.length));
    }
    if (members.length) {
      const flows = [flow, ...passes.slice(1 + scaledBoxes.length).map((memberPass) => alignRotation(memberPass.flow, flow))];
      const weight = config.stage_a_ensemble_weight ?? 1 / flows.length;
      flow = combineFields(flows, [1 - weight * (flows.length - 1), ...flows.slice(1).map(() => weight)]);
    }
    const cropBox = cropFraction(box, width, height);
    return {
      flow: toFullFrame(flow, cropBox),
      aspect: main.aspect,
      mesh: main.mesh,
      cropBox,
      extras: { model: mainModel, regionInput, fallbackHalf: prefetched },
    };
  }

  async modelPass(image, box, elongated, model) {
    if (box[2] - box[0] >= 32 && box[3] - box[1] >= 32) return this.secondPass(image, box, model, elongated, this.config.tta ?? true);
    const fullInput = modelInput(image);
    const result = await this.predict(model, fullInput, true);
    result.extras.regionInput = fullInput;
    return result;
  }

  async fallbackPass(image, box, primaryArea, prefetched, primaryInput = null) {
    const { config } = this;
    const margin = config.fallback_gate_margin;
    if (margin == null || !(config.tta ?? true) || box[2] - box[0] < 32 || box[3] - box[1] < 32) {
      return { backup: await this.modelPass(image, box, false, 'fallback'), estimate: null };
    }
    const { width, height } = image;
    const cropBox = cropFraction(box, width, height);
    const regionInput = primaryInput ?? modelInput(image, box);
    const rotations = rotatedInputs(regionInput);
    const half = prefetched ?? await this.runner.mesh('fallback', [rotations[0], rotations[2]]);
    const upright = unrotateCoords(meshToFlow(half[0].mesh), 0);
    const flipped = alignRotation(unrotateCoords(meshToFlow(half[1].mesh), 2), upright);
    const largest = Math.max(...[upright, flipped].map((flow) => coveredArea(toFullFrame(flow, cropBox), width, height)));
    const estimate = primaryArea / Math.max(largest, 1);
    if (estimate >= (config.fallback_ratio ?? 0.92) * Math.exp(margin)) return { backup: null, estimate };
    const other = await this.runner.mesh('fallback', [rotations[1], rotations[3]]);
    const main = passFromOutputs([half[0], other[0], half[1], other[1]], true);
    return {
      backup: { flow: toFullFrame(main.flow, cropBox), aspect: main.aspect, mesh: main.mesh, cropBox, extras: { model: 'fallback', regionInput } },
      estimate: null,
    };
  }

  extraRegionIsPaper(image, primary, backup) {
    const threshold = this.config.fallback_color_check;
    if (threshold == null) return true;
    const { width, height } = image;
    const primaryMask = dilate(polygonMask(outline(primary, width, height), width, height), width, height, 9);
    const backupMask = polygonMask(outline(backup, width, height), width, height);
    const grown = dilate(backupMask, width, height, 15);
    const extra = new Uint8Array(backupMask.length);
    const outside = new Uint8Array(backupMask.length);
    let extraCount = 0;
    let outsideCount = 0;
    for (let pixel = 0; pixel < extra.length; pixel += 1) {
      extra[pixel] = backupMask[pixel] && !primaryMask[pixel] ? 1 : 0;
      outside[pixel] = grown[pixel] ? 0 : 1;
      extraCount += extra[pixel];
      outsideCount += outside[pixel];
    }
    if (extraCount < 300 || outsideCount < 300) return true;
    return colorDistance(maskedLabMedian(this.lab(image), extra), maskedLabMedian(this.lab(image), outside)) > threshold;
  }

  async globalAspect(chosen) {
    const { regionInput } = chosen.extras;
    if (!regionInput || !this.runner.has('global')) return null;
    const [output] = await this.runner.mesh('global', [regionInput]);
    return output.aspect;
  }

  async estimate(image, onStage = () => {}, whileWaiting = () => {}) {
    const { config } = this;
    const { width, height } = image;
    const fallbackRatio = config.fallback_ratio ?? 0.92;
    onStage('locate');
    const firstPending = this.firstPass(image, config.tta ?? true);
    await nextTask();
    whileWaiting();
    if (config.box_fit ?? true) this.lab(image);
    const first = await firstPending;
    const { box, elongated } = await this.crop(image, first);
    onStage('mesh');
    const primary = await this.modelPass(image, box, elongated, 'rectifier');
    let chosen = primary;
    let gateRatio = 1;
    let used = 'rectifier';
    if (this.runner.has('fallback')) {
      const primaryArea = coveredArea(primary.flow, width, height);
      const { backup, estimate } = await this.fallbackPass(image, box, primaryArea, primary.extras.fallbackHalf, primary.cropBox ? primary.extras.regionInput : null);
      gateRatio = backup ? primaryArea / Math.max(coveredArea(backup.flow, width, height), 1) : estimate;
      if (backup && gateRatio < fallbackRatio && this.extraRegionIsPaper(image, primary.flow, backup.flow)) {
        chosen = backup;
        used = 'fallback';
        if (this.runner.has('fallback_middle')) {
          const middle = await this.modelPass(image, box, false, 'fallback_middle');
          const middleRatio = coveredArea(middle.flow, width, height) / Math.max(coveredArea(backup.flow, width, height), 1);
          if (middleRatio >= fallbackRatio) {
            chosen = middle;
            used = 'fallback_middle';
          }
        }
      }
    }
    const quad = meshCorners(chosen.mesh);
    let { aspect } = chosen;
    if (canonicalK(quad) % 2 === 1) aspect = 1 / Math.max(aspect, 1e-3);
    const meshFull = chosen.cropBox
      ? chosen.mesh.map((value, index) => (index % 2 === 0
        ? value * chosen.cropBox[2] + chosen.cropBox[0]
        : value * chosen.cropBox[3] + chosen.cropBox[1]))
      : chosen.mesh;
    const geometric = planeArcAspect(meshFull, width, height, config.focal_scale ?? 0.8);
    if (Number.isFinite(geometric)) {
      aspect = geometric;
    } else {
      const fallbackAspect = await this.globalAspect(chosen);
      if (fallbackAspect != null) aspect = fallbackAspect;
    }
    let { flow } = chosen;
    const folds = foldFraction(flow);
    let homography = false;
    if (folds > (config.max_fold_fraction ?? 0.02)) {
      const planar = homographyFlow(quad);
      if (planar) {
        flow = toFullFrame(planar, chosen.cropBox);
        homography = true;
      }
    }
    return {
      flow,
      aspect,
      meshFull,
      cropBox: chosen.cropBox,
      info: {
        aspect: Number(aspect.toFixed(3)),
        model: used,
        gateRatio: Number(gateRatio.toFixed(3)),
        foldFraction: Number(folds.toFixed(4)),
        homography,
        elongated,
        corners: roundCorners(flow),
      },
    };
  }
}
