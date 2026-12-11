import {
  FLOW_SIZE,
  QUAD_INDEX,
  SIDE,
  createField,
  flowCorners,
  flowToMesh,
  foldFraction,
  meshCorners,
  meshToFlow,
} from './field.js';
import { cropRgb, resizeFloat2D, resizeRgb, rgbToNchwUnit } from './image.js';
import { identityFlow, isCleanFlatScan } from './physics.js';

const INPUT_SIZE = 448;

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

export function estimateAspectFromFlow(flow, width, height, focalScale = 0.8) {
  const plane = flow.width * flow.height;
  const mx = resizeFloat2D(flow.data.subarray(0, plane), flow.height, flow.width, SIDE, SIDE, true);
  const my = resizeFloat2D(flow.data.subarray(plane, 2 * plane), flow.height, flow.width, SIDE, SIDE, true);
  const mesh = new Float32Array(SIDE * SIDE * 2);
  for (let i = 0; i < SIDE * SIDE; i += 1) {
    mesh[i * 2] = mx[i];
    mesh[i * 2 + 1] = my[i];
  }
  const aspect = planeArcAspect(mesh, width, height, focalScale);
  if (Number.isFinite(aspect) && aspect >= 0.15 && aspect <= 6.0) return aspect;
  return height / Math.max(width, 1);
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

export function roundCorners(flow) {
  return flowCorners(flow).map(([x, y]) => [Number(x.toFixed(4)), Number(y.toFixed(4))]);
}

function roundHalfEven(value) {
  const floor = Math.floor(value);
  const rest = value - floor;
  if (rest > 0.5) return floor + 1;
  if (rest < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

export class GeometryEstimator {
  constructor(runner, config) {
    this.runner = runner;
    this.config = config;
  }

  stage1Input(image) {
    const resized = resizeRgb(image, INPUT_SIZE, INPUT_SIZE, Math.max(image.width, image.height) > INPUT_SIZE);
    return rgbToNchwUnit(resized);
  }

  async predictStage1(image, photo = null, allowZoom = true) {
    const { width: w, height: h } = image;
    const src = photo ?? image;
    const m1 = await this.runner.stage1(this.stage1Input(src), INPUT_SIZE);
    if (!allowZoom) return { mesh: m1, cropBox: null };
    let x0 = 1;
    let x1 = 0;
    let y0 = 1;
    let y1 = 0;
    for (let i = 0; i < m1.length; i += 2) {
      const vx = Math.min(1, Math.max(0, m1[i]));
      const vy = Math.min(1, Math.max(0, m1[i + 1]));
      if (vx < x0) x0 = vx;
      if (vx > x1) x1 = vx;
      if (vy < y0) y0 = vy;
      if (vy > y1) y1 = vy;
    }
    const bw = x1 - x0;
    const bh = y1 - y0;
    const zoomMax = this.config.stage1_zoom_max_span ?? 0.72;
    const zoomMargin = this.config.stage1_zoom_margin ?? 0.10;
    if (Math.max(bw, bh) >= zoomMax || bw <= 0.10 || bh <= 0.10) return { mesh: m1, cropBox: null };
    const px0 = roundHalfEven(Math.max(0, x0 - bw * zoomMargin) * (w - 1));
    const py0 = roundHalfEven(Math.max(0, y0 - bh * zoomMargin) * (h - 1));
    const px1 = roundHalfEven(Math.min(1, x1 + bw * zoomMargin) * (w - 1));
    const py1 = roundHalfEven(Math.min(1, y1 + bh * zoomMargin) * (h - 1));
    if (px1 - px0 < 64 || py1 - py0 < 64) return { mesh: m1, cropBox: null };
    const crop = cropRgb(image, px0, py0, px1, py1);
    const m2 = await this.runner.stage1(this.stage1Input(crop), INPUT_SIZE);
    const out = new Float32Array(m2.length);
    const spanW = Math.max(w - 1, 1);
    const spanH = Math.max(h - 1, 1);
    const cw = px1 - px0;
    const ch = py1 - py0;
    const fr = Math.fround;
    for (let i = 0; i < m2.length; i += 2) {
      out[i] = fr(fr(px0 + fr(m2[i] * cw)) / spanW);
      out[i + 1] = fr(fr(py0 + fr(m2[i + 1] * ch)) / spanH);
    }
    return { mesh: out, cropBox: [px0 / spanW, py0 / spanH, cw / spanW, ch / spanH] };
  }

  async estimate(image, { photo = null, allowZoom = true, onStage = () => {} } = {}) {
    const { width, height } = image;
    const src = photo ?? image;
    onStage('locate');
    if ((this.config.flat_guard ?? true) && isCleanFlatScan(src)) {
      const flow = identityFlow(FLOW_SIZE);
      const aspect = height / Math.max(width, 1);
      return {
        flow,
        aspect,
        meshFull: flowToMesh(flow),
        cropBox: null,
        info: {
          aspect: Number(aspect.toFixed(3)),
          model: 'flat_guard',
          flat_guard: true,
          fold_fraction: 0,
          homography: false,
          corners: roundCorners(flow),
        },
      };
    }

    const { mesh, cropBox } = await this.predictStage1(image, photo, allowZoom);
    let flow = meshToFlow(mesh, FLOW_SIZE);
    const aspect = estimateAspectFromFlow(flow, width, height, this.config.focal_scale ?? 0.8);
    const folds = foldFraction(flow);
    let homography = false;
    if (folds > (this.config.max_fold_fraction ?? 0.02)) {
      const planar = homographyFlow(meshCorners(mesh));
      if (planar) {
        flow = planar;
        homography = true;
      }
    }
    return {
      flow,
      aspect,
      meshFull: mesh,
      cropBox,
      info: {
        aspect: Number(aspect.toFixed(3)),
        model: 'stage1',
        flat_guard: false,
        zoomed: cropBox !== null,
        fold_fraction: Number(folds.toFixed(4)),
        homography,
        corners: roundCorners(flow),
      },
    };
  }
}
