import { createField } from './field.js';
import { resizeRgb } from './image.js';
import { applyFlatFullframeGuard, fusePhysWithGlyphs, solvePhysics } from './physics.js';

function sampleFlowExtrapolated(plane, s, pad, x, y) {
  const last = s - 1;
  const fx = x - pad;
  const fy = y - pad;
  const cx = fx < 0 ? 0 : (fx > last ? last : fx);
  const cy = fy < 0 ? 0 : (fy > last ? last : fy);
  let x0 = Math.trunc(cx);
  let y0 = Math.trunc(cy);
  if (x0 > last) x0 = last;
  if (y0 > last) y0 = last;
  const x1 = x0 < last ? x0 + 1 : x0;
  const y1 = y0 < last ? y0 + 1 : y0;
  const tx = cx - x0;
  const ty = cy - y0;
  let val = (1 - ty) * ((1 - tx) * plane[y0 * s + x0] + tx * plane[y0 * s + x1])
    + ty * ((1 - tx) * plane[y1 * s + x0] + tx * plane[y1 * s + x1]);
  if (s <= 8) return val;
  if (fx < 0) {
    const sl = ((1 - ty) * Math.fround(plane[y0 * s] - plane[y0 * s + 8]) + ty * Math.fround(plane[y1 * s] - plane[y1 * s + 8])) * 0.125;
    val += sl * (-fx);
  } else if (fx > last) {
    const sr = ((1 - ty) * Math.fround(plane[y0 * s + last] - plane[y0 * s + s - 9]) + ty * Math.fround(plane[y1 * s + last] - plane[y1 * s + s - 9])) * 0.125;
    val += sr * (fx - last);
  }
  if (fy < 0) {
    let top0 = (1 - tx) * plane[x0] + tx * plane[x1];
    let top8 = (1 - tx) * plane[8 * s + x0] + tx * plane[8 * s + x1];
    if (fx < 0) {
      top0 += Math.fround(plane[0] - plane[8]) * 0.125 * (-fx);
      top8 += Math.fround(plane[8 * s] - plane[8 * s + 8]) * 0.125 * (-fx);
    } else if (fx > last) {
      top0 += Math.fround(plane[last] - plane[s - 9]) * 0.125 * (fx - last);
      top8 += Math.fround(plane[8 * s + last] - plane[8 * s + s - 9]) * 0.125 * (fx - last);
    }
    val += (top0 - top8) * 0.125 * (-fy);
  } else if (fy > last) {
    let bot0 = (1 - tx) * plane[last * s + x0] + tx * plane[last * s + x1];
    let bot8 = (1 - tx) * plane[(s - 9) * s + x0] + tx * plane[(s - 9) * s + x1];
    if (fx < 0) {
      bot0 += Math.fround(plane[last * s] - plane[last * s + 8]) * 0.125 * (-fx);
      bot8 += Math.fround(plane[(s - 9) * s] - plane[(s - 9) * s + 8]) * 0.125 * (-fx);
    } else if (fx > last) {
      bot0 += Math.fround(plane[last * s + last] - plane[last * s + s - 9]) * 0.125 * (fx - last);
      bot8 += Math.fround(plane[(s - 9) * s + last] - plane[(s - 9) * s + s - 9]) * 0.125 * (fx - last);
    }
    val += (bot0 - bot8) * 0.125 * (fy - last);
  }
  return val;
}

function refinerPrep(photo, flow, viewSize, pad) {
  const { width: pw, height: ph, data: img } = photo;
  const s = flow.width;
  const sPlane = s * s;
  const fx = flow.data.subarray(0, sPlane);
  const fy = flow.data.subarray(sPlane, 2 * sPlane);
  const full = s + 2 * pad;
  const step = viewSize > 1 ? (full - 1) / (viewSize - 1) : 0;
  const vPlane = viewSize * viewSize;
  const vflow = new Float32Array(2 * vPlane);
  const rect = new Float32Array(3 * vPlane);
  const pwScale = pw - 1;
  const phScale = ph - 1;
  const inv255 = Math.fround(1 / 255);
  const fr = Math.fround;

  for (let i = 0; i < viewSize; i += 1) {
    const gy = i * step;
    const row = i * viewSize;
    for (let j = 0; j < viewSize; j += 1) {
      const gx = j * step;
      const u = Math.fround(sampleFlowExtrapolated(fx, s, pad, gx, gy));
      const v = Math.fround(sampleFlowExtrapolated(fy, s, pad, gx, gy));
      const idx = row + j;
      vflow[idx] = u;
      vflow[vPlane + idx] = v;
      const px = Math.fround(u * pwScale);
      const py = Math.fround(v * phScale);
      if (px < -1 || py < -1 || px > pw || py > ph) continue;
      const x0 = Math.floor(px);
      const y0 = Math.floor(py);
      const x1 = x0 + 1;
      const y1 = y0 + 1;
      const tx = fr(px - x0);
      const ty = fr(py - y0);
      const itx = fr(1 - tx);
      const ity = fr(1 - ty);
      const inX0 = x0 >= 0 && x0 < pw;
      const inX1 = x1 >= 0 && x1 < pw;
      const inY0 = y0 >= 0 && y0 < ph;
      const inY1 = y1 >= 0 && y1 < ph;
      const p00 = inX0 && inY0 ? (y0 * pw + x0) * 3 : -1;
      const p01 = inX1 && inY0 ? (y0 * pw + x1) * 3 : -1;
      const p10 = inX0 && inY1 ? (y1 * pw + x0) * 3 : -1;
      const p11 = inX1 && inY1 ? (y1 * pw + x1) * 3 : -1;
      for (let channel = 0; channel < 3; channel += 1) {
        const v00 = p00 >= 0 ? img[p00 + channel] : 0;
        const v01 = p01 >= 0 ? img[p01 + channel] : 0;
        const v10 = p10 >= 0 ? img[p10 + channel] : 0;
        const v11 = p11 >= 0 ? img[p11 + channel] : 0;
        const top = fr(fr(itx * v00) + fr(tx * v01));
        const bot = fr(fr(itx * v10) + fr(tx * v11));
        rect[channel * vPlane + idx] = fr(fr(ity * top) + fr(ty * bot)) * inv255;
      }
    }
  }
  return { rectified: rect, flow: vflow };
}

function refinerCompose(flow, residual, pad) {
  const s = flow.width;
  const sPlane = s * s;
  const fx = flow.data.subarray(0, sPlane);
  const fy = flow.data.subarray(sPlane, 2 * sPlane);
  const cells = residual.width;
  const cPlane = cells * cells;
  const rx = residual.data.subarray(0, cPlane);
  const ry = residual.data.subarray(cPlane, 2 * cPlane);
  const full = s + 2 * pad;
  const cScale = (cells - 1) / (full - 1);
  const rScale = full - 1;
  const out = createField(2, s, s);
  const ox = out.data;

  const cx0Arr = new Int32Array(s);
  const cx1Arr = new Int32Array(s);
  const wxArr = new Float64Array(s);
  for (let j = 0; j < s; j += 1) {
    const cx = (pad + j) * cScale;
    let c0 = Math.floor(cx);
    if (c0 < 0) c0 = 0;
    if (c0 > cells - 1) c0 = cells - 1;
    cx0Arr[j] = c0;
    cx1Arr[j] = c0 + 1 < cells ? c0 + 1 : cells - 1;
    wxArr[j] = cx - c0;
  }

  for (let i = 0; i < s; i += 1) {
    const cy = (pad + i) * cScale;
    let cy0 = Math.floor(cy);
    if (cy0 < 0) cy0 = 0;
    if (cy0 > cells - 1) cy0 = cells - 1;
    const cy1 = cy0 + 1 < cells ? cy0 + 1 : cells - 1;
    const wy = cy - cy0;
    const iwy = 1 - wy;
    const r0 = cy0 * cells;
    const r1 = cy1 * cells;
    const outRow = i * s;
    for (let j = 0; j < s; j += 1) {
      const cx0 = cx0Arr[j];
      const cx1 = cx1Arr[j];
      const wx = wxArr[j];
      const iwx = 1 - wx;
      const dx = iwy * (iwx * rx[r0 + cx0] + wx * rx[r0 + cx1]) + wy * (iwx * rx[r1 + cx0] + wx * rx[r1 + cx1]);
      const dy = iwy * (iwx * ry[r0 + cx0] + wx * ry[r0 + cx1]) + wy * (iwx * ry[r1 + cx0] + wx * ry[r1 + cx1]);
      let mx = j + dx * rScale + pad;
      let my = i + dy * rScale + pad;
      if (mx < 0) mx = 0;
      else if (mx > rScale) mx = rScale;
      if (my < 0) my = 0;
      else if (my > rScale) my = rScale;
      const idx = outRow + j;
      ox[idx] = sampleFlowExtrapolated(fx, s, pad, mx, my);
      ox[sPlane + idx] = sampleFlowExtrapolated(fy, s, pad, mx, my);
    }
  }
  return out;
}

export class MeshRefiner {
  constructor(runner, config) {
    this.runner = runner;
    this.config = config;
    this.names = runner.names().filter((name) => name.startsWith('refiner')).sort();
    this.hasPhysnet = runner.has('physnet');
    this.viewSize = config.refine_view ?? 512;
    this.photoSize = config.refine_photo ?? 960;
    this.margin = config.refine_margin ?? 0.10;
    this.iterations = config.refine_iterations ?? 3;
    this.earlyStop = config.refine_early_stop ?? 0.0022;
    this.physView = config.physnet_view ?? 448;
    this.physPhoto = config.physnet_photo ?? 640;
    this.physMargin = config.physnet_margin ?? 0.12;
    this.glyphFuse = config.physnet_glyph_fuse ?? true;
    this.glyphWeight = config.physnet_glyph_weight ?? 0.85;
    this.solverConfig = config.physics_solver ?? {};
  }

  get available() {
    return this.names.length > 0 || this.hasPhysnet;
  }

  async step(photo, flow) {
    const pad = Math.round(this.margin * (flow.width - 1));
    const { rectified, flow: viewFlow } = refinerPrep(photo, flow, this.viewSize, pad);
    const residuals = await Promise.all(this.names.map((name) => this.runner.refine(name, rectified, viewFlow, this.viewSize)));
    let maxDelta = 0;
    const composed = [];
    for (const residual of residuals) {
      const { data } = residual;
      for (let i = 0; i < data.length; i += 1) {
        const a = Math.abs(data[i]);
        if (a > maxDelta) maxDelta = a;
      }
      composed.push(refinerCompose(flow, residual, pad));
    }
    if (composed.length === 1) return { flow: composed[0], maxDelta };
    const out = createField(2, flow.height, flow.width);
    const inv = 1 / composed.length;
    for (const field of composed) {
      for (let i = 0; i < out.data.length; i += 1) out.data[i] += field.data[i] * inv;
    }
    return { flow: out, maxDelta };
  }

  async predictPhysics(photo, flow) {
    const pad = Math.round(this.physMargin * (flow.width - 1));
    const { rectified, flow: viewFlow } = refinerPrep(photo, flow, this.physView, pad);
    return this.runner.physnet(rectified, viewFlow, this.physView);
  }

  async refine(image, flow, {
    photo = null, iterations = null, usePhysics = true, onStage = () => {},
  } = {}) {
    const photoRef = photo && photo.width === this.photoSize && photo.height === this.photoSize
      ? photo
      : resizeRgb(image, this.photoSize, this.photoSize, Math.max(image.width, image.height) > this.photoSize);
    let current = flow;
    const iters = iterations ?? this.iterations;
    if (this.names.length) {
      onStage('refine');
      for (let idx = 0; idx < iters; idx += 1) {
        const { flow: next, maxDelta } = await this.step(photoRef, current);
        current = next;
        if (iterations == null && idx >= 1 && this.earlyStop > 0 && maxDelta < this.earlyStop) break;
      }
    }
    let guarded = false;
    if (usePhysics && this.hasPhysnet && (this.config.physics_refine ?? true)) {
      onStage('physics');
      const photoPhys = this.physPhoto === this.photoSize
        ? photoRef
        : resizeRgb(photoRef, this.physPhoto, this.physPhoto, this.photoSize > this.physPhoto);
      let phys = await this.predictPhysics(photoPhys, current);
      if (this.glyphFuse) {
        phys = fusePhysWithGlyphs(image, current, phys, this.physMargin, this.glyphWeight);
      }
      current = solvePhysics(current, phys, { margin: this.physMargin, ...this.solverConfig });
      if (this.config.flat_guard ?? true) {
        ({ flow: current, guarded } = applyFlatFullframeGuard(current, phys, this.physMargin));
      }
    }
    return { flow: current, guarded };
  }
}
