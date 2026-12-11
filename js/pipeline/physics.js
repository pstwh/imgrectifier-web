import { createField, rot90 } from './field.js';
import { remapFloat2D, resizeFloat2D, resizeRgb, rgbToGray, warpGray } from './image.js';

const SOBEL_DIFF = new Float32Array([-1, 0, 1]);
const SOBEL_SMOOTH = new Float32Array([1, 2, 1]);
const kernelCache = new Map();
const gridCache = new Map();

function reflect101(index, length) {
  if (length <= 1) return 0;
  const period = 2 * (length - 1);
  let i = index % period;
  if (i < 0) i += period;
  return i >= length ? period - i : i;
}

function gaussianKernel(sigma, ksize) {
  const key = `${ksize}:${sigma}`;
  if (!kernelCache.has(key)) {
    const half = Math.floor(ksize / 2);
    const k = new Float32Array(ksize);
    let sum = 0;
    for (let i = -half; i <= half; i += 1) {
      const v = Math.exp(-0.5 * (i / sigma) ** 2);
      k[i + half] = v;
      sum += v;
    }
    for (let i = 0; i < ksize; i += 1) k[i] /= sum;
    kernelCache.set(key, k);
  }
  return kernelCache.get(key);
}

export function sepConv2D(src, h, w, kx, ky) {
  const kw = kx.length;
  const kh = ky.length;
  const rx = Math.floor(kw / 2);
  const ry = Math.floor(kh / 2);
  const tmp = new Float32Array(h * w);
  for (let y = 0; y < h; y += 1) {
    const row = y * w;
    for (let x = 0; x < w; x += 1) {
      let acc = 0;
      for (let k = 0; k < kw; k += 1) acc += kx[k] * src[row + reflect101(x + k - rx, w)];
      tmp[row + x] = acc;
    }
  }
  const out = new Float32Array(h * w);
  for (let y = 0; y < h; y += 1) {
    const outRow = y * w;
    for (let k = 0; k < kh; k += 1) {
      const wk = ky[k];
      const srcRow = reflect101(y + k - ry, h) * w;
      for (let x = 0; x < w; x += 1) out[outRow + x] += wk * tmp[srcRow + x];
    }
  }
  return out;
}

export function gaussianBlur(src, h, w, ksize, sigma) {
  const k = gaussianKernel(sigma, ksize);
  return sepConv2D(src, h, w, k, k);
}

export function sobelXY(src, h, w) {
  return [
    sepConv2D(src, h, w, SOBEL_DIFF, SOBEL_SMOOTH),
    sepConv2D(src, h, w, SOBEL_SMOOTH, SOBEL_DIFF),
  ];
}

export function alignedGrid(size, source) {
  const key = `${size}:${source}`;
  if (!gridCache.has(key)) {
    const scale = Math.fround((source - 1) / Math.max(size - 1, 1));
    const mapX = new Float32Array(size * size);
    const mapY = new Float32Array(size * size);
    for (let y = 0; y < size; y += 1) {
      const py = Math.fround(y * scale);
      const row = y * size;
      for (let x = 0; x < size; x += 1) {
        mapX[row + x] = Math.fround(x * scale);
        mapY[row + x] = py;
      }
    }
    gridCache.set(key, [mapX, mapY]);
  }
  return gridCache.get(key);
}

export function identityFlow(size = 448) {
  const plane = size * size;
  const data = new Float32Array(2 * plane);
  const inv = size > 1 ? 1 / (size - 1) : 0;
  for (let y = 0; y < size; y += 1) {
    const v = y * inv;
    const row = y * size;
    for (let x = 0; x < size; x += 1) {
      data[row + x] = x * inv;
      data[plane + row + x] = v;
    }
  }
  return createField(2, size, size, data);
}

export function extrapolate(flow, pad) {
  if (pad <= 0) return flow;
  const { width: w, height: h, data } = flow;
  const fw = w + 2 * pad;
  const fh = h + 2 * pad;
  const out = createField(2, fh, fw);
  const dst = out.data;
  for (let c = 0; c < 2; c += 1) {
    const sOff = c * w * h;
    const dOff = c * fw * fh;
    for (let y = 0; y < h; y += 1) {
      const sRow = sOff + y * w;
      const dRow = dOff + (y + pad) * fw;
      dst.set(data.subarray(sRow, sRow + w), dRow + pad);
      const first = data[sRow];
      const leftSlope = (first - data[sRow + 8]) * 0.125;
      const last = data[sRow + w - 1];
      const rightSlope = (last - data[sRow + w - 9]) * 0.125;
      for (let k = 0; k < pad; k += 1) {
        dst[dRow + k] = first + leftSlope * (pad - k);
        dst[dRow + pad + w + k] = last + rightSlope * (k + 1);
      }
    }
    for (let x = 0; x < fw; x += 1) {
      const first = dst[dOff + pad * fw + x];
      const topSlope = (first - dst[dOff + (pad + 8) * fw + x]) * 0.125;
      const last = dst[dOff + (pad + h - 1) * fw + x];
      const botSlope = (last - dst[dOff + (pad + h - 9) * fw + x]) * 0.125;
      for (let k = 0; k < pad; k += 1) {
        dst[dOff + k * fw + x] = first + topSlope * (pad - k);
        dst[dOff + (pad + h + k) * fw + x] = last + botSlope * (k + 1);
      }
    }
  }
  return out;
}

function edt1D(f, n, outD, outQ, v, z) {
  const inf = 1e20;
  let k = -1;
  for (let q = 0; q < n; q += 1) {
    if (f[q] >= inf * 0.5) continue;
    let s = -inf;
    while (k >= 0) {
      const vk = v[k];
      s = ((f[q] + q * q) - (f[vk] + vk * vk)) / (2 * (q - vk));
      if (s <= z[k]) k -= 1;
      else break;
    }
    k += 1;
    v[k] = q;
    z[k] = k === 0 ? -inf : s;
    z[k + 1] = inf;
  }
  if (k < 0) {
    for (let p = 0; p < n; p += 1) {
      outD[p] = inf;
      outQ[p] = 0;
    }
    return;
  }
  let j = 0;
  for (let p = 0; p < n; p += 1) {
    while (z[j + 1] < p) j += 1;
    const q = v[j];
    const diff = p - q;
    outD[p] = diff * diff + f[q];
    outQ[p] = q;
  }
}

export function edtNearest(targetU8, h, w) {
  const inf = 1e20;
  const maxD = Math.max(h, w);
  const rowD = new Float64Array(h * w);
  const rowNx = new Int32Array(h * w);
  const f = new Float64Array(maxD);
  const colD = new Float64Array(h);
  const colNy = new Int32Array(h);
  const v = new Int32Array(maxD);
  const z = new Float64Array(maxD + 1);
  const outD = new Float64Array(w);
  const outQ = new Int32Array(w);
  for (let y = 0; y < h; y += 1) {
    const base = y * w;
    for (let x = 0; x < w; x += 1) f[x] = targetU8[base + x] ? 0 : inf;
    edt1D(f, w, outD, outQ, v, z);
    rowD.set(outD, base);
    rowNx.set(outQ, base);
  }
  const dist = new Float32Array(h * w);
  const ny = new Int32Array(h * w);
  const nx = new Int32Array(h * w);
  for (let x = 0; x < w; x += 1) {
    for (let y = 0; y < h; y += 1) f[y] = rowD[y * w + x];
    edt1D(f, h, colD, colNy, v, z);
    for (let y = 0; y < h; y += 1) {
      const qy = colNy[y];
      const idx = y * w + x;
      dist[idx] = Math.sqrt(colD[y]);
      ny[idx] = qy;
      nx[idx] = rowNx[qy * w + x];
    }
  }
  return { dist, ny, nx };
}

function boundaryNearestMap(paperProb, h, w) {
  const n = h * w;
  const m = new Uint8Array(n);
  for (let i = 0; i < n; i += 1) m[i] = paperProb[i] > 0.5 ? 1 : 0;
  const contour = new Uint8Array(n);
  let count = 0;
  for (let y = 0; y < h; y += 1) {
    const y0 = y > 0 ? y - 1 : 0;
    const y1 = y + 1 < h ? y + 1 : h - 1;
    for (let x = 0; x < w; x += 1) {
      const idx = y * w + x;
      if (!m[idx]) continue;
      const x0 = x > 0 ? x - 1 : 0;
      const x1 = x + 1 < w ? x + 1 : w - 1;
      const eroded = m[y0 * w + x0] & m[y0 * w + x] & m[y0 * w + x1]
        & m[y * w + x0] & m[y * w + x1]
        & m[y1 * w + x0] & m[y1 * w + x] & m[y1 * w + x1];
      if (!eroded) {
        contour[idx] = 1;
        count += 1;
      }
    }
  }
  if (count < 20) return null;
  const { dist, ny, nx } = edtNearest(contour, h, w);
  const invW = 1 / Math.max(w - 1, 1);
  const invH = 1 / Math.max(h - 1, 1);
  const invM = 1 / Math.max(h - 1, w - 1, 1);
  const nearX = new Float32Array(n);
  const nearY = new Float32Array(n);
  const distNorm = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    nearX[i] = nx[i] * invW;
    nearY[i] = ny[i] * invH;
    distNorm[i] = dist[i] * invM;
  }
  return { nearX, nearY, distNorm };
}

function computeContourCurvatureMap(paperProb, h, w) {
  const n = h * w;
  const m = new Uint8Array(n);
  const invM = new Uint8Array(n);
  for (let i = 0; i < n; i += 1) {
    const v = paperProb[i] > 0.5 ? 1 : 0;
    m[i] = v;
    invM[i] = 1 - v;
  }
  const distIn = edtNearest(invM, h, w).dist;
  const distOut = edtNearest(m, h, w).dist;
  const diff = new Float32Array(n);
  for (let i = 0; i < n; i += 1) diff[i] = distIn[i] - distOut[i];
  const sdf = gaussianBlur(diff, h, w, 5, 1.0);
  const [gx, gy] = sobelXY(sdf, h, w);
  const nx = new Float32Array(n);
  const ny = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const sx = gx[i] * 0.125;
    const sy = gy[i] * 0.125;
    const mag = Math.sqrt(sx * sx + sy * sy + 1e-6);
    nx[i] = sx / mag;
    ny[i] = sy / mag;
  }
  const [dnxX] = sobelXY(nx, h, w);
  const [, dnyY] = sobelXY(ny, h, w);
  const raw = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    if (Math.abs(sdf[i]) <= 4.0) {
      const k = Math.abs(dnxX[i] * 0.125 + dnyY[i] * 0.125) * 6.0;
      raw[i] = k > 1 ? 1 : k;
    }
  }
  return gaussianBlur(raw, h, w, 5, 1.2);
}

function binarizeOpen(gray, h, w, radius = 15, cOffset = 15) {
  const pw = w + 1;
  const integ = new Int32Array((h + 1) * pw);
  for (let y = 0; y < h; y += 1) {
    let rowSum = 0;
    const gRow = y * w;
    const cur = (y + 1) * pw;
    const prev = y * pw;
    for (let x = 0; x < w; x += 1) {
      rowSum += gray[gRow + x];
      integ[cur + x + 1] = integ[prev + x + 1] + rowSum;
    }
  }
  const raw = new Uint8Array(h * w);
  for (let y = 0; y < h; y += 1) {
    const y0 = y > radius ? y - radius : 0;
    const y1 = y + radius + 1 < h ? y + radius + 1 : h;
    const dy = y1 - y0;
    const r0 = y0 * pw;
    const r1 = y1 * pw;
    const gRow = y * w;
    for (let x = 0; x < w; x += 1) {
      const x0 = x > radius ? x - radius : 0;
      const x1 = x + radius + 1 < w ? x + radius + 1 : w;
      const sum = integ[r1 + x1] - integ[r0 + x1] - integ[r1 + x0] + integ[r0 + x0];
      raw[gRow + x] = gray[gRow + x] < sum / (dy * (x1 - x0)) - cOffset ? 255 : 0;
    }
  }
  const eroded = new Uint8Array(h * w);
  for (let y = 0; y < h; y += 1) {
    const y1 = y + 1 < h ? y + 1 : h - 1;
    const r0 = y * w;
    const r1 = y1 * w;
    for (let x = 0; x < w; x += 1) {
      const x1 = x + 1 < w ? x + 1 : w - 1;
      eroded[r0 + x] = raw[r0 + x] & raw[r0 + x1] & raw[r1 + x] & raw[r1 + x1];
    }
  }
  const dst = new Uint8Array(h * w);
  for (let y = 0; y < h; y += 1) {
    const y0 = y > 0 ? y - 1 : 0;
    const r0 = y0 * w;
    const r1 = y * w;
    for (let x = 0; x < w; x += 1) {
      const x0 = x > 0 ? x - 1 : 0;
      dst[r1 + x] = eroded[r1 + x] | eroded[r1 + x0] | eroded[r0 + x] | eroded[r0 + x0];
    }
  }
  return dst;
}

function ufFind(parent, x) {
  let curr = x;
  while (parent[curr] !== curr) {
    parent[curr] = parent[parent[curr]];
    curr = parent[curr];
  }
  return curr;
}

function ufUnion(parent, a, b) {
  const ra = ufFind(parent, a);
  const rb = ufFind(parent, b);
  if (ra < rb) {
    parent[rb] = ra;
    return ra;
  }
  if (rb < ra) {
    parent[ra] = rb;
    return rb;
  }
  return ra;
}

function connectedGlyphs(binary, h, w) {
  const minH = Math.max(2, h / 400);
  const maxH = h / 18;
  const labels = new Int32Array(h * w);
  const parent = new Int32Array(Math.floor((h * w) / 2) + 4);
  let nextLabel = 1;
  for (let y = 0; y < h; y += 1) {
    const row = y * w;
    const prev = (y - 1) * w;
    for (let x = 0; x < w; x += 1) {
      if (!binary[row + x]) continue;
      let root = 0;
      if (x > 0 && labels[row + x - 1]) root = labels[row + x - 1];
      if (y > 0) {
        if (x > 0 && labels[prev + x - 1]) root = root ? ufUnion(parent, root, labels[prev + x - 1]) : labels[prev + x - 1];
        if (labels[prev + x]) root = root ? ufUnion(parent, root, labels[prev + x]) : labels[prev + x];
        if (x + 1 < w && labels[prev + x + 1]) root = root ? ufUnion(parent, root, labels[prev + x + 1]) : labels[prev + x + 1];
      }
      if (!root) {
        root = nextLabel;
        parent[root] = root;
        nextLabel += 1;
      }
      labels[row + x] = root;
    }
  }
  if (nextLabel === 1) return [];
  const remap = new Int32Array(nextLabel);
  let nComp = 0;
  for (let i = 1; i < nextLabel; i += 1) {
    const r = ufFind(parent, i);
    if (!remap[r]) {
      nComp += 1;
      remap[r] = nComp;
    }
    remap[i] = remap[r];
  }
  const minX = new Int32Array(nComp + 1).fill(w);
  const minY = new Int32Array(nComp + 1).fill(h);
  const maxX = new Int32Array(nComp + 1);
  const maxY = new Int32Array(nComp + 1);
  const area = new Int32Array(nComp + 1);
  const sumX = new Float64Array(nComp + 1);
  const sumY = new Float64Array(nComp + 1);
  for (let y = 0; y < h; y += 1) {
    const row = y * w;
    for (let x = 0; x < w; x += 1) {
      const lbl = labels[row + x];
      if (!lbl) continue;
      const id = remap[lbl];
      if (x < minX[id]) minX[id] = x;
      if (x > maxX[id]) maxX[id] = x;
      if (y < minY[id]) minY[id] = y;
      if (y > maxY[id]) maxY[id] = y;
      area[id] += 1;
      sumX[id] += x;
      sumY[id] += y;
    }
  }
  const boxes = [];
  for (let i = 1; i <= nComp; i += 1) {
    const a = area[i];
    if (a <= 0) continue;
    const bw = maxX[i] - minX[i] + 1;
    const bh = maxY[i] - minY[i] + 1;
    if (bh < minH || bh > maxH || bw > 12 * bh || a < 0.15 * bw * bh) continue;
    boxes.push([minX[i], minY[i], bw, bh, sumX[i] / a, sumY[i] / a]);
  }
  return boxes;
}

function estimateGlyphOrientation(gray, h, w, grid = 33) {
  const binary = binarizeOpen(gray, h, w);
  let gboxes = connectedGlyphs(binary, h, w);
  const nCells = grid * grid;
  let oriC = new Float32Array(nCells);
  let oriS = new Float32Array(nCells);
  let oriW = new Float32Array(nCells);
  if (gboxes.length >= 10) {
    if (gboxes.length > 900) {
      const stepK = Math.max(1, Math.floor(gboxes.length / 900));
      const sub = [];
      for (let i = 0; i < gboxes.length; i += stepK) sub.push(gboxes[i]);
      gboxes = sub;
    }
    gboxes.sort((a, b) => a[4] - b[4]);
    const nG = gboxes.length;
    const cx = new Float32Array(nG);
    const cy = new Float32Array(nG);
    const gh = new Float32Array(nG);
    for (let i = 0; i < nG; i += 1) {
      cx[i] = gboxes[i][4];
      cy[i] = gboxes[i][1] + 0.5 * gboxes[i][3];
      gh[i] = Math.max(gboxes[i][3], 4);
    }
    const maxAng = (48 * Math.PI) / 180;
    const bestD = [Infinity, Infinity, Infinity];
    const bestJ = [-1, -1, -1];
    for (let i = 0; i < nG; i += 1) {
      const cxi = cx[i];
      const cyi = cy[i];
      const ghi = gh[i];
      const minDist = ghi * 0.4;
      const maxDist = ghi * 4.5;
      const limitX = cxi + maxDist;
      const maxHdiff = 0.65 * ghi;
      bestD[0] = Infinity;
      bestD[1] = Infinity;
      bestD[2] = Infinity;
      bestJ[0] = -1;
      bestJ[1] = -1;
      bestJ[2] = -1;
      for (let j = i + 1; j < nG; j += 1) {
        const dx = cx[j] - cxi;
        if (dx > maxDist || cx[j] > limitX) break;
        if (dx <= 0 || Math.abs(gh[j] - ghi) >= maxHdiff) continue;
        const dy = cy[j] - cyi;
        const dist = Math.hypot(dx, dy);
        if (dist <= minDist || dist >= maxDist) continue;
        if (dist < bestD[0]) {
          bestD[2] = bestD[1];
          bestJ[2] = bestJ[1];
          bestD[1] = bestD[0];
          bestJ[1] = bestJ[0];
          bestD[0] = dist;
          bestJ[0] = j;
        } else if (dist < bestD[1]) {
          bestD[2] = bestD[1];
          bestJ[2] = bestJ[1];
          bestD[1] = dist;
          bestJ[1] = j;
        } else if (dist < bestD[2]) {
          bestD[2] = dist;
          bestJ[2] = j;
        }
      }
      for (let k = 0; k < 3; k += 1) {
        const j = bestJ[k];
        if (j < 0) break;
        const ang = Math.atan2(cy[j] - cyi, cx[j] - cxi);
        if (Math.abs(ang) > maxAng) continue;
        const gx = Math.min(grid - 1, Math.max(0, Math.trunc((0.5 * (cxi + cx[j]) / w) * grid)));
        const gy = Math.min(grid - 1, Math.max(0, Math.trunc((0.5 * (cyi + cy[j]) / h) * grid)));
        const wgt = 1 / (1 + bestD[k] / Math.max(ghi, 1));
        const idx = gy * grid + gx;
        oriC[idx] += wgt * Math.cos(2 * ang);
        oriS[idx] += wgt * Math.sin(2 * ang);
        oriW[idx] += wgt;
      }
    }
  }
  oriC = gaussianBlur(oriC, grid, grid, 5, 1.2);
  oriS = gaussianBlur(oriS, grid, grid, 5, 1.2);
  oriW = gaussianBlur(oriW, grid, grid, 5, 1.2);
  const cNorm = new Float32Array(nCells);
  const sNorm = new Float32Array(nCells);
  const conf = new Float32Array(nCells);
  const angMap = new Float32Array(nCells);
  for (let i = 0; i < nCells; i += 1) {
    const mag = Math.hypot(oriC[i], oriS[i]);
    const coh = Math.min(1, Math.max(0, mag / Math.max(oriW[i], 1e-4)));
    conf[i] = Math.min(1, Math.max(0, oriW[i] / 1.5)) * coh * coh;
    const inv = 1 / Math.max(mag, 1e-6);
    cNorm[i] = oriC[i] * inv;
    sNorm[i] = oriS[i] * inv;
    angMap[i] = 0.5 * Math.atan2(sNorm[i], cNorm[i]);
  }
  const [gxA, gyA] = sobelXY(angMap, grid, grid);
  const crease = new Float32Array(nCells);
  for (let i = 0; i < nCells; i += 1) crease[i] = Math.min(1, Math.hypot(gxA[i], gyA[i]) * 2.5);
  return { cNorm, sNorm, conf, crease };
}

export function fusePhysWithGlyphs(image, flow, phys, margin = 0.12, glyphWeight = 0.85, confThresh = 0.50) {
  const gray640 = warpGray(image, flow, 640, 640);
  const { cNorm, sNorm, conf: confG, crease: crG } = estimateGlyphOrientation(gray640, 640, 640, 33);
  const size = flow.width;
  const pad = Math.round(margin * (size - 1));
  const full = size + 2 * pad;
  const p0 = pad / (full - 1);
  const p1 = (pad + size - 1) / (full - 1);
  const oh = phys.orient.height;
  const ow = phys.orient.width;
  const x0 = Math.round(p0 * (ow - 1));
  const x1 = Math.round(p1 * (ow - 1)) + 1;
  const y0 = Math.round(p0 * (oh - 1));
  const y1 = Math.round(p1 * (oh - 1)) + 1;
  const iw = Math.max(2, x1 - x0);
  const ih = Math.max(2, y1 - y0);

  const n = oh * ow;
  const oriFullC = new Float32Array(n).fill(1);
  const oriFullS = new Float32Array(n);
  const confFull = new Float32Array(n);
  const crFull = new Float32Array(n);
  const rC = resizeFloat2D(cNorm, 33, 33, ih, iw, false);
  const rS = resizeFloat2D(sNorm, 33, 33, ih, iw, false);
  const rConf = resizeFloat2D(confG, 33, 33, ih, iw, false);
  const rCr = resizeFloat2D(crG, 33, 33, ih, iw, false);
  for (let y = 0; y < ih && y0 + y < oh; y += 1) {
    const dstRow = (y0 + y) * ow + x0;
    const srcRow = y * iw;
    for (let x = 0; x < iw && x0 + x < ow; x += 1) {
      oriFullC[dstRow + x] = rC[srcRow + x];
      oriFullS[dstRow + x] = rS[srcRow + x];
      confFull[dstRow + x] = rConf[srcRow + x];
      crFull[dstRow + x] = rCr[srcRow + x];
    }
  }
  const paperM = phys.paperProb.height !== oh || phys.paperProb.width !== ow
    ? resizeFloat2D(phys.paperProb.data, phys.paperProb.height, phys.paperProb.width, oh, ow, true)
    : phys.paperProb.data;
  const occM = phys.occProb.height !== oh || phys.occProb.width !== ow
    ? resizeFloat2D(phys.occProb.data, phys.occProb.height, phys.occProb.width, oh, ow, true)
    : phys.occProb.data;

  const outOrient = phys.orient.data.slice();
  const outConf = phys.orientConf.data.slice();
  const outCrease = phys.crease.data.slice();
  const tiltBoost = new Float32Array(n);
  const radToDeg = 180 / Math.PI;
  for (let i = 0; i < n; i += 1) {
    const gate = paperM[i] > 0.65 && occM[i] < 0.25 && confFull[i] >= confThresh;
    if (!gate) continue;
    const tiltDeg = Math.abs(0.5 * Math.atan2(oriFullS[i], oriFullC[i])) * radToDeg;
    if (tiltDeg > 6.0) {
      tiltBoost[i] = Math.min(1, Math.max(0, (tiltDeg - 6.0) / 14.0)) * confFull[i];
    }
    const wg = glyphWeight * confFull[i];
    const wn = Math.max(phys.orientConf.data[i], 0.15) * (tiltDeg > 8.0 ? 0.35 : 1.0);
    const bc = wn * phys.orient.data[i] + wg * oriFullC[i];
    const bs = wn * phys.orient.data[n + i] + wg * oriFullS[i];
    const mag = Math.hypot(bc, bs);
    if (mag > 1e-4) {
      outOrient[i] = bc / mag;
      outOrient[n + i] = bs / mag;
    }
    outConf[i] = Math.max(outConf[i], confFull[i] * paperM[i] * (1 - occM[i]));
    outCrease[i] = Math.max(outCrease[i], crFull[i] * 0.70);
  }
  return {
    ...phys,
    orient: { data: outOrient, height: oh, width: ow },
    orientConf: { data: outConf, height: oh, width: ow },
    crease: { data: outCrease, height: oh, width: ow },
    tiltBoost: { data: tiltBoost, height: oh, width: ow },
  };
}

function addEq1(band, rhs, stride, c0, b, w) {
  const ww = w > 1e-8 ? w : 1e-8;
  band[c0 * stride] += ww;
  rhs[c0] += ww * b;
}

function addEq2Diff(band, rhs, stride, c0, c1, b, w) {
  const ww = w > 1e-8 ? w : 1e-8;
  band[c0 * stride] += ww;
  band[c1 * stride] += ww;
  const lo = c0 < c1 ? c0 : c1;
  const hi = c0 < c1 ? c1 : c0;
  band[lo * stride + (hi - lo)] -= ww;
  rhs[c0] += ww * b;
  rhs[c1] -= ww * b;
}

function addEq3Smooth(band, stride, c0, c1, c2, w) {
  const ww = w > 1e-8 ? w : 1e-8;
  band[c0 * stride] += ww;
  band[c1 * stride] += 4 * ww;
  band[c2 * stride] += ww;
  band[c0 * stride + (c1 - c0)] -= 2 * ww;
  band[c0 * stride + (c2 - c0)] += ww;
  band[c1 * stride + (c2 - c1)] -= 2 * ww;
}

function addEq4Orient(band, stride, c0, c1, c2, c3, nx, ny, w) {
  const ww = w > 1e-8 ? w : 1e-8;
  const cols = [c0, c1, c2, c3];
  const vals = [nx, -nx, ny, -ny];
  for (let a = 0; a < 4; a += 1) {
    const ca = cols[a];
    const wva = ww * vals[a];
    band[ca * stride] += wva * vals[a];
    for (let b = a + 1; b < 4; b += 1) {
      const cb = cols[b];
      const lo = ca < cb ? ca : cb;
      const hi = ca < cb ? cb : ca;
      band[lo * stride + (hi - lo)] += wva * vals[b];
    }
  }
}

export function solveBandedSpd(ab, b, n, stride) {
  const bw = stride - 1;
  for (let j = 0; j < n; j += 1) {
    const colBase = j * stride;
    let diag = ab[colBase];
    if (diag <= 1e-15) diag = 1e-15;
    const ljj = Math.sqrt(diag);
    ab[colBase] = ljj;
    const inv = 1 / ljj;
    const m = Math.min(bw, n - 1 - j);
    for (let k = 1; k <= m; k += 1) ab[colBase + k] *= inv;
    for (let k = 1; k <= m; k += 1) {
      const ljk = ab[colBase + k];
      if (ljk === 0) continue;
      const dstBase = (j + k) * stride;
      const srcBase = colBase + k;
      const len = m - k + 1;
      for (let p = 0; p < len; p += 1) ab[dstBase + p] -= ljk * ab[srcBase + p];
    }
  }
  for (let j = 0; j < n; j += 1) {
    const colBase = j * stride;
    const yj = b[j] / ab[colBase];
    b[j] = yj;
    const m = Math.min(bw, n - 1 - j);
    for (let k = 1; k <= m; k += 1) b[j + k] -= ab[colBase + k] * yj;
  }
  for (let j = n - 1; j >= 0; j -= 1) {
    const colBase = j * stride;
    let sum = b[j];
    const m = Math.min(bw, n - 1 - j);
    for (let k = 1; k <= m; k += 1) sum -= ab[colBase + k] * b[j + k];
    b[j] = sum / ab[colBase];
  }
}

function sampleSingleAtQ(plane, h, w, qx, qy, count) {
  const mx = new Float32Array(count);
  const my = new Float32Array(count);
  const sw = w - 1;
  const sh = h - 1;
  for (let i = 0; i < count; i += 1) {
    const x = qx[i] * sw;
    const y = qy[i] * sh;
    mx[i] = x < 0 ? 0 : (x > sw ? sw : x);
    my[i] = y < 0 ? 0 : (y > sh ? sh : y);
  }
  return remapFloat2D(plane, h, w, mx, my, count);
}

function percentile(values, q) {
  const sorted = Float32Array.from(values).sort();
  const pos = (q / 100) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export function solvePhysics(flow, phys, {
  margin = 0.12,
  grid = 29,
  iters = 3,
  w_anchor: wAnchor = 0.8,
  w_smooth: wSmooth = 8.0,
  w_boundary: wBoundary = 220.0,
  w_boundary_far: wBoundaryFar = 6000.0,
  boundary_deadzone: boundaryDeadzone = 0.010,
  w_orient: wOrient = 22.0,
  w_orient_v: wOrientV = 10.0,
  w_isometry: wIsometry = 15.0,
  max_boundary_snap: maxBoundarySnap = 0.16,
} = {}) {
  const size = flow.width;
  const pad = Math.round(margin * (size - 1));
  const full = size + 2 * pad;
  const p0 = pad / (full - 1);
  const p1 = (pad + size - 1) / (full - 1);
  const span = p1 - p0;
  const n = grid * grid;
  const numVars = 2 * n;
  const bw = 4 * grid;
  const stride = bw + 1;
  const scale = (grid - 1) / Math.max(span, 1e-4);

  const qx = new Float32Array(n);
  const qy = new Float32Array(n);
  const initX = new Float32Array(n);
  const initY = new Float32Array(n);
  for (let r = 0; r < grid; r += 1) {
    const v = p0 + (span * r) / (grid - 1);
    for (let c = 0; c < grid; c += 1) {
      const idx = r * grid + c;
      const u = p0 + (span * c) / (grid - 1);
      qx[idx] = u;
      qy[idx] = v;
      initX[idx] = u;
      initY[idx] = v;
    }
  }

  const padded = extrapolate(flow, pad);
  const ph = phys.paperProb.height;
  const pw = phys.paperProb.width;
  const [gxp, gyp] = alignedGrid(ph, full);
  const padPlane = full * full;
  const vfx = remapFloat2D(padded.data.subarray(0, padPlane), full, full, gxp, gyp, ph * pw);
  const vfy = remapFloat2D(padded.data.subarray(padPlane, 2 * padPlane), full, full, gxp, gyp, ph * pw);
  const paperProb = new Float32Array(ph * pw);
  for (let i = 0; i < ph * pw; i += 1) {
    const inside = vfx[i] >= -0.002 && vfx[i] <= 1.002 && vfy[i] >= -0.002 && vfy[i] <= 1.002;
    paperProb[i] = inside ? phys.paperProb.data[i] : 0;
  }

  const nearInfo = boundaryNearestMap(paperProb, ph, pw);
  const silCurv = nearInfo ? computeContourCurvatureMap(paperProb, ph, pw) : null;

  const oh = phys.orient.height;
  const ow = phys.orient.width;
  const oPlane = oh * ow;
  const occH = phys.occProb.height;
  const occW = phys.occProb.width;

  const band = new Float64Array(numVars * stride);
  const rhs = new Float64Array(numVars);
  const borderBend = new Float32Array(n);
  const dets = new Float32Array((grid - 1) * (grid - 1));
  const rowRx = new Float64Array(grid - 1);
  const colRy = new Float64Array(grid - 1);

  for (let iter = 0; iter < iters; iter += 1) {
    band.fill(0);
    rhs.fill(0);
    borderBend.fill(0);

    const occV = sampleSingleAtQ(phys.occProb.data, occH, occW, qx, qy, n);
    const oriC = sampleSingleAtQ(phys.orient.data.subarray(0, oPlane), oh, ow, qx, qy, n);
    const oriS = sampleSingleAtQ(phys.orient.data.subarray(oPlane, 2 * oPlane), oh, ow, qx, qy, n);
    const orivC = phys.orientV ? sampleSingleAtQ(phys.orientV.data.subarray(0, oPlane), oh, ow, qx, qy, n) : null;
    const orivS = phys.orientV ? sampleSingleAtQ(phys.orientV.data.subarray(oPlane, 2 * oPlane), oh, ow, qx, qy, n) : null;
    const ocfQ = sampleSingleAtQ(phys.orientConf.data, oh, ow, qx, qy, n);
    const lsX = sampleSingleAtQ(phys.logStretch.data.subarray(0, oPlane), oh, ow, qx, qy, n);
    const lsY = sampleSingleAtQ(phys.logStretch.data.subarray(oPlane, 2 * oPlane), oh, ow, qx, qy, n);
    const crQ = sampleSingleAtQ(phys.crease.data, oh, ow, qx, qy, n);
    const tbQ = phys.tiltBoost ? sampleSingleAtQ(phys.tiltBoost.data, oh, ow, qx, qy, n) : new Float32Array(n);
    const crW = new Float32Array(n);
    for (let i = 0; i < n; i += 1) crW[i] = Math.exp(-3.5 * Math.min(1, Math.max(0, crQ[i])));

    for (let r = 0; r < grid; r += 1) {
      for (let c = 0; c < grid; c += 1) {
        const idx = r * grid + c;
        const isBorder = r === 0 || r === grid - 1 || c === 0 || c === grid - 1;
        let wa = wAnchor;
        if (nearInfo && isBorder && occV[idx] < 0.25) wa = wAnchor * 0.20;
        if (!isBorder) wa = wAnchor * 0.40;
        if (phys.tiltBoost) wa *= Math.min(1, Math.max(0.12, 1 - 0.85 * tbQ[idx]));
        const vx = idx * 2;
        addEq1(band, rhs, stride, vx, initX[idx], wa);
        addEq1(band, rhs, stride, vx + 1, initY[idx], wa);
      }
    }

    if (nearInfo) {
      const nearX = sampleSingleAtQ(nearInfo.nearX, ph, pw, qx, qy, n);
      const nearY = sampleSingleAtQ(nearInfo.nearY, ph, pw, qx, qy, n);
      const distV = sampleSingleAtQ(nearInfo.distNorm, ph, pw, qx, qy, n);
      const silV = sampleSingleAtQ(silCurv, ph, pw, nearX, nearY, n);
      for (let r = 0; r < grid; r += 1) {
        for (let c = 0; c < grid; c += 1) {
          const isBorder = r === 0 || r === grid - 1 || c === 0 || c === grid - 1;
          if (!isBorder) continue;
          const idx = r * grid + c;
          if (occV[idx] >= 0.25 || distV[idx] > maxBoundarySnap) continue;
          const rampD = Math.min(1, Math.max(0, (distV[idx] - boundaryDeadzone) / 0.020));
          const rampK = Math.min(1, Math.max(0, silV[idx]));
          const ramp = Math.max(rampD, distV[idx] > boundaryDeadzone * 0.5 ? 0.65 * rampK : 0);
          borderBend[idx] = ramp;
          const isCorner = (r === 0 || r === grid - 1) && (c === 0 || c === grid - 1);
          const wb = (wBoundary + wBoundaryFar * ramp) * (isCorner ? 1.5 : 1.0);
          const vx = idx * 2;
          addEq1(band, rhs, stride, vx, nearX[idx], wb);
          addEq1(band, rhs, stride, vx + 1, nearY[idx], wb);
        }
      }
    }

    const sW = wSmooth * (scale * scale * 0.04);
    for (let r = 0; r < grid; r += 1) {
      const topOrBot = r === 0 || r === grid - 1;
      for (let c = 1; c < grid - 1; c += 1) {
        const idx = r * grid + c;
        const relax = topOrBot ? Math.min(1, Math.max(0.15, 1 - 0.85 * borderBend[idx])) : 1;
        const w = sW * crW[idx] * relax;
        const vx0 = (idx - 1) * 2;
        const vx1 = idx * 2;
        const vx2 = (idx + 1) * 2;
        addEq3Smooth(band, stride, vx0, vx1, vx2, w);
        addEq3Smooth(band, stride, vx0 + 1, vx1 + 1, vx2 + 1, w);
      }
    }
    for (let r = 1; r < grid - 1; r += 1) {
      for (let c = 0; c < grid; c += 1) {
        const idx = r * grid + c;
        const leftOrRight = c === 0 || c === grid - 1;
        const relax = leftOrRight ? Math.min(1, Math.max(0.15, 1 - 0.85 * borderBend[idx])) : 1;
        const w = sW * crW[idx] * relax;
        const vx0 = (idx - grid) * 2;
        const vx1 = idx * 2;
        const vx2 = (idx + grid) * 2;
        addEq3Smooth(band, stride, vx0, vx1, vx2, w);
        addEq3Smooth(band, stride, vx0 + 1, vx1 + 1, vx2 + 1, w);
      }
    }

    const scale2 = scale * scale;
    for (let r = 0; r < grid; r += 1) {
      for (let c = 0; c < grid - 1; c += 1) {
        const i0 = r * grid + c;
        const i1 = i0 + 1;
        const conf = 0.5 * (ocfQ[i0] + ocfQ[i1]);
        if (conf < 0.15) continue;
        const theta = 0.5 * Math.atan2(0.5 * (oriS[i0] + oriS[i1]), 0.5 * (oriC[i0] + oriC[i1]));
        const nx = -Math.sin(theta);
        const ny = Math.cos(theta);
        const tbe = 0.5 * (tbQ[i0] + tbQ[i1]);
        const wo = wOrient * conf * (1 + 1.2 * tbe) * scale2;
        addEq4Orient(band, stride, i1 * 2, i0 * 2, i1 * 2 + 1, i0 * 2 + 1, nx, ny, wo);
      }
    }

    if (orivC && wOrientV > 0) {
      for (let r = 0; r < grid - 1; r += 1) {
        for (let c = 0; c < grid; c += 1) {
          const i0 = r * grid + c;
          const i1 = i0 + grid;
          const conf = 0.5 * (ocfQ[i0] + ocfQ[i1]);
          if (conf < 0.15) continue;
          const phi = 0.5 * Math.atan2(0.5 * (orivS[i0] + orivS[i1]), 0.5 * (orivC[i0] + orivC[i1]));
          const nx = -Math.sin(phi);
          const ny = Math.cos(phi);
          const wov = wOrientV * conf * scale2;
          addEq4Orient(band, stride, i1 * 2, i0 * 2, i1 * 2 + 1, i0 * 2 + 1, nx, ny, wov);
        }
      }
    }

    const stepBase = span / (grid - 1);
    const minSpan = stepBase * 4;
    for (let r = 0; r < grid; r += 1) {
      const rowOff = r * grid;
      let sumRx = 0;
      for (let c = 0; c < grid - 1; c += 1) {
        const avg = Math.min(0.8, Math.max(-0.8, 0.5 * (lsX[rowOff + c] + lsX[rowOff + c + 1])));
        rowRx[c] = Math.exp(avg);
        sumRx += rowRx[c];
      }
      const rowSpan = Math.max(qx[rowOff + grid - 1] - qx[rowOff], minSpan);
      const invSum = rowSpan / Math.max(sumRx, 1e-4);
      for (let c = 0; c < grid - 1; c += 1) {
        const i0 = rowOff + c;
        const i1 = i0 + 1;
        const dx = qx[i1] - qx[i0];
        const dy = qy[i1] - qy[i0];
        const ln = Math.sqrt(dx * dx + dy * dy + 1e-10);
        const tgt = rowRx[c] * invSum;
        const w = wIsometry * scale2 * Math.min(crW[i0], crW[i1]);
        addEq2Diff(band, rhs, stride, i1 * 2, i0 * 2, (dx / ln) * tgt, w);
        addEq2Diff(band, rhs, stride, i1 * 2 + 1, i0 * 2 + 1, (dy / ln) * tgt, w);
      }
    }
    for (let c = 0; c < grid; c += 1) {
      let sumRy = 0;
      for (let r = 0; r < grid - 1; r += 1) {
        const i0 = r * grid + c;
        const avg = Math.min(0.8, Math.max(-0.8, 0.5 * (lsY[i0] + lsY[i0 + grid])));
        colRy[r] = Math.exp(avg);
        sumRy += colRy[r];
      }
      const colSpan = Math.max(qy[(grid - 1) * grid + c] - qy[c], minSpan);
      const invSum = colSpan / Math.max(sumRy, 1e-4);
      for (let r = 0; r < grid - 1; r += 1) {
        const i0 = r * grid + c;
        const i1 = i0 + grid;
        const dx = qx[i1] - qx[i0];
        const dy = qy[i1] - qy[i0];
        const ln = Math.sqrt(dx * dx + dy * dy + 1e-10);
        const tgt = colRy[r] * invSum;
        const w = wIsometry * scale2 * Math.min(crW[i0], crW[i1]);
        addEq2Diff(band, rhs, stride, i1 * 2, i0 * 2, (dx / ln) * tgt, w);
        addEq2Diff(band, rhs, stride, i1 * 2 + 1, i0 * 2 + 1, (dy / ln) * tgt, w);
      }
    }

    solveBandedSpd(band, rhs, numVars, stride);

    let dIdx = 0;
    for (let r = 0; r < grid - 1; r += 1) {
      for (let c = 0; c < grid - 1; c += 1) {
        const i00 = (r * grid + c) * 2;
        const i01 = i00 + 2;
        const i10 = i00 + grid * 2;
        const nx00 = Math.min(1, Math.max(0, rhs[i00]));
        const ny00 = Math.min(1, Math.max(0, rhs[i00 + 1]));
        const dx0 = Math.min(1, Math.max(0, rhs[i01])) - nx00;
        const dx1 = Math.min(1, Math.max(0, rhs[i01 + 1])) - ny00;
        const dy0 = Math.min(1, Math.max(0, rhs[i10])) - nx00;
        const dy1 = Math.min(1, Math.max(0, rhs[i10 + 1])) - ny00;
        dets[dIdx] = dx0 * dy1 - dx1 * dy0;
        dIdx += 1;
      }
    }
    const step = percentile(dets, 1) > 0 ? 0.80 : 0.30;
    const invStep = 1 - step;
    for (let i = 0; i < n; i += 1) {
      const nx = Math.min(1, Math.max(0, rhs[i * 2]));
      const ny = Math.min(1, Math.max(0, rhs[i * 2 + 1]));
      qx[i] = step * nx + invStep * qx[i];
      qy[i] = step * ny + invStep * qy[i];
    }
  }

  const dqx = new Float32Array(n);
  const dqy = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    dqx[i] = qx[i] - initX[i];
    dqy[i] = qy[i] - initY[i];
  }
  const [gxu, gyu] = alignedGrid(size, grid);
  const plane = size * size;
  const dqxFull = remapFloat2D(dqx, grid, grid, gxu, gyu, plane);
  const dqyFull = remapFloat2D(dqy, grid, grid, gxu, gyu, plane);
  const mapX = new Float32Array(plane);
  const mapY = new Float32Array(plane);
  const invSize = size > 1 ? 1 / (size - 1) : 0;
  const fullScale = full - 1;
  for (let y = 0; y < size; y += 1) {
    const vf = p0 + span * y * invSize;
    const row = y * size;
    for (let x = 0; x < size; x += 1) {
      const uf = p0 + span * x * invSize;
      const idx = row + x;
      mapX[idx] = (uf + dqxFull[idx]) * fullScale;
      mapY[idx] = (vf + dqyFull[idx]) * fullScale;
    }
  }
  const outX = remapFloat2D(padded.data.subarray(0, padPlane), full, full, mapX, mapY, plane);
  const outY = remapFloat2D(padded.data.subarray(padPlane, 2 * padPlane), full, full, mapX, mapY, plane);
  const outData = new Float32Array(2 * plane);
  outData.set(outX, 0);
  outData.set(outY, plane);
  return createField(2, size, size, outData);
}

const LINEAR_LUT = Float32Array.from({ length: 256 }, (_, v) => {
  const u = v / 255;
  return u <= 0.04045 ? u / 12.92 : ((u + 0.055) / 1.055) ** 2.4;
});

function rgbStripToLab(data, width, x0, y0, sw, sh) {
  const n = sw * sh;
  const lArr = new Float32Array(n);
  const aArr = new Float32Array(n);
  const bArr = new Float32Array(n);
  const eps = 0.008856;
  let k = 0;
  for (let y = y0; y < y0 + sh; y += 1) {
    const row = y * width;
    for (let x = x0; x < x0 + sw; x += 1) {
      const p = (row + x) * 3;
      const r = LINEAR_LUT[data[p]];
      const g = LINEAR_LUT[data[p + 1]];
      const bl = LINEAR_LUT[data[p + 2]];
      const xx = (0.412453 * r + 0.357580 * g + 0.180423 * bl) / 0.950456;
      const yy = 0.212671 * r + 0.715160 * g + 0.072169 * bl;
      const zz = (0.019334 * r + 0.119193 * g + 0.950227 * bl) / 1.088754;
      const fx = xx > eps ? Math.cbrt(xx) : 7.787 * xx + 16 / 116;
      const fy = yy > eps ? Math.cbrt(yy) : 7.787 * yy + 16 / 116;
      const fz = zz > eps ? Math.cbrt(zz) : 7.787 * zz + 16 / 116;
      const ls = yy > eps ? 116 * fy - 16 : 903.3 * yy;
      lArr[k] = ls * 2.55;
      aArr[k] = 500 * (fx - fy) + 128;
      bArr[k] = 200 * (fy - fz) + 128;
      k += 1;
    }
  }
  return [lArr, aArr, bArr];
}

function medianFloat(arr) {
  const s = Float32Array.from(arr).sort();
  const mid = s.length >> 1;
  return s.length % 2 === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

function stdFloat(arr) {
  let mean = 0;
  for (let i = 0; i < arr.length; i += 1) mean += arr[i];
  mean /= arr.length;
  let v = 0;
  for (let i = 0; i < arr.length; i += 1) {
    const d = arr[i] - mean;
    v += d * d;
  }
  return Math.sqrt(v / arr.length);
}

export function isCleanFlatScan(image) {
  const im = resizeRgb(image, 512, 512, Math.max(image.width, image.height) > 512);
  const b = 10;
  const strips = [
    rgbStripToLab(im.data, 512, 0, 0, 512, b),
    rgbStripToLab(im.data, 512, 0, 512 - b, 512, b),
    rgbStripToLab(im.data, 512, 0, 0, b, 512),
    rgbStripToLab(im.data, 512, 512 - b, 0, b, 512),
  ];
  const total = strips.reduce((acc, s) => acc + s[0].length, 0);
  const allL = new Float32Array(total);
  const allA = new Float32Array(total);
  const allB = new Float32Array(total);
  let off = 0;
  for (const [l, a, bl] of strips) {
    allL.set(l, off);
    allA.set(a, off);
    allB.set(bl, off);
    off += l.length;
  }
  const borderStd = (stdFloat(allL) + stdFloat(allA) + stdFloat(allB)) / 3;
  if (borderStd >= 5.0) return false;
  if (medianFloat(allL) <= 52.0) return false;
  const meds = strips.map(([l, a, bl]) => [medianFloat(l), medianFloat(a), medianFloat(bl)]);
  let sideSpread = 0;
  for (let i = 0; i < meds.length; i += 1) {
    for (let j = i + 1; j < meds.length; j += 1) {
      const d = Math.hypot(meds[i][0] - meds[j][0], meds[i][1] - meds[j][1], meds[i][2] - meds[j][2]);
      if (d > sideSpread) sideSpread = d;
    }
  }
  if (sideSpread >= 5.5) return false;

  const b2 = b + 2;
  const stripGray = (x0, y0, sw, sh) => {
    const out = new Float32Array(sw * sh);
    let k = 0;
    for (let y = y0; y < y0 + sh; y += 1) {
      const row = y * 512;
      for (let x = x0; x < x0 + sw; x += 1) {
        const p = (row + x) * 3;
        out[k] = (im.data[p] * 9798 + im.data[p + 1] * 19235 + im.data[p + 2] * 3735 + 16384) >> 15;
        k += 1;
      }
    }
    return out;
  };
  let edgeSum = 0;
  let edgeCount = 0;
  const boxes = [
    [0, 0, 512, b2, 0, 0, 512, b],
    [0, 512 - b2, 512, b2, 0, 2, 512, b],
    [0, 0, b2, 512, 0, 0, b, 512],
    [512 - b2, 0, b2, 512, 2, 0, b, 512],
  ];
  for (const [x0, y0, sw, sh, kx0, ky0, kw, kh] of boxes) {
    const g = stripGray(x0, y0, sw, sh);
    const [gx, gy] = sobelXY(g, sh, sw);
    for (let y = ky0; y < ky0 + kh; y += 1) {
      for (let x = kx0; x < kx0 + kw; x += 1) {
        const idx = y * sw + x;
        edgeSum += Math.hypot(gx[idx], gy[idx]);
        edgeCount += 1;
      }
    }
  }
  if (edgeSum / edgeCount >= 9.0) return false;

  const gray512 = rgbToGray(im);
  const { cNorm, sNorm, conf } = estimateGlyphOrientation(gray512, 512, 512, 33);
  const angles = [];
  const radToDeg = 180 / Math.PI;
  for (let i = 0; i < conf.length; i += 1) {
    if (conf[i] > 0.35) angles.push(0.5 * Math.atan2(sNorm[i], cNorm[i]) * radToDeg);
  }
  if (angles.length >= 10) {
    const arr = Float32Array.from(angles);
    if (Math.abs(medianFloat(arr)) > 1.8 || stdFloat(arr) > 3.2) return false;
  }
  return true;
}

export function applyFlatFullframeGuard(flow, phys, margin = 0.12) {
  const { data: p, height: h, width: w } = phys.paperProb;
  const s = flow.width;
  const pad = Math.round(margin * (s - 1));
  const full = s + 2 * pad;
  const p0 = pad / (full - 1);
  const p1 = (pad + s - 1) / (full - 1);
  const x0 = Math.round(p0 * (w - 1));
  const x1 = Math.round(p1 * (w - 1));
  const y0 = Math.round(p0 * (h - 1));
  const y1 = Math.round(p1 * (h - 1));
  let insideSum = 0;
  let total = 0;
  for (let y = y0; y <= y1; y += 1) {
    const row = y * w;
    for (let x = x0; x <= x1; x += 1) {
      if (p[row + x] > 0.5) insideSum += 1;
      total += 1;
    }
  }
  const innerCov = insideSum / Math.max(total, 1);

  const idFlow = identityFlow(s);
  const plane = s * s;
  let bestEpe = Infinity;
  let bestRot = 0;
  let bestField = flow;
  for (let turns = 0; turns < 4; turns += 1) {
    const rot = rot90(flow, turns);
    let sum = 0;
    for (let i = 0; i < plane; i += 1) {
      const dx = rot.data[i] - idFlow.data[i];
      const dy = rot.data[plane + i] - idFlow.data[plane + i];
      sum += Math.hypot(dx, dy);
    }
    const epe = (sum / plane) * s;
    if (epe < bestEpe) {
      bestEpe = epe;
      bestRot = turns;
      bestField = rot;
    }
  }

  const leftCol = new Float32Array(s);
  const rightCol = new Float32Array(s);
  const topRow = new Float32Array(s);
  const botRow = new Float32Array(s);
  for (let i = 0; i < s; i += 1) {
    leftCol[i] = bestField.data[i * s];
    rightCol[i] = bestField.data[i * s + s - 1];
    topRow[i] = bestField.data[plane + i];
    botRow[i] = bestField.data[plane + (s - 1) * s + i];
  }
  const lIn = medianFloat(leftCol);
  const rIn = 1 - medianFloat(rightCol);
  const tIn = medianFloat(topRow);
  const bIn = 1 - medianFloat(botRow);

  let cxSum = 0;
  for (let y = 0; y < s; y += 1) {
    const row = y * s;
    for (let x = 1; x < s - 1; x += 1) {
      const ddx = bestField.data[row + x + 1] - 2 * bestField.data[row + x] + bestField.data[row + x - 1];
      const ddy = bestField.data[plane + row + x + 1] - 2 * bestField.data[plane + row + x] + bestField.data[plane + row + x - 1];
      cxSum += Math.hypot(ddx, ddy);
    }
  }
  let cySum = 0;
  for (let y = 1; y < s - 1; y += 1) {
    const rPrev = (y - 1) * s;
    const rCur = y * s;
    const rNext = (y + 1) * s;
    for (let x = 0; x < s; x += 1) {
      const ddx = bestField.data[rNext + x] - 2 * bestField.data[rCur + x] + bestField.data[rPrev + x];
      const ddy = bestField.data[plane + rNext + x] - 2 * bestField.data[plane + rCur + x] + bestField.data[plane + rPrev + x];
      cySum += Math.hypot(ddx, ddy);
    }
  }
  const curv = (cxSum / (s * (s - 2)) + cySum / ((s - 2) * s)) * s;

  if (innerCov > 0.965 && bestEpe < 14.0 && Math.max(Math.abs(lIn), Math.abs(rIn), Math.abs(tIn), Math.abs(bIn)) < 0.040 && curv < 0.30) {
    return { flow: rot90(idFlow, (4 - bestRot) % 4), guarded: true };
  }
  return { flow, guarded: false };
}
