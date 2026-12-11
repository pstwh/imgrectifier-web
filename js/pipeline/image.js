export const MEAN = [0.485, 0.456, 0.406];
export const STD = [0.229, 0.224, 0.225];
const UNIT = Math.fround(1 / 255);
export const BYTE_TO_UNIT = Float32Array.from({ length: 256 }, (_, value) => value / 255);
const BYTE_TIMES_UNIT = Float32Array.from({ length: 256 }, (_, value) => value * UNIT);

export function isByteImage(image) {
  return image.data instanceof Uint8Array || image.data instanceof Uint8ClampedArray;
}

export function fromRGBA(rgba, width, height) {
  const data = new Uint8Array(width * height * 3);
  for (let source = 0, target = 0; target < data.length; source += 4, target += 3) {
    data[target] = rgba[source];
    data[target + 1] = rgba[source + 1];
    data[target + 2] = rgba[source + 2];
  }
  return { width, height, data };
}

export function toRGBA(image) {
  const { width, height, data } = image;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const unit = !isByteImage(image);
  for (let source = 0, target = 0; source < data.length; source += 3, target += 4) {
    if (unit) {
      rgba[target] = Math.floor(Math.min(Math.max(data[source], 0), 1) * 255);
      rgba[target + 1] = Math.floor(Math.min(Math.max(data[source + 1], 0), 1) * 255);
      rgba[target + 2] = Math.floor(Math.min(Math.max(data[source + 2], 0), 1) * 255);
    } else {
      rgba[target] = data[source];
      rgba[target + 1] = data[source + 1];
      rgba[target + 2] = data[source + 2];
    }
    rgba[target + 3] = 255;
  }
  return rgba;
}

export function rgbToGray(image) {
  const { width, height, data } = image;
  const count = width * height;
  const gray = new Uint8Array(count);
  for (let i = 0, p = 0; i < count; i += 1, p += 3) {
    gray[i] = (data[p] * 9798 + data[p + 1] * 19235 + data[p + 2] * 3735 + 16384) >> 15;
  }
  return gray;
}

export function rgbToNchwUnit(image) {
  const { width, height, data } = image;
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  const plane2 = 2 * plane;
  for (let i = 0, p = 0; i < plane; i += 1, p += 3) {
    out[i] = BYTE_TO_UNIT[data[p]];
    out[plane + i] = BYTE_TO_UNIT[data[p + 1]];
    out[plane2 + i] = BYTE_TO_UNIT[data[p + 2]];
  }
  return out;
}

function alignedTaps(count, scale, size, offset, limit) {
  const lower = new Int32Array(count);
  const upper = new Int32Array(count);
  const fraction = new Float64Array(count);
  for (let index = 0; index < count; index += 1) {
    const position = Math.fround(scale * index);
    let base = Math.trunc(position);
    if (base < 0) base = 0;
    if (base > size - 1) base = size - 1;
    const next = base < size - 1 ? base + 1 : base;
    lower[index] = Math.min(Math.max(offset + base, 0), limit - 1);
    upper[index] = Math.min(Math.max(offset + next, 0), limit - 1);
    fraction[index] = position - base;
  }
  return { lower, upper, fraction };
}

export function modelInput(image, box = null, size = 448) {
  const { width, height } = image;
  const bytes = isByteImage(image) ? image.data : null;
  const pixels = bytes ? null : image.data;
  const [x0, y0, x1, y1] = box ?? [0, 0, width - 1, height - 1];
  const regionW = x1 - x0 + 1;
  const regionH = y1 - y0 + 1;
  const scaleX = size > 1 ? Math.fround((regionW - 1) / (size - 1)) : 0;
  const scaleY = size > 1 ? Math.fround((regionH - 1) / (size - 1)) : 0;
  const columns = alignedTaps(size, scaleX, regionW, x0, width);
  const rows = alignedTaps(size, scaleY, regionH, y0, height);
  const plane = size * size;
  const output = new Float32Array(3 * plane);
  const fround = Math.fround;
  for (let i = 0; i < size; i += 1) {
    const top = rows.lower[i] * width * 3;
    const bottom = rows.upper[i] * width * 3;
    const wy = rows.fraction[i];
    const row = i * size;
    for (let j = 0; j < size; j += 1) {
      const wx = columns.fraction[j];
      const left = columns.lower[j] * 3;
      const right = columns.upper[j] * 3;
      for (let channel = 0; channel < 3; channel += 1) {
        let a;
        let b;
        let c;
        let d;
        if (bytes) {
          a = BYTE_TIMES_UNIT[bytes[top + left + channel]];
          b = BYTE_TIMES_UNIT[bytes[top + right + channel]];
          c = BYTE_TIMES_UNIT[bytes[bottom + left + channel]];
          d = BYTE_TIMES_UNIT[bytes[bottom + right + channel]];
        } else {
          a = pixels[top + left + channel];
          b = pixels[top + right + channel];
          c = pixels[bottom + left + channel];
          d = pixels[bottom + right + channel];
        }
        const upperValue = fround((1 - wx) * a + wx * b);
        const lowerValue = fround((1 - wx) * c + wx * d);
        const value = fround((1 - wy) * upperValue + wy * lowerValue);
        output[channel * plane + row + j] = (value - MEAN[channel]) / STD[channel];
      }
    }
  }
  return output;
}

export function unwarpBytes(image, field, outH, outW, fill = 255) {
  const { width, height, data } = image;
  const flowH = field.height;
  const flowW = field.width;
  const fieldData = field.data;
  const offsetY = flowH * flowW;
  const scaleY = outH > 1 ? Math.fround((flowH - 1) / (outH - 1)) : 0;
  const scaleX = outW > 1 ? Math.fround((flowW - 1) / (outW - 1)) : 0;
  const columns = alignedTaps(outW, scaleX, flowW, 0, flowW);
  const rows = alignedTaps(outH, scaleY, flowH, 0, flowH);
  const rgb = new Uint8Array(outH * outW * 3);
  const inside = new Uint8Array(outH * outW);
  const maxX = width - 1;
  const maxY = height - 1;
  for (let i = 0; i < outH; i += 1) {
    const top = rows.lower[i] * flowW;
    const bottom = rows.upper[i] * flowW;
    const wy = rows.fraction[i];
    const iwy = 1 - wy;
    const rowOut = i * outW;
    for (let j = 0; j < outW; j += 1) {
      const wx = columns.fraction[j];
      const iwx = 1 - wx;
      const a = top + columns.lower[j];
      const b = top + columns.upper[j];
      const c = bottom + columns.lower[j];
      const d = bottom + columns.upper[j];
      const u = iwy * (iwx * fieldData[a] + wx * fieldData[b]) + wy * (iwx * fieldData[c] + wx * fieldData[d]);
      const v = iwy * (iwx * fieldData[offsetY + a] + wx * fieldData[offsetY + b])
        + wy * (iwx * fieldData[offsetY + c] + wx * fieldData[offsetY + d]);
      const pixel = rowOut + j;
      const target = pixel * 3;
      if (u >= 0 && u <= 1 && v >= 0 && v <= 1) {
        inside[pixel] = 1;
        const px = u * maxX;
        const py = v * maxY;
        const x0 = px >= maxX ? maxX : Math.trunc(px);
        const y0 = py >= maxY ? maxY : Math.trunc(py);
        const x1 = x0 < maxX ? x0 + 1 : x0;
        const y1 = y0 < maxY ? y0 + 1 : y0;
        const tx = px - x0;
        const ty = py - y0;
        const itx = 1 - tx;
        const ity = 1 - ty;
        const p00 = (y0 * width + x0) * 3;
        const p01 = (y0 * width + x1) * 3;
        const p10 = (y1 * width + x0) * 3;
        const p11 = (y1 * width + x1) * 3;
        const r = ity * (itx * data[p00] + tx * data[p01]) + ty * (itx * data[p10] + tx * data[p11]);
        const g = ity * (itx * data[p00 + 1] + tx * data[p01 + 1]) + ty * (itx * data[p10 + 1] + tx * data[p11 + 1]);
        const bl = ity * (itx * data[p00 + 2] + tx * data[p01 + 2]) + ty * (itx * data[p10 + 2] + tx * data[p11 + 2]);
        rgb[target] = r >= 254.5 ? 255 : (r <= 0 ? 0 : Math.trunc(r + 0.5));
        rgb[target + 1] = g >= 254.5 ? 255 : (g <= 0 ? 0 : Math.trunc(g + 0.5));
        rgb[target + 2] = bl >= 254.5 ? 255 : (bl <= 0 ? 0 : Math.trunc(bl + 0.5));
      } else {
        inside[pixel] = 0;
        rgb[target] = fill;
        rgb[target + 1] = fill;
        rgb[target + 2] = fill;
      }
    }
  }
  return { image: { width: outW, height: outH, data: rgb }, inside };
}

export function warpGray(image, field, outH, outW) {
  const { width, height, data } = image;
  const flowH = field.height;
  const flowW = field.width;
  const fieldData = field.data;
  const offsetY = flowH * flowW;
  const scaleY = outH > 1 ? Math.fround((flowH - 1) / (outH - 1)) : 0;
  const scaleX = outW > 1 ? Math.fround((flowW - 1) / (outW - 1)) : 0;
  const columns = alignedTaps(outW, scaleX, flowW, 0, flowW);
  const rows = alignedTaps(outH, scaleY, flowH, 0, flowH);
  const gray = new Uint8Array(outH * outW);
  const maxX = width - 1;
  const maxY = height - 1;
  for (let i = 0; i < outH; i += 1) {
    const top = rows.lower[i] * flowW;
    const bottom = rows.upper[i] * flowW;
    const wy = rows.fraction[i];
    const iwy = 1 - wy;
    const rowOut = i * outW;
    for (let j = 0; j < outW; j += 1) {
      const wx = columns.fraction[j];
      const iwx = 1 - wx;
      const a = top + columns.lower[j];
      const b = top + columns.upper[j];
      const c = bottom + columns.lower[j];
      const d = bottom + columns.upper[j];
      let u = iwy * (iwx * fieldData[a] + wx * fieldData[b]) + wy * (iwx * fieldData[c] + wx * fieldData[d]);
      let v = iwy * (iwx * fieldData[offsetY + a] + wx * fieldData[offsetY + b])
        + wy * (iwx * fieldData[offsetY + c] + wx * fieldData[offsetY + d]);
      u = u < 0 ? 0 : (u > 1 ? 1 : u);
      v = v < 0 ? 0 : (v > 1 ? 1 : v);
      const px = u * maxX;
      const py = v * maxY;
      const x0 = px >= maxX ? maxX : Math.trunc(px);
      const y0 = py >= maxY ? maxY : Math.trunc(py);
      const x1 = x0 < maxX ? x0 + 1 : x0;
      const y1 = y0 < maxY ? y0 + 1 : y0;
      const tx = px - x0;
      const ty = py - y0;
      const itx = 1 - tx;
      const ity = 1 - ty;
      const p00 = (y0 * width + x0) * 3;
      const p01 = (y0 * width + x1) * 3;
      const p10 = (y1 * width + x0) * 3;
      const p11 = (y1 * width + x1) * 3;
      const r = Math.trunc(ity * (itx * data[p00] + tx * data[p01]) + ty * (itx * data[p10] + tx * data[p11]));
      const g = Math.trunc(ity * (itx * data[p00 + 1] + tx * data[p01 + 1]) + ty * (itx * data[p10 + 1] + tx * data[p11 + 1]));
      const bl = Math.trunc(ity * (itx * data[p00 + 2] + tx * data[p01 + 2]) + ty * (itx * data[p10 + 2] + tx * data[p11 + 2]));
      gray[rowOut + j] = (r * 9798 + g * 19235 + bl * 3735 + 16384) >> 15;
    }
  }
  return gray;
}

export function resizeRgb(image, outH, outW, area = true) {
  const { width: inW, height: inH, data } = image;
  if (inH === outH && inW === outW) return { width: outW, height: outH, data: data.slice() };
  const out = new Uint8Array(outH * outW * 3);
  const scaleY = inH / outH;
  const scaleX = inW / outW;
  if (area && (inH > outH || inW > outW)) {
    const tapStart = new Int32Array(outW + 1);
    const tapX = [];
    const tapW = [];
    for (let dx = 0; dx < outW; dx += 1) {
      const sx0 = dx * scaleX;
      const sx1 = (dx + 1) * scaleX;
      const ix0 = Math.max(0, Math.floor(sx0));
      const ix1 = Math.min(inW, Math.ceil(sx1));
      tapStart[dx] = tapX.length;
      for (let x = ix0; x < ix1; x += 1) {
        const wx = Math.min(x + 1, sx1) - Math.max(x, sx0);
        if (wx <= 0) continue;
        tapX.push(x * 3);
        tapW.push(wx);
      }
    }
    tapStart[outW] = tapX.length;
    const offsets = Int32Array.from(tapX);
    const weights = Float64Array.from(tapW);
    const acc = new Float64Array(outW * 3);
    const wsum = new Float64Array(outW);
    for (let dy = 0; dy < outH; dy += 1) {
      const sy0 = dy * scaleY;
      const sy1 = (dy + 1) * scaleY;
      const iy0 = Math.max(0, Math.floor(sy0));
      const iy1 = Math.min(inH, Math.ceil(sy1));
      acc.fill(0);
      wsum.fill(0);
      for (let y = iy0; y < iy1; y += 1) {
        const wy = Math.min(y + 1, sy1) - Math.max(y, sy0);
        if (wy <= 0) continue;
        const inRow = y * inW * 3;
        for (let dx = 0; dx < outW; dx += 1) {
          const base = dx * 3;
          let r = acc[base];
          let g = acc[base + 1];
          let b = acc[base + 2];
          let total = wsum[dx];
          for (let tap = tapStart[dx]; tap < tapStart[dx + 1]; tap += 1) {
            const w = weights[tap] * wy;
            const p = inRow + offsets[tap];
            total += w;
            r += w * data[p];
            g += w * data[p + 1];
            b += w * data[p + 2];
          }
          acc[base] = r;
          acc[base + 1] = g;
          acc[base + 2] = b;
          wsum[dx] = total;
        }
      }
      const outRow = dy * outW * 3;
      for (let dx = 0; dx < outW; dx += 1) {
        const inv = wsum[dx] > 0 ? 1 / wsum[dx] : 0;
        const base = dx * 3;
        for (let c = 0; c < 3; c += 1) {
          const v = Math.trunc(acc[base + c] * inv + 0.5);
          out[outRow + base + c] = v < 0 ? 0 : (v > 255 ? 255 : v);
        }
      }
    }
    return { width: outW, height: outH, data: out };
  }
  const colX0 = new Int32Array(outW);
  const colX1 = new Int32Array(outW);
  const colW = new Float64Array(outW);
  for (let dx = 0; dx < outW; dx += 1) {
    const fx = (dx + 0.5) * scaleX - 0.5;
    const x0 = Math.floor(fx);
    colW[dx] = fx - x0;
    colX0[dx] = x0 < 0 ? 0 : (x0 >= inW ? inW - 1 : x0);
    colX1[dx] = x0 + 1 < 0 ? 0 : (x0 + 1 >= inW ? inW - 1 : x0 + 1);
  }
  for (let dy = 0; dy < outH; dy += 1) {
    const fy = (dy + 0.5) * scaleY - 0.5;
    let y0 = Math.floor(fy);
    const wy = fy - y0;
    let y1 = y0 + 1;
    y0 = y0 < 0 ? 0 : (y0 >= inH ? inH - 1 : y0);
    y1 = y1 < 0 ? 0 : (y1 >= inH ? inH - 1 : y1);
    const r0 = y0 * inW * 3;
    const r1 = y1 * inW * 3;
    const outRow = dy * outW * 3;
    for (let dx = 0; dx < outW; dx += 1) {
      const wx = colW[dx];
      const p00 = r0 + colX0[dx] * 3;
      const p01 = r0 + colX1[dx] * 3;
      const p10 = r1 + colX0[dx] * 3;
      const p11 = r1 + colX1[dx] * 3;
      for (let c = 0; c < 3; c += 1) {
        const top = (1 - wx) * data[p00 + c] + wx * data[p01 + c];
        const bot = (1 - wx) * data[p10 + c] + wx * data[p11 + c];
        const v = Math.trunc((1 - wy) * top + wy * bot + 0.5);
        out[outRow + dx * 3 + c] = v < 0 ? 0 : (v > 255 ? 255 : v);
      }
    }
  }
  return { width: outW, height: outH, data: out };
}

export function resizeFloat2D(src, inH, inW, outH, outW, area = false) {
  if (inH === outH && inW === outW) return src.slice();
  const out = new Float32Array(outH * outW);
  const scaleY = inH / outH;
  const scaleX = inW / outW;
  if (area && (inH > outH || inW > outW)) {
    for (let dy = 0; dy < outH; dy += 1) {
      const sy0 = dy * scaleY;
      const sy1 = (dy + 1) * scaleY;
      const iy0 = Math.max(0, Math.floor(sy0));
      const iy1 = Math.min(inH, Math.ceil(sy1));
      const outRow = dy * outW;
      for (let dx = 0; dx < outW; dx += 1) {
        const sx0 = dx * scaleX;
        const sx1 = (dx + 1) * scaleX;
        const ix0 = Math.max(0, Math.floor(sx0));
        const ix1 = Math.min(inW, Math.ceil(sx1));
        let acc = 0;
        let wsum = 0;
        for (let y = iy0; y < iy1; y += 1) {
          const wy = Math.min(y + 1, sy1) - Math.max(y, sy0);
          if (wy <= 0) continue;
          const inRow = y * inW;
          for (let x = ix0; x < ix1; x += 1) {
            const wx = Math.min(x + 1, sx1) - Math.max(x, sx0);
            if (wx <= 0) continue;
            const w = wx * wy;
            wsum += w;
            acc += w * src[inRow + x];
          }
        }
        out[outRow + dx] = wsum > 0 ? acc / wsum : 0;
      }
    }
    return out;
  }
  for (let dy = 0; dy < outH; dy += 1) {
    const fy = (dy + 0.5) * scaleY - 0.5;
    let y0 = Math.floor(fy);
    const wy = fy - y0;
    let y1 = y0 + 1;
    y0 = y0 < 0 ? 0 : (y0 >= inH ? inH - 1 : y0);
    y1 = y1 < 0 ? 0 : (y1 >= inH ? inH - 1 : y1);
    const r0 = y0 * inW;
    const r1 = y1 * inW;
    const outRow = dy * outW;
    for (let dx = 0; dx < outW; dx += 1) {
      const fx = (dx + 0.5) * scaleX - 0.5;
      let x0 = Math.floor(fx);
      const wx = fx - x0;
      let x1 = x0 + 1;
      x0 = x0 < 0 ? 0 : (x0 >= inW ? inW - 1 : x0);
      x1 = x1 < 0 ? 0 : (x1 >= inW ? inW - 1 : x1);
      const top = (1 - wx) * src[r0 + x0] + wx * src[r0 + x1];
      const bot = (1 - wx) * src[r1 + x0] + wx * src[r1 + x1];
      out[outRow + dx] = (1 - wy) * top + wy * bot;
    }
  }
  return out;
}

export function remapFloat2D(src, sh, sw, mapX, mapY, count) {
  const out = new Float32Array(count);
  const maxX = sw - 1;
  const maxY = sh - 1;
  for (let i = 0; i < count; i += 1) {
    const px = mapX[i];
    const py = mapY[i];
    let x0;
    let x1;
    let tx;
    if (px <= 0) {
      x0 = 0;
      x1 = 0;
      tx = 0;
    } else if (px >= maxX) {
      x0 = maxX;
      x1 = maxX;
      tx = 0;
    } else {
      x0 = Math.floor(px);
      x1 = x0 + 1;
      tx = px - x0;
    }
    let y0;
    let y1;
    let ty;
    if (py <= 0) {
      y0 = 0;
      y1 = 0;
      ty = 0;
    } else if (py >= maxY) {
      y0 = maxY;
      y1 = maxY;
      ty = 0;
    } else {
      y0 = Math.floor(py);
      y1 = y0 + 1;
      ty = py - y0;
    }
    const r0 = y0 * sw;
    const r1 = y1 * sw;
    const top = (1 - tx) * src[r0 + x0] + tx * src[r0 + x1];
    const bot = (1 - tx) * src[r1 + x0] + tx * src[r1 + x1];
    out[i] = (1 - ty) * top + ty * bot;
  }
  return out;
}

export function cropRgb(image, x0, y0, x1, y1) {
  const { width, data } = image;
  const outW = x1 - x0 + 1;
  const outH = y1 - y0 + 1;
  const out = new Uint8Array(outH * outW * 3);
  const rowBytes = outW * 3;
  for (let y = 0; y < outH; y += 1) {
    const srcStart = ((y0 + y) * width + x0) * 3;
    out.set(data.subarray(srcStart, srcStart + rowBytes), y * rowBytes);
  }
  return { width: outW, height: outH, data: out };
}

export function rotateImage(image, quarterTurnsClockwise) {
  const turns = ((quarterTurnsClockwise % 4) + 4) % 4;
  if (turns === 0) return image;
  const { width, height, data } = image;
  const channels = data.length / (width * height);
  const outW = turns % 2 === 0 ? width : height;
  const outH = turns % 2 === 0 ? height : width;
  const output = new data.constructor(data.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let tx;
      let ty;
      if (turns === 1) {
        tx = height - 1 - y;
        ty = x;
      } else if (turns === 2) {
        tx = width - 1 - x;
        ty = height - 1 - y;
      } else {
        tx = y;
        ty = width - 1 - x;
      }
      const source = (y * width + x) * channels;
      const target = (ty * outW + tx) * channels;
      for (let channel = 0; channel < channels; channel += 1) output[target + channel] = data[source + channel];
    }
  }
  return { width: outW, height: outH, data: output };
}
