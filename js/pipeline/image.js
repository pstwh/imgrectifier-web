export const MEAN = [0.485, 0.456, 0.406];
export const STD = [0.229, 0.224, 0.225];
const UNIT = Math.fround(1 / 255);
const BYTE_TO_UNIT = Float32Array.from({ length: 256 }, (_, value) => value * UNIT);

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
    for (let channel = 0; channel < 3; channel += 1) {
      const value = data[source + channel];
      rgba[target + channel] = unit ? Math.floor(Math.min(Math.max(value, 0), 1) * 255) : value;
    }
    rgba[target + 3] = 255;
  }
  return rgba;
}

export function alignTap(position, size) {
  let index = Math.trunc(position);
  if (index < 0) index = 0;
  if (index > size - 1) index = size - 1;
  return [index, index < size - 1 ? index + 1 : index, position - index];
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
  const pixels = isByteImage(image) ? null : image.data;
  const bytes = pixels ? null : image.data;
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
          a = BYTE_TO_UNIT[bytes[top + left + channel]];
          b = BYTE_TO_UNIT[bytes[top + right + channel]];
          c = BYTE_TO_UNIT[bytes[bottom + left + channel]];
          d = BYTE_TO_UNIT[bytes[bottom + right + channel]];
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

export function warp(image, field, outH, outW) {
  const { width, height, data } = image;
  const lookup = isByteImage(image) ? BYTE_TO_UNIT : null;
  const flowH = field.height;
  const flowW = field.width;
  const fieldData = field.data;
  const offsetY = flowH * flowW;
  const scaleY = outH > 1 ? Math.fround((flowH - 1) / (outH - 1)) : 0;
  const scaleX = outW > 1 ? Math.fround((flowW - 1) / (outW - 1)) : 0;
  const columns = alignedTaps(outW, scaleX, flowW, 0, flowW);
  const rows = alignedTaps(outH, scaleY, flowH, 0, flowH);
  const rgb = new Float32Array(outH * outW * 3);
  const inside = new Uint8Array(outH * outW);
  const maxX = width - 1;
  const maxY = height - 1;
  for (let i = 0; i < outH; i += 1) {
    const top = rows.lower[i] * flowW;
    const bottom = rows.upper[i] * flowW;
    const wy = rows.fraction[i];
    for (let j = 0; j < outW; j += 1) {
      const wx = columns.fraction[j];
      const a = top + columns.lower[j];
      const b = top + columns.upper[j];
      const c = bottom + columns.lower[j];
      const d = bottom + columns.upper[j];
      let u = (1 - wy) * ((1 - wx) * fieldData[a] + wx * fieldData[b]) + wy * ((1 - wx) * fieldData[c] + wx * fieldData[d]);
      let v = (1 - wy) * ((1 - wx) * fieldData[offsetY + a] + wx * fieldData[offsetY + b])
        + wy * ((1 - wx) * fieldData[offsetY + c] + wx * fieldData[offsetY + d]);
      const pixel = i * outW + j;
      inside[pixel] = u >= 0 && u <= 1 && v >= 0 && v <= 1 ? 1 : 0;
      u = u < 0 ? 0 : (u > 1 ? 1 : u);
      v = v < 0 ? 0 : (v > 1 ? 1 : v);
      const px = u * maxX;
      const py = v * maxY;
      const x0 = Math.min(Math.trunc(px), maxX);
      const y0 = Math.min(Math.trunc(py), maxY);
      const x1 = x0 < maxX ? x0 + 1 : x0;
      const y1 = y0 < maxY ? y0 + 1 : y0;
      const tx = px - x0;
      const ty = py - y0;
      const p00 = (y0 * width + x0) * 3;
      const p01 = (y0 * width + x1) * 3;
      const p10 = (y1 * width + x0) * 3;
      const p11 = (y1 * width + x1) * 3;
      const target = pixel * 3;
      for (let channel = 0; channel < 3; channel += 1) {
        const a = lookup ? lookup[data[p00 + channel]] : data[p00 + channel];
        const b = lookup ? lookup[data[p01 + channel]] : data[p01 + channel];
        const c = lookup ? lookup[data[p10 + channel]] : data[p10 + channel];
        const d = lookup ? lookup[data[p11 + channel]] : data[p11 + channel];
        const upper = (1 - tx) * a + tx * b;
        const lower = (1 - tx) * c + tx * d;
        rgb[target + channel] = (1 - ty) * upper + ty * lower;
      }
    }
  }
  return { rgb, inside };
}

export function unwarp(image, field, outH, outW) {
  const { rgb, inside } = warp(image, field, outH, outW);
  for (let pixel = 0; pixel < inside.length; pixel += 1) {
    if (!inside[pixel]) {
      rgb[pixel * 3] = 1;
      rgb[pixel * 3 + 1] = 1;
      rgb[pixel * 3 + 2] = 1;
    }
  }
  return { image: { width: outW, height: outH, data: rgb }, inside };
}

export function roundHalfEven(value) {
  const floor = Math.floor(value);
  const difference = value - floor;
  if (difference > 0.5) return floor + 1;
  if (difference < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

function areaTable(sourceSize, targetSize, scale) {
  const sources = [];
  const targets = [];
  const weights = [];
  const push = (target, source, weight) => {
    targets.push(target);
    sources.push(source);
    weights.push(Math.fround(weight));
  };
  for (let target = 0; target < targetSize; target += 1) {
    const start = target * scale;
    const end = start + scale;
    const cell = Math.min(scale, sourceSize - start);
    let first = Math.ceil(start);
    let last = Math.floor(end);
    last = Math.min(last, sourceSize - 1);
    first = Math.min(first, last);
    if (first - start > 1e-3) push(target, first - 1, (first - start) / cell);
    for (let source = first; source < last; source += 1) push(target, source, 1 / cell);
    if (end - last > 1e-3) push(target, last, Math.min(Math.min(end - last, 1), cell) / cell);
  }
  return { length: sources.length, sources: Int32Array.from(sources), targets: Int32Array.from(targets), weights: Float32Array.from(weights) };
}

function shrinkArea(image, targetW, targetH) {
  const { width, height, data } = image;
  const fround = Math.fround;
  const columns = areaTable(width, targetW, 1 / (targetW / width));
  const rows = areaTable(height, targetH, 1 / (targetH / height));
  const rowLength = targetW * 3;
  const buffer = new Float32Array(rowLength);
  const sums = new Float32Array(rowLength);
  const output = new Uint8Array(targetH * rowLength);
  const flush = (target) => {
    const base = target * rowLength;
    for (let index = 0; index < rowLength; index += 1) {
      const value = roundHalfEven(sums[index]);
      output[base + index] = value < 0 ? 0 : (value > 255 ? 255 : value);
    }
  };
  let previous = rows.targets[0];
  for (let entry = 0; entry < rows.length; entry += 1) {
    const beta = rows.weights[entry];
    const target = rows.targets[entry];
    const row = rows.sources[entry] * width * 3;
    buffer.fill(0);
    for (let tap = 0; tap < columns.length; tap += 1) {
      const source = row + columns.sources[tap] * 3;
      const destination = columns.targets[tap] * 3;
      const alpha = columns.weights[tap];
      buffer[destination] = fround(buffer[destination] + fround(data[source] * alpha));
      buffer[destination + 1] = fround(buffer[destination + 1] + fround(data[source + 1] * alpha));
      buffer[destination + 2] = fround(buffer[destination + 2] + fround(data[source + 2] * alpha));
    }
    if (target !== previous) {
      flush(previous);
      for (let index = 0; index < rowLength; index += 1) sums[index] = fround(beta * buffer[index]);
      previous = target;
    } else {
      for (let index = 0; index < rowLength; index += 1) sums[index] = fround(sums[index] + fround(beta * buffer[index]));
    }
  }
  flush(previous);
  return { width: targetW, height: targetH, data: output };
}

function shrinkBlocks(image, targetW, targetH, blockW, blockH) {
  const { width, data } = image;
  const rowLength = targetW * 3;
  const output = new Uint8Array(targetH * rowLength);
  const inverse = Math.fround(1 / (blockW * blockH));
  const halves = blockW === 2 && blockH === 2;
  for (let y = 0; y < targetH; y += 1) {
    for (let x = 0; x < targetW; x += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        let sum = 0;
        for (let dy = 0; dy < blockH; dy += 1) {
          const row = (y * blockH + dy) * width;
          for (let dx = 0; dx < blockW; dx += 1) sum += data[(row + x * blockW + dx) * 3 + channel];
        }
        const value = halves ? (sum + 2) >> 2 : roundHalfEven(Math.fround(sum * inverse));
        output[y * rowLength + x * 3 + channel] = value > 255 ? 255 : value;
      }
    }
  }
  return { width: targetW, height: targetH, data: output };
}

function zoomAxis(sourceSize, targetSize, clamp) {
  const inverse = targetSize / sourceSize;
  const scale = 1 / inverse;
  const offsets = new Int32Array(targetSize);
  const first = new Int32Array(targetSize);
  const second = new Int32Array(targetSize);
  for (let target = 0; target < targetSize; target += 1) {
    let source = Math.floor(target * scale);
    let fraction = Math.fround((target + 1) - (source + 1) * inverse);
    fraction = fraction <= 0 ? 0 : Math.fround(fraction - Math.floor(fraction));
    if (clamp && source >= sourceSize - 1) {
      fraction = 0;
      source = sourceSize - 1;
    }
    offsets[target] = source;
    first[target] = roundHalfEven(Math.fround(Math.fround(1 - fraction) * 2048));
    second[target] = roundHalfEven(Math.fround(fraction * 2048));
  }
  return { offsets, first, second };
}

function zoomArea(image, targetW, targetH) {
  const { width, height, data } = image;
  const columns = zoomAxis(width, targetW, true);
  const rows = zoomAxis(height, targetH, false);
  const rowLength = targetW * 3;
  const cache = new Map();
  const horizontal = (sourceRow) => {
    const clamped = sourceRow < 0 ? 0 : (sourceRow > height - 1 ? height - 1 : sourceRow);
    if (cache.has(clamped)) return cache.get(clamped);
    const values = new Int32Array(rowLength);
    const base = clamped * width * 3;
    for (let x = 0; x < targetW; x += 1) {
      const left = base + columns.offsets[x] * 3;
      const right = base + Math.min(columns.offsets[x] + 1, width - 1) * 3;
      const a = columns.first[x];
      const b = columns.second[x];
      for (let channel = 0; channel < 3; channel += 1) values[x * 3 + channel] = data[left + channel] * a + data[right + channel] * b;
    }
    if (cache.size > 2) cache.delete(cache.keys().next().value);
    cache.set(clamped, values);
    return values;
  };
  const output = new Uint8Array(targetH * rowLength);
  for (let y = 0; y < targetH; y += 1) {
    const top = horizontal(rows.offsets[y]);
    const bottom = horizontal(rows.offsets[y] + 1);
    const a = rows.first[y];
    const b = rows.second[y];
    const base = y * rowLength;
    for (let index = 0; index < rowLength; index += 1) {
      const value = ((((top[index] >> 4) * a) >> 16) + (((bottom[index] >> 4) * b) >> 16) + 2) >> 2;
      output[base + index] = value < 0 ? 0 : (value > 255 ? 255 : value);
    }
  }
  return { width: targetW, height: targetH, data: output };
}

export function resizeArea(image, targetW, targetH) {
  const { width, height } = image;
  if (targetW > width || targetH > height) return zoomArea(image, targetW, targetH);
  const scaleX = 1 / (targetW / width);
  const scaleY = 1 / (targetH / height);
  const blockW = Math.round(scaleX);
  const blockH = Math.round(scaleY);
  if (Math.abs(scaleX - blockW) < Number.EPSILON && Math.abs(scaleY - blockH) < Number.EPSILON) {
    return shrinkBlocks(image, targetW, targetH, blockW, blockH);
  }
  return shrinkArea(image, targetW, targetH);
}

export function remapTaps(width, height, mapX, mapY) {
  const count = mapX.length;
  const indices = new Int32Array(count * 4);
  const weights = new Float32Array(count * 4);
  const fround = Math.fround;
  const maxX = width - 1;
  const maxY = height - 1;
  const undefinedAt = [];
  for (let index = 0; index < count; index += 1) {
    const x = mapX[index];
    const y = mapY[index];
    if (Number.isNaN(x) || Number.isNaN(y)) undefinedAt.push(index);
    let x0 = Math.floor(x);
    let y0 = Math.floor(y);
    const fx = fround(x - x0);
    const fy = fround(y - y0);
    const gx = fround(1 - fx);
    const gy = fround(1 - fy);
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    x0 = x0 < 0 ? 0 : (x0 > maxX ? maxX : x0);
    x1 = x1 < 0 ? 0 : (x1 > maxX ? maxX : x1);
    y0 = y0 < 0 ? 0 : (y0 > maxY ? maxY : y0);
    y1 = y1 < 0 ? 0 : (y1 > maxY ? maxY : y1);
    const base = index * 4;
    indices[base] = y0 * width + x0;
    indices[base + 1] = y0 * width + x1;
    indices[base + 2] = y1 * width + x0;
    indices[base + 3] = y1 * width + x1;
    weights[base] = gx * gy;
    weights[base + 1] = fx * gy;
    weights[base + 2] = gx * fy;
    weights[base + 3] = fx * fy;
  }
  return { count, indices, weights, undefinedAt };
}

export function gather(source, taps) {
  const { count, indices, weights } = taps;
  const output = new Float32Array(count);
  const fround = Math.fround;
  for (let index = 0, base = 0; index < count; index += 1, base += 4) {
    let value = fround(weights[base] * source[indices[base]]);
    value = fround(value + fround(weights[base + 1] * source[indices[base + 1]]));
    value = fround(value + fround(weights[base + 2] * source[indices[base + 2]]));
    output[index] = fround(value + fround(weights[base + 3] * source[indices[base + 3]]));
  }
  for (const index of taps.undefinedAt) output[index] = 0;
  return output;
}

export function remapPlanes(planes, width, height, mapX, mapY) {
  const taps = remapTaps(width, height, mapX, mapY);
  return planes.map((plane) => gather(plane, taps));
}

export function remapBytes(image, mapX, mapY) {
  const { width, height, data } = image;
  const count = mapX.length;
  const output = new Uint8Array(count * 3);
  const fround = Math.fround;
  const maxX = width - 1;
  const maxY = height - 1;
  for (let index = 0; index < count; index += 1) {
    const x = mapX[index];
    const y = mapY[index];
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const x1 = x0 + 1;
    const y1 = y0 + 1;
    const fx = fround(x - x0);
    const fy = fround(y - y0);
    const gx = fround(1 - fx);
    const gy = fround(1 - fy);
    const inX0 = x0 >= 0 && x0 <= maxX;
    const inX1 = x1 >= 0 && x1 <= maxX;
    const inY0 = y0 >= 0 && y0 <= maxY;
    const inY1 = y1 >= 0 && y1 <= maxY;
    const i00 = inX0 && inY0 ? (y0 * width + x0) * 3 : -1;
    const i01 = inX1 && inY0 ? (y0 * width + x1) * 3 : -1;
    const i10 = inX0 && inY1 ? (y1 * width + x0) * 3 : -1;
    const i11 = inX1 && inY1 ? (y1 * width + x1) * 3 : -1;
    const w00 = fround(gx * gy);
    const w01 = fround(fx * gy);
    const w10 = fround(gx * fy);
    const w11 = fround(fx * fy);
    const target = index * 3;
    for (let channel = 0; channel < 3; channel += 1) {
      let value = 0;
      if (i00 >= 0) value = fround(value + fround(w00 * data[i00 + channel]));
      if (i01 >= 0) value = fround(value + fround(w01 * data[i01 + channel]));
      if (i10 >= 0) value = fround(value + fround(w10 * data[i10 + channel]));
      if (i11 >= 0) value = fround(value + fround(w11 * data[i11 + channel]));
      const rounded = roundHalfEven(value);
      output[target + channel] = rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded);
    }
  }
  return output;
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
