export const SIDE = 17;
export const FLOW_SIZE = 448;
export const QUAD_INDEX = [0, SIDE - 1, SIDE * (SIDE - 1), SIDE * SIDE - 1];

const matrixCache = new Map();

export function createField(channels, height, width, data = null) {
  return { channels, height, width, data: data ?? new Float32Array(channels * height * width) };
}

export function alignedPositions(outSize, inSize) {
  const positions = new Float32Array(outSize);
  if (outSize === 1) return positions;
  const scale = Math.fround((inSize - 1) / (outSize - 1));
  for (let index = 0; index < outSize; index += 1) positions[index] = Math.fround(index * scale);
  return positions;
}

export function linearTaps(outSize, inSize) {
  const positions = alignedPositions(outSize, inSize);
  const lower = new Int32Array(outSize);
  const upper = new Int32Array(outSize);
  const fraction = new Float32Array(outSize);
  for (let index = 0; index < outSize; index += 1) {
    const base = Math.min(Math.max(Math.floor(positions[index]), 0), inSize - 1);
    lower[index] = base;
    upper[index] = base < inSize - 1 ? base + 1 : base;
    fraction[index] = positions[index] - base;
  }
  return { lower, upper, fraction };
}

export function interpolationMatrix(outSize, inSize) {
  const key = `${outSize}:${inSize}`;
  if (!matrixCache.has(key)) {
    const { lower, upper, fraction } = linearTaps(outSize, inSize);
    const matrix = new Float32Array(outSize * inSize);
    for (let row = 0; row < outSize; row += 1) {
      matrix[row * inSize + lower[row]] += 1 - fraction[row];
      matrix[row * inSize + upper[row]] += fraction[row];
    }
    matrixCache.set(key, matrix);
  }
  return matrixCache.get(key);
}

function separable(planes, inH, inW, rows, outH, columns, outW) {
  const output = new Float32Array(planes.length / (inH * inW) * outH * outW);
  const channels = planes.length / (inH * inW);
  const temporary = new Float64Array(outH * inW);
  for (let channel = 0; channel < channels; channel += 1) {
    const source = channel * inH * inW;
    temporary.fill(0);
    for (let out = 0; out < outH; out += 1) {
      for (let h = 0; h < inH; h += 1) {
        const weight = rows[out * inH + h];
        if (weight === 0) continue;
        for (let w = 0; w < inW; w += 1) temporary[out * inW + w] += weight * planes[source + h * inW + w];
      }
    }
    const target = channel * outH * outW;
    for (let out = 0; out < outH; out += 1) {
      for (let p = 0; p < outW; p += 1) {
        let sum = 0;
        for (let w = 0; w < inW; w += 1) {
          const weight = columns[p * inW + w];
          if (weight !== 0) sum += temporary[out * inW + w] * weight;
        }
        output[target + out * outW + p] = sum;
      }
    }
  }
  return output;
}

const tapCache = new Map();

function cachedTaps(outSize, inSize) {
  const key = `${outSize}:${inSize}`;
  if (!tapCache.has(key)) tapCache.set(key, linearTaps(outSize, inSize));
  return tapCache.get(key);
}

export function meshToFlow(mesh, offset = 0, size = FLOW_SIZE) {
  const taps = cachedTaps(size, SIDE);
  const rows = new Float64Array(2 * size * SIDE);
  for (let channel = 0; channel < 2; channel += 1) {
    for (let out = 0; out < size; out += 1) {
      const lower = taps.lower[out];
      const upper = taps.upper[out];
      const fraction = taps.fraction[out];
      const lowerWeight = lower === upper ? 1 : 1 - fraction;
      const upperWeight = lower === upper ? 0 : fraction;
      const target = (channel * size + out) * SIDE;
      for (let w = 0; w < SIDE; w += 1) {
        rows[target + w] = lowerWeight * mesh[offset + (lower * SIDE + w) * 2 + channel]
          + upperWeight * mesh[offset + (upper * SIDE + w) * 2 + channel];
      }
    }
  }
  const data = new Float32Array(2 * size * size);
  for (let channel = 0; channel < 2; channel += 1) {
    for (let out = 0; out < size; out += 1) {
      const source = (channel * size + out) * SIDE;
      const target = (channel * size + out) * size;
      for (let p = 0; p < size; p += 1) {
        const lower = taps.lower[p];
        const upper = taps.upper[p];
        const value = lower === upper
          ? rows[source + lower]
          : (1 - taps.fraction[p]) * rows[source + lower] + taps.fraction[p] * rows[source + upper];
        data[target + p] = value < -1 ? -1 : (value > 2 ? 2 : value);
      }
    }
  }
  return createField(2, size, size, data);
}

export function flowToMesh(flow) {
  const down = interpolationMatrix(SIDE, flow.width);
  const downRows = interpolationMatrix(SIDE, flow.height);
  const nodes = separable(flow.data, flow.height, flow.width, downRows, SIDE, down, SIDE);
  const mesh = new Float32Array(SIDE * SIDE * 2);
  for (let node = 0; node < SIDE * SIDE; node += 1) {
    mesh[node * 2] = nodes[node];
    mesh[node * 2 + 1] = nodes[SIDE * SIDE + node];
  }
  return mesh;
}

export function unrotateCoords(flow, times) {
  const plane = flow.height * flow.width;
  const data = new Float32Array(flow.data.length);
  for (let index = 0; index < plane; index += 1) {
    let x = flow.data[index];
    let y = flow.data[plane + index];
    for (let step = 0; step < ((times % 4) + 4) % 4; step += 1) {
      const nextX = 1 - y;
      y = x;
      x = nextX;
    }
    data[index] = x;
    data[plane + index] = y;
  }
  return createField(2, flow.height, flow.width, data);
}

export function rot90(field, turns) {
  const k = ((turns % 4) + 4) % 4;
  if (k === 0) return createField(field.channels, field.height, field.width, field.data.slice());
  const { channels, height, width } = field;
  const outH = k % 2 === 0 ? height : width;
  const outW = k % 2 === 0 ? width : height;
  const source = field.data;
  const data = new source.constructor(source.length);
  for (let channel = 0; channel < channels; channel += 1) {
    const base = channel * height * width;
    let target = channel * outH * outW;
    for (let i = 0; i < outH; i += 1) {
      if (k === 1) {
        const column = base + width - 1 - i;
        for (let j = 0; j < outW; j += 1) data[target + j] = source[column + j * width];
      } else if (k === 2) {
        const row = base + (height - 1 - i) * width + width - 1;
        for (let j = 0; j < outW; j += 1) data[target + j] = source[row - j];
      } else {
        const column = base + (height - 1) * width + i;
        for (let j = 0; j < outW; j += 1) data[target + j] = source[column - j * width];
      }
      target += outW;
    }
  }
  return createField(channels, outH, outW, data);
}

export function rotationErrors(flow, reference) {
  const size = flow.width;
  const values = flow.data;
  const target = reference.data;
  let first = 0;
  let second = 0;
  let third = 0;
  let fourth = 0;
  const last = size - 1;
  for (let channel = 0; channel < flow.channels; channel += 1) {
    const plane = channel * size * size;
    for (let i = 0; i < size; i += 1) {
      for (let j = 0; j < size; j += 1) {
        const value = target[plane + i * size + j];
        first += Math.abs(values[plane + i * size + j] - value);
        second += Math.abs(values[plane + j * size + (last - i)] - value);
        third += Math.abs(values[plane + (last - i) * size + (last - j)] - value);
        fourth += Math.abs(values[plane + (last - j) * size + i] - value);
      }
    }
  }
  const count = flow.channels * size * size;
  return [first / count, second / count, third / count, fourth / count];
}

export function alignRotation(flow, reference) {
  const errors = rotationErrors(flow, reference);
  let best = 0;
  for (let k = 1; k < 4; k += 1) if (errors[k] < errors[best]) best = k;
  return rot90(flow, best);
}

export function ttaFlow(meshes, count) {
  const stride = SIDE * SIDE * 2;
  const flows = [];
  for (let index = 0; index < count; index += 1) flows.push(unrotateCoords(meshToFlow(meshes, index * stride), index));
  const aligned = [flows[0], ...flows.slice(1).map((flow) => alignRotation(flow, flows[0]))];
  const data = new Float32Array(flows[0].data.length);
  if (aligned.length === 4) {
    const [a, b, c, d] = aligned.map((flow) => flow.data);
    for (let index = 0; index < data.length; index += 1) {
      const lowAB = Math.min(a[index], b[index]);
      const highAB = Math.max(a[index], b[index]);
      const lowCD = Math.min(c[index], d[index]);
      const highCD = Math.max(c[index], d[index]);
      data[index] = Math.min(Math.max(lowAB, lowCD), Math.min(highAB, highCD));
    }
  } else {
    const middle = Math.floor((aligned.length - 1) / 2);
    const values = new Float32Array(aligned.length);
    for (let index = 0; index < data.length; index += 1) {
      for (let member = 0; member < aligned.length; member += 1) values[member] = aligned[member].data[index];
      values.sort();
      data[index] = values[middle];
    }
  }
  return createField(2, flows[0].height, flows[0].width, data);
}

export function canonicalK(corners) {
  let bestK = 0;
  let bestScore = -9e9;
  let current = corners.map((corner) => corner.slice());
  for (let k = 0; k < 4; k += 1) {
    const score = current[1][0] - current[0][0];
    if (score > bestScore) {
      bestScore = score;
      bestK = k;
    }
    current = [current[1], current[3], current[0], current[2]];
  }
  return bestK;
}

export function meshCorners(mesh) {
  return QUAD_INDEX.map((node) => [mesh[node * 2], mesh[node * 2 + 1]]);
}

export function resizeField(field, outH, outW) {
  const rows = linearTaps(outH, field.height);
  const columns = linearTaps(outW, field.width);
  const output = createField(field.channels, outH, outW);
  for (let channel = 0; channel < field.channels; channel += 1) {
    const source = channel * field.height * field.width;
    const target = channel * outH * outW;
    for (let i = 0; i < outH; i += 1) {
      const top = source + rows.lower[i] * field.width;
      const bottom = source + rows.upper[i] * field.width;
      const wy = rows.fraction[i];
      for (let j = 0; j < outW; j += 1) {
        const left = columns.lower[j];
        const right = columns.upper[j];
        const wx = columns.fraction[j];
        const upper = Math.fround(field.data[top + left] * (1 - wy) + field.data[bottom + left] * wy);
        const lower = Math.fround(field.data[top + right] * (1 - wy) + field.data[bottom + right] * wy);
        output.data[target + i * outW + j] = upper * (1 - wx) + lower * wx;
      }
    }
  }
  return output;
}

export function toFullFrame(flow, cropBox) {
  if (!cropBox) return flow;
  const [x0, y0, boxW, boxH] = cropBox;
  const plane = flow.height * flow.width;
  const data = new Float32Array(flow.data.length);
  for (let index = 0; index < plane; index += 1) {
    data[index] = x0 + flow.data[index] * boxW;
    data[plane + index] = y0 + flow.data[plane + index] * boxH;
  }
  return createField(2, flow.height, flow.width, data);
}

export function flowCorners(flow) {
  const plane = flow.height * flow.width;
  const at = (y, x) => [flow.data[y * flow.width + x], flow.data[plane + y * flow.width + x]];
  return [at(0, 0), at(0, flow.width - 1), at(flow.height - 1, flow.width - 1), at(flow.height - 1, 0)];
}

export function outline(flow, width, height) {
  const plane = flow.height * flow.width;
  const points = [];
  const push = (y, x) => points.push([flow.data[y * flow.width + x] * (width - 1), flow.data[plane + y * flow.width + x] * (height - 1)]);
  for (let x = 0; x < flow.width; x += 1) push(0, x);
  for (let y = 0; y < flow.height; y += 1) push(y, flow.width - 1);
  for (let x = flow.width - 1; x >= 0; x -= 1) push(flow.height - 1, x);
  for (let y = flow.height - 1; y >= 0; y -= 1) push(y, 0);
  return points;
}

export function coveredArea(flow, width, height) {
  const points = outline(flow, width, height);
  let twice = 0;
  for (let index = 0; index < points.length; index += 1) {
    const [x0, y0] = points[index];
    const [x1, y1] = points[(index + 1) % points.length];
    twice += x0 * y1 - x1 * y0;
  }
  return Math.abs(twice) / 2;
}

export function foldFraction(flow) {
  const plane = flow.height * flow.width;
  const rows = Math.ceil(flow.height / 4);
  const columns = Math.ceil(flow.width / 4);
  const at = (channel, i, j) => flow.data[channel * plane + i * 4 * flow.width + j * 4];
  let folded = 0;
  for (let i = 0; i < rows - 1; i += 1) {
    for (let j = 0; j < columns - 1; j += 1) {
      const dx0 = Math.fround(at(0, i, j + 1) - at(0, i, j));
      const dx1 = Math.fround(at(1, i, j + 1) - at(1, i, j));
      const dy0 = Math.fround(at(0, i + 1, j) - at(0, i, j));
      const dy1 = Math.fround(at(1, i + 1, j) - at(1, i, j));
      if (Math.fround(Math.fround(dx0 * dy1) - Math.fround(dx1 * dy0)) <= 0) folded += 1;
    }
  }
  return folded / ((rows - 1) * (columns - 1));
}

export function mapField(flow, transform) {
  const plane = flow.height * flow.width;
  const data = new Float32Array(flow.data.length);
  for (let index = 0; index < plane; index += 1) {
    const [x, y] = transform(flow.data[index], flow.data[plane + index]);
    data[index] = x;
    data[plane + index] = y;
  }
  return createField(2, flow.height, flow.width, data);
}

export function combineFields(fields, weights) {
  const data = new Float32Array(fields[0].data.length);
  for (let member = 0; member < fields.length; member += 1) {
    const weight = Math.fround(weights[member]);
    const source = fields[member].data;
    for (let index = 0; index < data.length; index += 1) data[index] = Math.fround(data[index] + Math.fround(weight * source[index]));
  }
  return createField(fields[0].channels, fields[0].height, fields[0].width, data);
}
