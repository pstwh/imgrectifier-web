export const SIDE = 17;
export const FLOW_SIZE = 448;
export const QUAD_INDEX = [0, SIDE - 1, SIDE * (SIDE - 1), SIDE * SIDE - 1];

const tapCache = new Map();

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
  const key = `${outSize}:${inSize}`;
  if (!tapCache.has(key)) {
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
    tapCache.set(key, { lower, upper, fraction });
  }
  return tapCache.get(key);
}

export function meshToFlow(mesh, size = FLOW_SIZE) {
  const taps = linearTaps(size, SIDE);
  const rows = new Float32Array(2 * size * SIDE);
  for (let channel = 0; channel < 2; channel += 1) {
    for (let out = 0; out < size; out += 1) {
      const lower = taps.lower[out];
      const upper = taps.upper[out];
      const fraction = taps.fraction[out];
      const lowerWeight = lower === upper ? 1 : 1 - fraction;
      const upperWeight = lower === upper ? 0 : fraction;
      const target = (channel * size + out) * SIDE;
      for (let w = 0; w < SIDE; w += 1) {
        rows[target + w] = lowerWeight * mesh[(lower * SIDE + w) * 2 + channel]
          + upperWeight * mesh[(upper * SIDE + w) * 2 + channel];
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
        data[target + p] = lower === upper
          ? rows[source + lower]
          : (1 - taps.fraction[p]) * rows[source + lower] + taps.fraction[p] * rows[source + upper];
      }
    }
  }
  return createField(2, size, size, data);
}

export function flowToMesh(flow) {
  const small = resizeField(flow, SIDE, SIDE);
  const mesh = new Float32Array(SIDE * SIDE * 2);
  const plane = SIDE * SIDE;
  for (let node = 0; node < plane; node += 1) {
    mesh[node * 2] = small.data[node];
    mesh[node * 2 + 1] = small.data[plane + node];
  }
  return mesh;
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

export function meshCorners(mesh) {
  return QUAD_INDEX.map((node) => [mesh[node * 2], mesh[node * 2 + 1]]);
}

export function resizeField(field, outH, outW) {
  if (field.height === outH && field.width === outW) {
    return createField(field.channels, outH, outW, field.data.slice());
  }
  const rows = linearTaps(outH, field.height);
  const columns = linearTaps(outW, field.width);
  const output = createField(field.channels, outH, outW);
  const vertical = new Float32Array(field.width);
  for (let channel = 0; channel < field.channels; channel += 1) {
    const source = channel * field.height * field.width;
    const target = channel * outH * outW;
    for (let i = 0; i < outH; i += 1) {
      const top = source + rows.lower[i] * field.width;
      const bottom = source + rows.upper[i] * field.width;
      const wy = rows.fraction[i];
      const iwy = 1 - wy;
      for (let x = 0; x < field.width; x += 1) {
        vertical[x] = iwy * field.data[top + x] + wy * field.data[bottom + x];
      }
      const outRow = target + i * outW;
      for (let j = 0; j < outW; j += 1) {
        const wx = columns.fraction[j];
        output.data[outRow + j] = (1 - wx) * vertical[columns.lower[j]] + wx * vertical[columns.upper[j]];
      }
    }
  }
  return output;
}

export function flowCorners(flow) {
  const plane = flow.height * flow.width;
  const at = (y, x) => [flow.data[y * flow.width + x], flow.data[plane + y * flow.width + x]];
  return [at(0, 0), at(0, flow.width - 1), at(flow.height - 1, flow.width - 1), at(flow.height - 1, 0)];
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
