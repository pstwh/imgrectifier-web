const LINEAR = new Float64Array(256);
for (let value = 0; value < 256; value += 1) {
  const unit = value / 255;
  LINEAR[value] = unit <= 0.04045 ? unit / 12.92 : ((unit + 0.055) / 1.055) ** 2.4;
}

const WHITE_X = 0.950456;
const WHITE_Z = 1.088754;
const CURVE_LIMIT = 1.25;
const CURVE_BINS = 1 << 15;
const CURVE = new Float64Array(CURVE_BINS + 2);
for (let index = 0; index <= CURVE_BINS + 1; index += 1) {
  const value = (index / CURVE_BINS) * CURVE_LIMIT;
  CURVE[index] = value > 0.008856 ? Math.cbrt(value) : 7.787 * value + 16 / 116;
}

function labCurve(value) {
  if (value <= 0.008856 || value >= CURVE_LIMIT) return value > 0.008856 ? Math.cbrt(value) : 7.787 * value + 16 / 116;
  const position = (value / CURVE_LIMIT) * CURVE_BINS;
  const index = position | 0;
  const fraction = position - index;
  return CURVE[index] + (CURVE[index + 1] - CURVE[index]) * fraction;
}

function clampByte(value) {
  const rounded = Math.round(value);
  return rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded);
}

export function labImage(image) {
  const { width, height, data } = image;
  const lab = new Uint8Array(width * height * 3);
  for (let offset = 0; offset < lab.length; offset += 3) {
    const r = LINEAR[data[offset]];
    const g = LINEAR[data[offset + 1]];
    const b = LINEAR[data[offset + 2]];
    const x = (0.412453 * r + 0.35758 * g + 0.180423 * b) / WHITE_X;
    const y = 0.212671 * r + 0.71516 * g + 0.072169 * b;
    const z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / WHITE_Z;
    const fy = labCurve(y);
    const lightness = y > 0.008856 ? 116 * fy - 16 : 903.3 * y;
    lab[offset] = clampByte((lightness * 255) / 100);
    lab[offset + 1] = clampByte(500 * (labCurve(x) - fy) + 128);
    lab[offset + 2] = clampByte(200 * (fy - labCurve(z)) + 128);
  }
  return { width, height, data: lab };
}

class LabHistogram {
  constructor() {
    this.counts = new Uint32Array(768);
    this.total = 0;
  }

  add(data, offset) {
    this.counts[data[offset]] += 1;
    this.counts[256 + data[offset + 1]] += 1;
    this.counts[512 + data[offset + 2]] += 1;
    this.total += 1;
  }

  median() {
    if (this.total === 0) return null;
    const lowerRank = Math.floor((this.total - 1) / 2);
    const upperRank = Math.floor(this.total / 2);
    return [0, 1, 2].map((channel) => {
      let lower = -1;
      let upper = -1;
      let cumulative = 0;
      for (let value = 0; value < 256; value += 1) {
        cumulative += this.counts[channel * 256 + value];
        if (lower < 0 && cumulative > lowerRank) lower = value;
        if (upper < 0 && cumulative > upperRank) {
          upper = value;
          break;
        }
      }
      return lower === upper ? lower : (lower + upper) / 2;
    });
  }
}

export function colorDistance(first, second) {
  return Math.hypot(first[0] - second[0], first[1] - second[1], first[2] - second[2]);
}

export function maskedLabMedian(lab, mask) {
  const histogram = new LabHistogram();
  const { data } = lab;
  for (let pixel = 0; pixel < mask.length; pixel += 1) {
    if (mask[pixel]) histogram.add(data, pixel * 3);
  }
  return histogram.median();
}

export function regionLabMedian(lab, x0, y0, x1, y1) {
  const histogram = new LabHistogram();
  const { width, data } = lab;
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) histogram.add(data, (y * width + x) * 3);
  }
  return histogram.median();
}

export function polygonMask(points, width, height) {
  const mask = new Uint8Array(width * height);
  const count = points.length;
  const xs = new Int32Array(count);
  const ys = new Int32Array(count);
  for (let index = 0; index < count; index += 1) {
    xs[index] = Math.trunc(points[index][0]);
    ys[index] = Math.trunc(points[index][1]);
  }
  const fillSpan = (y, from, to) => {
    const start = Math.max(0, from);
    const end = Math.min(width - 1, to);
    if (y < 0 || y >= height || start > end) return;
    mask.fill(1, y * width + start, y * width + end + 1);
  };
  const rowCounts = new Int32Array(height + 1);
  for (let index = 0; index < count; index += 1) {
    const next = (index + 1) % count;
    if (ys[index] === ys[next]) {
      fillSpan(ys[index], Math.min(xs[index], xs[next]), Math.max(xs[index], xs[next]));
      continue;
    }
    const low = Math.max(0, Math.min(ys[index], ys[next]));
    const high = Math.min(height, Math.max(ys[index], ys[next]));
    for (let y = low; y < high; y += 1) rowCounts[y + 1] += 1;
  }
  for (let y = 0; y < height; y += 1) rowCounts[y + 1] += rowCounts[y];
  const crossings = new Float64Array(rowCounts[height]);
  const filled = new Int32Array(height);
  for (let index = 0; index < count; index += 1) {
    const next = (index + 1) % count;
    const ax = xs[index];
    const ay = ys[index];
    const bx = xs[next];
    const by = ys[next];
    if (ay === by) continue;
    const low = Math.max(0, Math.min(ay, by));
    const high = Math.min(height, Math.max(ay, by));
    const slope = (bx - ax) / (by - ay);
    for (let y = low; y < high; y += 1) {
      crossings[rowCounts[y] + filled[y]] = ax + (y - ay) * slope;
      filled[y] += 1;
    }
  }
  for (let y = 0; y < height; y += 1) {
    const start = rowCounts[y];
    const end = rowCounts[y + 1];
    if (end - start < 2) continue;
    const row = crossings.subarray(start, end).sort();
    for (let index = 0; index + 1 < row.length; index += 2) fillSpan(y, Math.ceil(row[index]), Math.floor(row[index + 1]));
  }
  return mask;
}

function spreadRow(source, target, start, length, radius) {
  let last = -Infinity;
  for (let position = 0; position < length + radius; position += 1) {
    if (position < length && source[start + position]) last = position;
    const center = position - radius;
    if (center >= 0 && position - last <= 2 * radius) target[start + center] = 1;
  }
}

export function dilate(mask, width, height, kernel) {
  const radius = Math.floor(kernel / 2);
  const horizontal = new Uint8Array(mask.length);
  for (let y = 0; y < height; y += 1) spreadRow(mask, horizontal, y * width, width, radius);
  const counts = new Int32Array(width);
  const output = new Uint8Array(mask.length);
  for (let y = 0; y < height + radius; y += 1) {
    if (y < height) {
      const row = y * width;
      for (let x = 0; x < width; x += 1) counts[x] += horizontal[row + x];
    }
    const leaving = y - 2 * radius - 1;
    if (leaving >= 0) {
      const row = leaving * width;
      for (let x = 0; x < width; x += 1) counts[x] -= horizontal[row + x];
    }
    const center = y - radius;
    if (center >= 0) {
      const row = center * width;
      for (let x = 0; x < width; x += 1) output[row + x] = counts[x] > 0 ? 1 : 0;
    }
  }
  return output;
}
