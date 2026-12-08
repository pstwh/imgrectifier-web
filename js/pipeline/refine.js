import { gather, remapBytes, remapPlanes, remapTaps, resizeArea } from './image.js';
import { createField } from './field.js';

const PHOTO_SIZE = 640;
const VIEW_SIZE = 448;

function extrapolate(flow, pad) {
  const { width, height } = flow;
  const wide = width + 2 * pad;
  const tall = height + 2 * pad;
  const output = createField(2, tall, wide);
  for (let channel = 0; channel < 2; channel += 1) {
    const source = channel * width * height;
    const target = channel * tall * wide;
    for (let y = 0; y < height; y += 1) {
      const row = target + (y + pad) * wide;
      const sourceRow = source + y * width;
      for (let x = 0; x < width; x += 1) output.data[row + pad + x] = flow.data[sourceRow + x];
      const first = flow.data[sourceRow];
      const leftSlope = Math.fround(Math.fround(first - flow.data[sourceRow + 8]) / 8);
      const last = flow.data[sourceRow + width - 1];
      const rightSlope = Math.fround(Math.fround(last - flow.data[sourceRow + width - 9]) / 8);
      for (let step = 0; step < pad; step += 1) {
        output.data[row + step] = Math.fround(first + Math.fround(leftSlope * (pad - step)));
        output.data[row + pad + width + step] = Math.fround(last + Math.fround(rightSlope * (step + 1)));
      }
    }
    for (let x = 0; x < wide; x += 1) {
      const first = output.data[target + pad * wide + x];
      const topSlope = Math.fround(Math.fround(first - output.data[target + (pad + 8) * wide + x]) / 8);
      const last = output.data[target + (pad + height - 1) * wide + x];
      const bottomSlope = Math.fround(Math.fround(last - output.data[target + (pad + height - 9) * wide + x]) / 8);
      for (let step = 0; step < pad; step += 1) {
        output.data[target + step * wide + x] = Math.fround(first + Math.fround(topSlope * (pad - step)));
        output.data[target + (pad + height + step) * wide + x] = Math.fround(last + Math.fround(bottomSlope * (step + 1)));
      }
    }
  }
  return output;
}

function planesOf(field) {
  const plane = field.width * field.height;
  return Array.from({ length: field.channels }, (_, channel) => field.data.subarray(channel * plane, (channel + 1) * plane));
}

function alignedGrid(size, source) {
  const scale = Math.fround((source - 1) / (size - 1));
  const mapX = new Float32Array(size * size);
  const mapY = new Float32Array(size * size);
  for (let i = 0; i < size; i += 1) {
    for (let j = 0; j < size; j += 1) {
      mapX[i * size + j] = Math.fround(j * scale);
      mapY[i * size + j] = Math.fround(i * scale);
    }
  }
  return [mapX, mapY];
}

function residualGrid(size, pad, full, cells) {
  const axis = new Float32Array(size);
  for (let index = 0; index < size; index += 1) axis[index] = Math.fround(Math.fround((pad + index) / (full - 1)) * (cells - 1));
  const mapX = new Float32Array(size * size);
  const mapY = new Float32Array(size * size);
  for (let i = 0; i < size; i += 1) {
    for (let j = 0; j < size; j += 1) {
      mapX[i * size + j] = axis[j];
      mapY[i * size + j] = axis[i];
    }
  }
  return [mapX, mapY];
}

export class MeshRefiner {
  constructor(runner, config) {
    this.runner = runner;
    this.names = runner.names().filter((name) => name.startsWith('refiner')).sort();
    this.margin = config.refine_margin ?? 0.12;
    this.iterations = config.refine_iterations ?? 3;
    this.grids = new Map();
    this.photos = new WeakMap();
  }

  prepare(image) {
    if (!this.photos.has(image)) this.photos.set(image, resizeArea(image, PHOTO_SIZE, PHOTO_SIZE));
    return this.photos.get(image);
  }

  get available() {
    return this.names.length > 0;
  }

  grid(key, build) {
    if (!this.grids.has(key)) this.grids.set(key, build());
    return this.grids.get(key);
  }

  async step(photo, flow) {
    const size = flow.width;
    const pad = Math.round(this.margin * (size - 1));
    const padded = extrapolate(flow, pad);
    const full = size + 2 * pad;
    const paddedPlanes = planesOf(padded);
    const viewTaps = this.grid(`view:${full}`, () => remapTaps(full, full, ...alignedGrid(VIEW_SIZE, full)));
    const viewFlow = paddedPlanes.map((plane) => gather(plane, viewTaps));
    const plane = VIEW_SIZE * VIEW_SIZE;
    const photoX = new Float32Array(plane);
    const photoY = new Float32Array(plane);
    for (let index = 0; index < plane; index += 1) {
      photoX[index] = viewFlow[0][index] * (PHOTO_SIZE - 1);
      photoY[index] = viewFlow[1][index] * (PHOTO_SIZE - 1);
    }
    const rectified = remapBytes(photo, photoX, photoY);
    const rectifiedInput = new Float32Array(3 * plane);
    for (let pixel = 0; pixel < plane; pixel += 1) {
      rectifiedInput[pixel] = Math.fround(rectified[pixel * 3] / 255);
      rectifiedInput[plane + pixel] = Math.fround(rectified[pixel * 3 + 1] / 255);
      rectifiedInput[2 * plane + pixel] = Math.fround(rectified[pixel * 3 + 2] / 255);
    }
    const flowInput = new Float32Array(2 * plane);
    flowInput.set(viewFlow[0], 0);
    flowInput.set(viewFlow[1], plane);
    const count = size * size;
    const sum = new Float32Array(2 * count);
    const scale = Math.fround((full - 1) / (size - 1));
    const mapX = new Float32Array(count);
    const mapY = new Float32Array(count);
    const residuals = await Promise.all(this.names.map((name) => this.runner.refine(name, rectifiedInput, flowInput)));
    for (const residual of residuals) {
      const cells = residual.width;
      const residualTaps = this.grid(`residual:${size}:${pad}:${cells}`, () => remapTaps(cells, cells, ...residualGrid(size, pad, full, cells)));
      const [residualX, residualY] = planesOf(residual).map((plane) => gather(plane, residualTaps));
      for (let y = 0, index = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1, index += 1) {
          mapX[index] = Math.fround(x + Math.fround(Math.fround(residualX[index] * scale) * (size - 1)) + pad);
          mapY[index] = Math.fround(y + Math.fround(Math.fround(residualY[index] * scale) * (size - 1)) + pad);
        }
      }
      const [refinedX, refinedY] = remapPlanes(paddedPlanes, full, full, mapX, mapY);
      for (let index = 0; index < count; index += 1) {
        sum[index] += refinedX[index];
        sum[count + index] += refinedY[index];
      }
    }
    for (let index = 0; index < sum.length; index += 1) sum[index] = Math.fround(sum[index] / this.names.length);
    return createField(2, size, size, sum);
  }

  async refine(image, flow, iterations = this.iterations) {
    const photo = this.prepare(image);
    let current = flow;
    for (let iteration = 0; iteration < iterations; iteration += 1) current = await this.step(photo, current);
    return current;
  }
}
