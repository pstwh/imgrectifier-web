const LINES = 17;
const MESH_COLOR = '#c2185b';
const EDGE_COLOR = '#ffffff';

function samplePath(flow, along, index) {
  const { width, height, data } = flow;
  const plane = width * height;
  const points = [];
  const steps = along === 'row' ? width : height;
  const fixed = Math.round((index / (LINES - 1)) * ((along === 'row' ? height : width) - 1));
  for (let step = 0; step < steps; step += 4) {
    const position = along === 'row' ? fixed * width + step : step * width + fixed;
    points.push([data[position], data[plane + position]]);
  }
  const last = along === 'row' ? fixed * width + width - 1 : (height - 1) * width + fixed;
  points.push([data[last], data[plane + last]]);
  return points;
}

export function meshPaths(flow) {
  const paths = [];
  for (let index = 0; index < LINES; index += 1) {
    paths.push({ points: samplePath(flow, 'row', index), edge: index === 0 || index === LINES - 1 });
    paths.push({ points: samplePath(flow, 'column', index), edge: index === 0 || index === LINES - 1 });
  }
  return paths;
}

function strokePath(context, points, width, height, progress) {
  const count = Math.max(2, Math.ceil(points.length * progress));
  context.beginPath();
  points.slice(0, count).forEach(([x, y], index) => {
    if (index === 0) context.moveTo(x * width, y * height);
    else context.lineTo(x * width, y * height);
  });
  context.stroke();
}

export function drawMesh(canvas, paths, progress = 1) {
  const ratio = globalThis.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext('2d');
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  if (!paths) return;
  context.lineJoin = 'round';
  context.lineCap = 'round';
  for (const { points, edge } of paths) {
    if (!edge) continue;
    context.strokeStyle = EDGE_COLOR;
    context.lineWidth = 4;
    strokePath(context, points, width, height, progress);
  }
  for (const { points, edge } of paths) {
    context.strokeStyle = MESH_COLOR;
    context.lineWidth = edge ? 2.25 : 1;
    context.globalAlpha = edge ? 1 : 0.8;
    strokePath(context, points, width, height, progress);
  }
  context.globalAlpha = 1;
}

export function animateMesh(canvas, paths, duration = 900) {
  if (globalThis.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
    drawMesh(canvas, paths, 1);
    return;
  }
  const started = performance.now();
  const frame = (now) => {
    const linear = Math.min(1, (now - started) / duration);
    drawMesh(canvas, paths, 1 - (1 - linear) ** 3);
    if (linear < 1) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
