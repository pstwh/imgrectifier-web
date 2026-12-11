import { OUTPUT_SIZES, modelsUrls } from '../config.js';
import { EngineClient } from './engine-client.js';
import { UnreadableImageError, encodeResult, readPhoto, stemOf } from './intake.js';
import { animateMesh, drawMesh, meshPaths } from './overlay.js';

const STAGES = ['locate', 'refine', 'physics', 'unwarp', 'orient'];
const ENGINE_NAMES = { webgpu: 'WebGPU', wasm: 'WebAssembly' };
const PREFERENCES_KEY = 'imgrectifier-preferences';
const FRAME_PADDING = 32;

const elements = Object.fromEntries([
  'dropzone', 'choose', 'camera', 'file-input', 'camera-input', 'photo-stage', 'photo-frame', 'photo', 'mesh', 'mesh-switch',
  'show-mesh', 'result', 'placeholder', 'steps', 'error', 'result-meta', 'download-jpeg', 'download-png', 'again', 'models',
  'models-title', 'models-detail', 'models-progress', 'output-size', 'precision', 'refine', 'orientation', 'engine', 'engine-label',
  'history', 'history-list', 'model-version',
].map((id) => [id.replace(/-(\w)/g, (_, letter) => letter.toUpperCase()), document.getElementById(id)]));
const engineDot = document.querySelector('.engine-dot');
const samples = [...document.querySelectorAll('.sample')];

const state = {
  engine: null,
  engineReady: false,
  engineName: null,
  engineWorkers: 1,
  photo: null,
  current: null,
  busy: false,
  history: [],
};

function loadPreferences() {
  try {
    return JSON.parse(localStorage.getItem(PREFERENCES_KEY)) ?? {};
  } catch {
    return {};
  }
}

function savePreferences() {
  const preferences = {
    outputSize: Number(elements.outputSize.value),
    precision: elements.precision.value,
    refine: elements.refine.checked,
    orientation: elements.orientation.checked,
    engine: elements.engine.value,
    showMesh: elements.showMesh.checked,
  };
  try {
    localStorage.setItem(PREFERENCES_KEY, JSON.stringify(preferences));
  } catch {
    return;
  }
}

function options() {
  return {
    outputSize: Number(elements.outputSize.value),
    fast: elements.precision.value === 'fast',
    refine: elements.refine.checked,
    orientation: elements.orientation.checked,
  };
}

function formatBytes(bytes) {
  return `${(bytes / 1e6).toFixed(bytes >= 1e8 ? 0 : 1)} MB`;
}

function setEngineStatus(stateName, label) {
  engineDot.dataset.state = stateName;
  elements.engineLabel.textContent = label;
}

function fitFrame() {
  if (!state.photo) return;
  const bounds = elements.photoStage.getBoundingClientRect();
  const scale = Math.min((bounds.width - FRAME_PADDING) / state.photo.width, (bounds.height - FRAME_PADDING) / state.photo.height);
  elements.photoFrame.style.width = `${Math.floor(state.photo.width * scale)}px`;
  elements.photoFrame.style.height = `${Math.floor(state.photo.height * scale)}px`;
  drawMesh(elements.mesh, elements.showMesh.checked ? state.current?.paths : null);
}

function setSteps(active, skipped = []) {
  elements.steps.hidden = active === null;
  const index = STAGES.indexOf(active);
  for (const item of elements.steps.children) {
    const position = STAGES.indexOf(item.dataset.stage);
    item.classList.toggle('is-done', index > position && !skipped.includes(item.dataset.stage));
    item.classList.toggle('is-active', index === position);
    item.classList.toggle('is-skipped', skipped.includes(item.dataset.stage));
    if (index === position) item.setAttribute('aria-current', 'step');
    else item.removeAttribute('aria-current');
  }
}

function setBusy(busy) {
  state.busy = busy;
  elements.photoFrame.classList.toggle('is-busy', busy);
  elements.again.disabled = busy || !state.photo;
  for (const sample of samples) sample.disabled = busy;
  elements.choose.disabled = busy;
  elements.camera.disabled = busy;
}

function showError(message) {
  elements.error.textContent = message;
  elements.error.hidden = false;
  elements.placeholder.hidden = true;
  elements.result.hidden = true;
  setSteps(null);
}

function showResult(entry) {
  state.current = entry;
  elements.result.src = entry.url;
  elements.result.hidden = false;
  elements.placeholder.hidden = true;
  elements.error.hidden = true;
  setSteps(null);
  const { info } = entry;
  const engine = ENGINE_NAMES[entry.engine] ?? entry.engine;
  elements.resultMeta.textContent = `${entry.width} × ${entry.height} px in ${(info.milliseconds / 1000).toFixed(1)} s on ${engine}`;
  elements.downloadJpeg.disabled = false;
  elements.downloadPng.disabled = false;
  elements.meshSwitch.hidden = false;
  for (const item of elements.historyList.querySelectorAll('button')) {
    item.setAttribute('aria-current', String(item.dataset.id === String(entry.id)));
  }
}

function clearResult() {
  state.current = null;
  elements.result.hidden = true;
  elements.error.hidden = true;
  elements.placeholder.hidden = true;
  elements.resultMeta.textContent = '';
  elements.downloadJpeg.disabled = true;
  elements.downloadPng.disabled = true;
  drawMesh(elements.mesh, null);
}

function showPhoto(photo) {
  state.photo = photo;
  elements.photo.src = photo.url;
  elements.photo.alt = `Photo: ${photo.name}`;
  elements.dropzone.hidden = true;
  elements.photoFrame.hidden = false;
  fitFrame();
}

function addToHistory(entry) {
  state.history.unshift(entry);
  const item = document.createElement('li');
  item.className = 'history-item';
  const button = document.createElement('button');
  button.type = 'button';
  button.dataset.id = String(entry.id);
  button.setAttribute('aria-label', `Show ${entry.photo.name}`);
  const thumbnail = document.createElement('img');
  thumbnail.src = entry.url;
  thumbnail.alt = '';
  button.append(thumbnail);
  button.addEventListener('click', () => {
    if (state.busy) return;
    showPhoto(entry.photo);
    showResult(entry);
    fitFrame();
  });
  item.append(button);
  elements.historyList.prepend(item);
  elements.history.hidden = false;
}

async function rectify() {
  if (!state.photo || state.busy || !state.engine) return;
  const photo = state.photo;
  setBusy(true);
  clearResult();
  const chosen = options();
  const skipped = [
    ...(chosen.refine ? [] : ['refine', 'physics']),
    ...(chosen.refine && chosen.fast ? ['physics'] : []),
    ...(chosen.orientation ? [] : ['orient']),
  ];
  setSteps('locate', skipped);
  try {
    const output = await state.engine.rectify(photo, chosen, (stage) => setSteps(stage, skipped));
    const blob = await encodeResult(output, 'image/jpeg', 0.9);
    const entry = {
      id: Date.now(),
      photo,
      ...output,
      engine: state.engineName,
      url: URL.createObjectURL(blob),
      paths: meshPaths(output.flow),
    };
    addToHistory(entry);
    showResult(entry);
    if (elements.showMesh.checked) animateMesh(elements.mesh, entry.paths);
  } catch (error) {
    showError(`The page could not be flattened: ${error.message}`);
  } finally {
    setBusy(false);
  }
}

async function intake(blob, name) {
  if (state.busy) return;
  try {
    const photo = await readPhoto(blob, name);
    showPhoto(photo);
    clearResult();
    elements.placeholder.hidden = state.engineReady;
    if (state.engineReady) await rectify();
    else setSteps(null);
  } catch (error) {
    showError(error instanceof UnreadableImageError ? error.message : `The photo could not be opened: ${error.message}`);
  }
}

async function download(type) {
  if (!state.current) return;
  const blob = await encodeResult(state.current, type, 0.92);
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = `${stemOf(state.current.photo.name)}_rectified.${type === 'image/png' ? 'png' : 'jpg'}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

function updateModels({ loaded, total, file, cached }) {
  if (cached && loaded === total) return;
  elements.models.hidden = loaded >= total;
  elements.modelsTitle.textContent = 'Downloading the models';
  elements.modelsDetail.textContent = `${formatBytes(loaded)} of ${formatBytes(total)}, now ${file}. This happens once.`;
  elements.modelsProgress.value = total ? loaded / total : 0;
}

function startEngine() {
  state.engine?.terminate();
  state.engineReady = false;
  setEngineStatus('loading', 'Starting the engine');
  const engine = new EngineClient({ engine: elements.engine.value, modelsUrls: modelsUrls() });
  state.engine = engine;
  engine.addEventListener('models', ({ detail }) => {
    elements.modelVersion.textContent = detail.version;
    setEngineStatus('loading', detail.cached ? 'Loading the models' : `Downloading ${formatBytes(detail.bytes)} of models`);
  });
  engine.addEventListener('download', ({ detail }) => updateModels(detail));
  engine.addEventListener('engine', ({ detail }) => {
    state.engineName = detail.engine;
    state.engineWorkers = detail.workers ?? 1;
    if (detail.notice) setEngineStatus('loading', detail.notice);
  });
  engine.addEventListener('notice', ({ detail }) => setEngineStatus('loading', detail.message));
  engine.addEventListener('ready', () => {
    if (state.engine !== engine) return;
    state.engineReady = true;
    elements.models.hidden = true;
    const parallel = state.engineName === 'wasm' && state.engineWorkers > 1 ? `, ${state.engineWorkers} in parallel` : '';
    setEngineStatus('ready', `Ready on ${ENGINE_NAMES[state.engineName] ?? state.engineName}${parallel}`);
    if (state.photo && !state.current) rectify();
  });
  engine.addEventListener('fatal', ({ detail }) => {
    if (state.engine !== engine) return;
    setEngineStatus('failed', 'The engine could not start');
    elements.models.hidden = true;
    showError(`${detail.message} Reload the page to try again.`);
  });
}

function bindInputs() {
  elements.choose.addEventListener('click', (event) => {
    event.stopPropagation();
    elements.fileInput.click();
  });
  elements.camera.addEventListener('click', (event) => {
    event.stopPropagation();
    elements.cameraInput.click();
  });
  elements.dropzone.addEventListener('click', () => elements.fileInput.click());
  elements.dropzone.addEventListener('keydown', (event) => {
    if (event.target !== elements.dropzone || (event.key !== 'Enter' && event.key !== ' ')) return;
    event.preventDefault();
    elements.fileInput.click();
  });
  for (const input of [elements.fileInput, elements.cameraInput]) {
    input.addEventListener('change', () => {
      const [file] = input.files;
      if (file) intake(file, file.name);
      input.value = '';
    });
  }
  let depth = 0;
  document.addEventListener('dragenter', (event) => {
    if (!event.dataTransfer?.types.includes('Files')) return;
    depth += 1;
    elements.dropzone.classList.add('is-over');
  });
  document.addEventListener('dragleave', () => {
    depth = Math.max(0, depth - 1);
    if (!depth) elements.dropzone.classList.remove('is-over');
  });
  document.addEventListener('dragover', (event) => event.preventDefault());
  document.addEventListener('drop', (event) => {
    event.preventDefault();
    depth = 0;
    elements.dropzone.classList.remove('is-over');
    const file = [...(event.dataTransfer?.files ?? [])].find((candidate) => candidate.type.startsWith('image/'));
    if (file) intake(file, file.name);
  });
  document.addEventListener('paste', (event) => {
    const item = [...(event.clipboardData?.items ?? [])].find((candidate) => candidate.type.startsWith('image/'));
    const file = item?.getAsFile();
    if (file) intake(file, file.name || 'pasted.png');
  });
  for (const sample of samples) {
    sample.addEventListener('click', async () => {
      const response = await fetch(sample.dataset.src);
      intake(await response.blob(), sample.dataset.name);
    });
  }
  elements.again.addEventListener('click', rectify);
  elements.downloadJpeg.addEventListener('click', () => download('image/jpeg'));
  elements.downloadPng.addEventListener('click', () => download('image/png'));
  elements.showMesh.addEventListener('change', () => {
    savePreferences();
    drawMesh(elements.mesh, elements.showMesh.checked ? state.current?.paths : null);
  });
  for (const control of [elements.outputSize, elements.precision, elements.refine, elements.orientation]) control.addEventListener('change', savePreferences);
  elements.engine.addEventListener('change', () => {
    savePreferences();
    startEngine();
  });
  new ResizeObserver(fitFrame).observe(elements.photoStage);
  elements.camera.hidden = !globalThis.matchMedia?.('(pointer: coarse)').matches;
}

function init() {
  const preferences = loadPreferences();
  for (const size of OUTPUT_SIZES) elements.outputSize.add(new Option(`${size} px`, String(size)));
  elements.outputSize.value = String(OUTPUT_SIZES.includes(preferences.outputSize) ? preferences.outputSize : OUTPUT_SIZES[0]);
  elements.precision.value = preferences.precision === 'fast' ? 'fast' : 'best';
  elements.refine.checked = preferences.refine ?? true;
  elements.orientation.checked = preferences.orientation ?? true;
  elements.engine.value = ['auto', 'webgpu', 'wasm'].includes(preferences.engine) ? preferences.engine : 'auto';
  elements.showMesh.checked = preferences.showMesh ?? true;
  elements.placeholder.hidden = false;
  bindInputs();
  startEngine();
}

init();
