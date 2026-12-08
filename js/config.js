export const ORT_VERSION = '1.31.1';
export const ORT_BASE_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
export const MODELS_URL = 'https://raw.githubusercontent.com/pstwh/imgrectifier/v0.0.1/src/imgrectifier/models/';
export const LIBRARY_URL = 'https://github.com/pstwh/imgrectifier';
export const MAX_INPUT_SIDE = 3200;
export const OUTPUT_SIZES = [1280, 1600, 2048];

const LOCAL_HOSTS = ['localhost', '127.0.0.1', '[::1]'];

export function modelsUrls() {
  const override = new URLSearchParams(globalThis.location?.search ?? '').get('models');
  if (override) {
    const url = new URL(override, globalThis.location.href).href;
    return [url.endsWith('/') ? url : `${url}/`];
  }
  if (LOCAL_HOSTS.includes(globalThis.location?.hostname)) return [new URL('/models/', globalThis.location.href).href, MODELS_URL];
  return [MODELS_URL];
}
