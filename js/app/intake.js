import { MAX_INPUT_SIDE } from '../config.js';

export class UnreadableImageError extends Error {}

export async function readPhoto(blob, name = 'photo') {
  if (blob.type && !blob.type.startsWith('image/')) throw new UnreadableImageError(`${name} is not an image.`);
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  } catch {
    throw new UnreadableImageError(`This browser can't read ${name}. Try a JPEG, PNG or WebP file.`);
  }
  const scale = Math.min(1, MAX_INPUT_SIDE / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.imageSmoothingQuality = 'high';
  context.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  const { data } = context.getImageData(0, 0, width, height);
  const preview = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.9 });
  return { name, width, height, rgba: data, url: URL.createObjectURL(preview) };
}

export function stemOf(name) {
  const base = name.replace(/\.[^.]+$/, '').trim();
  return base || 'photo';
}

export async function encodeResult(result, type, quality = 0.92) {
  const canvas = new OffscreenCanvas(result.width, result.height);
  canvas.getContext('2d').putImageData(new ImageData(result.rgba, result.width, result.height), 0, 0);
  return canvas.convertToBlob({ type, quality });
}
