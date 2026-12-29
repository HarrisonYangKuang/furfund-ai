import * as ort from 'onnxruntime-web/wasm';
import { ATTR_NAMES, type CropCandidate, type SmartCropResult, type VisionPrediction } from './types';

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const IMG_SIZE = 224;

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let conformalQ80 = 19.5; // Overwritten dynamically from model_meta.json when loaded

export function setConformalQ80(q: number) {
  if (Number.isFinite(q) && q > 0) conformalQ80 = q;
}

export async function getVisionSession(basePath = import.meta.env.BASE_URL): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    const normalizedBase = basePath.endsWith('/') ? basePath : `${basePath}/`;
    ort.env.wasm.wasmPaths = `${normalizedBase}ort/`;
    ort.env.wasm.numThreads = 1; // Safe across all hosts without COOP/COEP headers (e.g., GitHub Pages!)
    const modelUrl = `${normalizedBase}models/pawpularity_multitask.onnx`;
    sessionPromise = ort.InferenceSession.create(modelUrl, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    }).catch((err) => {
      sessionPromise = null;
      throw err;
    });
  }
  return sessionPromise;
}

function imageToTensor(
  source: HTMLImageElement | HTMLCanvasElement | ImageBitmap,
  sx: number,
  sy: number,
  sw: number,
  sh: number
): ort.Tensor {
  const canvas = document.createElement('canvas');
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not initialize 2D canvas context');
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);

  const floatData = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
  const plane = IMG_SIZE * IMG_SIZE;
  for (let i = 0; i < plane; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    floatData[i] = (r - MEAN[0]) / STD[0];
    floatData[plane + i] = (g - MEAN[1]) / STD[1];
    floatData[2 * plane + i] = (b - MEAN[2]) / STD[2];
  }
  return new ort.Tensor('float32', floatData, [1, 3, IMG_SIZE, IMG_SIZE]);
}

function renderCropPreview(
  source: HTMLImageElement | HTMLCanvasElement | ImageBitmap,
  sx: number,
  sy: number,
  sw: number,
  sh: number,
  size = 360
): string {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, size, size);
  return canvas.toDataURL('image/jpeg', 0.9);
}

export function getSourceDimensions(source: HTMLImageElement | HTMLCanvasElement | ImageBitmap): { w: number; h: number } {
  if (source instanceof HTMLImageElement) return { w: source.naturalWidth || source.width, h: source.naturalHeight || source.height };
  return { w: source.width, h: source.height };
}

export async function runVisionCrop(
  source: HTMLImageElement | HTMLCanvasElement | ImageBitmap,
  sx: number,
  sy: number,
  sw: number,
  sh: number
): Promise<VisionPrediction> {
  const t0 = performance.now();
  const session = await getVisionSession();
  const inputName = session.inputNames[0];
  const tensor = imageToTensor(source, sx, sy, sw, sh);
  const outputs = await session.run({ [inputName]: tensor });

  const pawpRaw = Number(outputs['pawpularity'].data[0]);
  const pawpularity = Math.max(1, Math.min(100, pawpRaw));
  const attrData = Array.from(outputs['attr_probs'].data as Float32Array).map((v) =>
    Math.max(0, Math.min(1, v))
  );
  const embRaw = Array.from(outputs['embedding'].data as Float32Array);
  let embNorm = 0;
  for (const v of embRaw) embNorm += v * v;
  embNorm = Math.sqrt(embNorm) || 1;
  const embedding = embRaw.map((v) => v / embNorm);

  const camRaw = Array.from(outputs['cam_7x7'].data as Float32Array);
  const camMin = Math.min(...camRaw);
  const camMax = Math.max(...camRaw);
  const camRange = camMax - camMin;
  const cam7x7 = camRaw.map((v) => (camRange > 1e-6 ? (v - camMin) / camRange : 0));

  const attrProbs = {} as Record<(typeof ATTR_NAMES)[number], number>;
  ATTR_NAMES.forEach((name, idx) => {
    attrProbs[name] = attrData[idx] ?? 0;
  });

  const latencyMs = Math.round(performance.now() - t0);
  return {
    pawpularity,
    interval80: [
      Math.max(1, Math.round(pawpularity - conformalQ80)),
      Math.min(100, Math.round(pawpularity + conformalQ80)),
    ],
    attrProbs,
    attrArray: attrData,
    embedding,
    cam7x7,
    latencyMs,
  };
}

export async function runVisionAndSmartCrop(
  source: HTMLImageElement | HTMLCanvasElement | ImageBitmap
): Promise<SmartCropResult> {
  const { w, h } = getSourceDimensions(source);
  const side = Math.min(w, h);
  const baseX = (w - side) / 2;
  const baseY = (h - side) / 2;

  const tightSide = side * 0.78;
  const tightX = (w - tightSide) / 2;
  const tightY = (h - tightSide) / 2;

  const upperSide = side * 0.82;
  const upperX = (w - upperSide) / 2;
  const upperY = Math.max(0, (h - upperSide) * 0.22);

  const leftSide = side * 0.84;
  const leftX = Math.max(0, baseX - side * 0.1);
  const leftY = (h - leftSide) / 2;

  const rightSide = side * 0.84;
  const rightX = Math.min(w - rightSide, baseX + side * 0.1);
  const rightY = (h - rightSide) / 2;

  const specs = [
    { id: 'full', label: 'Original Centered', x: baseX, y: baseY, w: side, h: side },
    { id: 'tight', label: 'Portrait Close-Up', x: tightX, y: tightY, w: tightSide, h: tightSide },
    { id: 'upper', label: 'Eye-Level Focus', x: upperX, y: upperY, w: upperSide, h: upperSide },
    { id: 'left', label: 'Rule-of-Thirds Left', x: leftX, y: leftY, w: leftSide, h: leftSide },
    { id: 'right', label: 'Rule-of-Thirds Right', x: rightX, y: rightY, w: rightSide, h: rightSide },
  ];

  const candidates: CropCandidate[] = [];
  for (const s of specs) {
    const pred = await runVisionCrop(source, s.x, s.y, s.w, s.h);
    candidates.push({
      ...s,
      prediction: pred,
      previewDataUrl: renderCropPreview(source, s.x, s.y, s.w, s.h),
    });
  }

  const original = candidates[0];
  let best = candidates[0];
  for (const c of candidates) {
    if (c.prediction.pawpularity > best.prediction.pawpularity) best = c;
  }

  return {
    original,
    best,
    candidates,
    liftPts: +(best.prediction.pawpularity - original.prediction.pawpularity).toFixed(1),
  };
}

export function drawGradCamOverlay(
  canvas: HTMLCanvasElement,
  previewUrl: string,
  cam7x7: number[],
  showHeatmap: boolean,
  alpha = 0.48
): Promise<void> {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const W = 360;
      const H = 360;
      canvas.width = W;
      canvas.height = H;
      const ctx = canvas.getContext('2d');
      if (!ctx) return resolve();
      ctx.clearRect(0, 0, W, H);
      ctx.drawImage(img, 0, 0, W, H);

      if (showHeatmap && cam7x7.length === 49) {
        const heat = document.createElement('canvas');
        heat.width = 7;
        heat.height = 7;
        const hctx = heat.getContext('2d');
        if (hctx) {
          const imgData = hctx.createImageData(7, 7);
          for (let i = 0; i < 49; i++) {
            const v = Math.max(0, Math.min(1, cam7x7[i]));
            // Warm Turbo-like colormap (teal -> amber -> coral/red)
            const r = Math.round(Math.min(255, Math.max(0, 255 * (1.8 * v - 0.15))));
            const g = Math.round(Math.min(255, Math.max(0, 255 * Math.sin(Math.PI * Math.pow(v, 0.85)))));
            const b = Math.round(Math.min(255, Math.max(0, 255 * (1 - 1.5 * v))));
            imgData.data[i * 4] = r;
            imgData.data[i * 4 + 1] = g;
            imgData.data[i * 4 + 2] = b;
            imgData.data[i * 4 + 3] = Math.round(255 * alpha * Math.max(0.15, v));
          }
          hctx.putImageData(imgData, 0, 0);
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = 'high';
          ctx.drawImage(heat, 0, 0, W, H);
        }
      }
      resolve();
    };
    img.onerror = () => resolve();
    img.src = previewUrl;
  });
}

export function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = (e) => reject(e);
    img.src = src;
  });
}
