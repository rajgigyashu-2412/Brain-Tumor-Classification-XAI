// Runs the brain tumor classifier entirely in the visitor's browser
// with ONNX Runtime Web (loaded in index.html). No backend server.
// The image never leaves the user's device.

// Public URL of the ONNX file in your Hugging Face MODEL repository, e.g.
// https://huggingface.co/your-username/brain-tumor-resnet50-onnx/resolve/main/brain_tumor_resnet50.onnx
// Set it in a .env file locally and in Vercel: Settings -> Environment Variables.
const MODEL_URL = import.meta.env.VITE_MODEL_URL;

// Without a model URL the site runs in demo mode with example results.
export const isDemoMode = !MODEL_URL;

// Must match training: same class ORDER, image size and normalisation.
export const CLASS_NAMES = ["Glioma", "Meningioma", "No tumor", "Pituitary"];
const IMG_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const CACHE_NAME = "brain-tumor-model-v1";
const ORT_WASM_PATH = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/"; // same version as index.html

// ---------------------------------------------------------------------
// Model download (with progress) and loading
// ---------------------------------------------------------------------
const listeners = new Set();
let lastProgress = null;

function emit(progress) {
  lastProgress = progress;
  listeners.forEach((fn) => fn(progress));
}

export function onModelProgress(fn) {
  listeners.add(fn);
  if (lastProgress) fn(lastProgress);
  return () => listeners.delete(fn);
}

async function fetchModelBytes() {
  // 1. Use the copy saved in the browser on an earlier visit, if any
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(MODEL_URL);
    if (hit) {
      emit({ stage: "cached", percent: 100 });
      return new Uint8Array(await hit.arrayBuffer());
    }
  } catch {
    cache = null; // Cache API not available (e.g. private mode)
  }

  // 2. Download it, reporting progress
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`Model download failed (HTTP ${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;

  let bytes;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      emit({
        stage: "downloading",
        percent: total ? Math.min(100, Math.round((received / total) * 100)) : null,
        receivedMB: received / 1e6,
        totalMB: total ? total / 1e6 : null,
      });
    }
    bytes = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.length;
    }
  } else {
    bytes = new Uint8Array(await res.arrayBuffer());
  }

  // 3. Save it so the next visit does not download it again
  try {
    if (cache) await cache.put(MODEL_URL, new Response(bytes));
  } catch {
    /* storage full or blocked: ignore */
  }
  return bytes;
}

let sessionPromise = null;

export function loadModel() {
  if (isDemoMode) return Promise.resolve(null);
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = window.ort;
      if (!ort) throw new Error("ONNX Runtime did not load. Check your internet connection.");
      ort.env.wasm.wasmPaths = ORT_WASM_PATH;
      ort.env.wasm.numThreads = 1; // works on every host without special headers
      const bytes = await fetchModelBytes();
      emit({ stage: "initialising", percent: 100 });
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
      emit({ stage: "ready", percent: 100 });
      return session;
    })().catch((err) => {
      sessionPromise = null; // allow a retry
      emit({ stage: "error" });
      throw err;
    });
  }
  return sessionPromise;
}

// ---------------------------------------------------------------------
// Input check: brain MRI slices are grayscale (R = G = B). Clearly colourful
// images (photos, drawings, screenshots) are rejected before the model runs,
// because the model would force them into one of its 4 classes anyway.
// ---------------------------------------------------------------------
export class NotMriError extends Error {}

const COLOUR_DIFF = 25;          // a pixel counts as "colourful" above this channel difference
const MAX_COLOURFUL_SHARE = 0.05; // more than 5% colourful pixels -> not an MRI

function looksLikeGrayscaleScan(pixels) {
  const n = pixels.length / 4;
  let colourful = 0;
  for (let i = 0; i < n; i++) {
    const r = pixels[i * 4];
    const g = pixels[i * 4 + 1];
    const b = pixels[i * 4 + 2];
    if (Math.max(Math.abs(r - g), Math.abs(g - b), Math.abs(r - b)) > COLOUR_DIFF) colourful++;
  }
  return colourful / n <= MAX_COLOURFUL_SHARE;
}

// ---------------------------------------------------------------------
// Preprocessing: same as transforms.Resize((224,224)) + ToTensor + Normalize
// ---------------------------------------------------------------------
function preprocess(bitmap) {
  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);

  const n = IMG_SIZE * IMG_SIZE;
  const input = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      input[c * n + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  return { input, pixels: data };
}

// ---------------------------------------------------------------------
// Grad-CAM: ReLU -> bilinear upsample to 224 -> min-max -> jet colour -> blend
// ---------------------------------------------------------------------
function jet(v) {
  const clamp = (x) => Math.max(0, Math.min(1, x));
  return [clamp(1.5 - Math.abs(4 * v - 3)), clamp(1.5 - Math.abs(4 * v - 2)), clamp(1.5 - Math.abs(4 * v - 1))];
}

function camOverlay(cam, h, w, pixels) {
  const S = IMG_SIZE;
  const up = new Float32Array(S * S);
  for (let y = 0; y < S; y++) {
    let sy = ((y + 0.5) * h) / S - 0.5;
    sy = Math.max(0, Math.min(h - 1, sy));
    const y0 = Math.floor(sy);
    const y1 = Math.min(y0 + 1, h - 1);
    const wy = sy - y0;
    for (let x = 0; x < S; x++) {
      let sx = ((x + 0.5) * w) / S - 0.5;
      sx = Math.max(0, Math.min(w - 1, sx));
      const x0 = Math.floor(sx);
      const x1 = Math.min(x0 + 1, w - 1);
      const wx = sx - x0;
      const v =
        (1 - wy) * ((1 - wx) * Math.max(cam[y0 * w + x0], 0) + wx * Math.max(cam[y0 * w + x1], 0)) +
        wy * ((1 - wx) * Math.max(cam[y1 * w + x0], 0) + wx * Math.max(cam[y1 * w + x1], 0));
      up[y * S + x] = v;
    }
  }
  let min = Infinity;
  let max = -Infinity;
  for (const v of up) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const range = max - min || 1;

  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");
  const out = ctx.createImageData(S, S);
  for (let i = 0; i < S * S; i++) {
    const [r, g, b] = jet((up[i] - min) / range);
    out.data[i * 4] = pixels[i * 4] * 0.6 + r * 255 * 0.4;
    out.data[i * 4 + 1] = pixels[i * 4 + 1] * 0.6 + g * 255 * 0.4;
    out.data[i * 4 + 2] = pixels[i * 4 + 2] * 0.6 + b * 255 * 0.4;
    out.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(out, 0, 0);
  return canvas.toDataURL("image/png");
}

// ---------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------
export async function classifyImage(file) {
  const bitmap = await createImageBitmap(file);
  const { input, pixels } = preprocess(bitmap);
  if (bitmap.close) bitmap.close();

  if (!looksLikeGrayscaleScan(pixels)) {
    throw new NotMriError("This image is in colour, so it is not a brain MRI slice.");
  }

  if (isDemoMode) return mockResult();

  const session = await loadModel();

  const ort = window.ort;
  const output = await session.run({ input: new ort.Tensor("float32", input, [1, 3, IMG_SIZE, IMG_SIZE]) });

  const probs = Array.from(output.probs.data);
  const [, , h, w] = output.cams.dims;
  const idx = probs.indexOf(Math.max(...probs));
  const cam = output.cams.data.slice(idx * h * w, (idx + 1) * h * w);

  const confidences = CLASS_NAMES.map((label, i) => ({ label, confidence: probs[i] })).sort(
    (a, b) => b.confidence - a.confidence
  );

  return {
    top: confidences[0],
    confidences,
    heatmapUrl: camOverlay(cam, h, w, pixels),
    method: "Grad-CAM",
    demo: false,
  };
}

function mockResult() {
  return new Promise((resolve) =>
    setTimeout(
      () =>
        resolve({
          top: { label: "Glioma", confidence: 0.87 },
          confidences: [
            { label: "Glioma", confidence: 0.87 },
            { label: "Meningioma", confidence: 0.08 },
            { label: "Pituitary", confidence: 0.03 },
            { label: "No tumor", confidence: 0.02 },
          ],
          heatmapUrl: null,
          method: "Grad-CAM",
          demo: true,
        }),
      1500
    )
  );
}
