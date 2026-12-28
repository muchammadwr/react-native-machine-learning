import type {
  FilesetResolver as FilesetResolverType,
  HandLandmarker as HandLandmarkerType,
} from "@mediapipe/tasks-vision";
import { HandDetectionResult } from "../types/hand";
import { buildDetectedHands } from "./handAnalysis";

const VISION_ESM_CDN =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";
const WASM_CDN =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

interface MediaPipeVisionModule {
  FilesetResolver: typeof FilesetResolverType;
  HandLandmarker: typeof HandLandmarkerType;
}

let landmarkerInstance: HandLandmarkerType | null = null;
let initPromise: Promise<HandLandmarkerType> | null = null;

async function loadVisionModule(): Promise<MediaPipeVisionModule> {
  // Load via native browser dynamic import so Metro does not attempt to transform vision_bundle.mjs
  const dynamicImport = new Function("url", "return import(url)") as (
    url: string
  ) => Promise<MediaPipeVisionModule>;
  return dynamicImport(VISION_ESM_CDN);
}

export async function initWebHandLandmarker(): Promise<HandLandmarkerType> {
  if (landmarkerInstance) return landmarkerInstance;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    const { FilesetResolver, HandLandmarker } = await loadVisionModule();
    const vision = await FilesetResolver.forVisionTasks(WASM_CDN);

    try {
      landmarkerInstance = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: MODEL_URL,
          delegate: "GPU",
        },
        runningMode: "IMAGE",
        numHands: 2,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    } catch {
      landmarkerInstance = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: MODEL_URL,
          delegate: "CPU",
        },
        runningMode: "IMAGE",
        numHands: 2,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });
    }

    return landmarkerInstance;
  })();

  try {
    return await initPromise;
  } catch (err) {
    initPromise = null;
    throw err;
  }
}

function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () =>
      reject(new Error("Gagal memuat gambar untuk diproses oleh model ML."));
    img.src = src;
  });
}

export async function detectHandOnWeb(
  imageUri: string
): Promise<HandDetectionResult> {
  const landmarker = await initWebHandLandmarker();
  const img = await loadHtmlImage(imageUri);

  const startedAt = performance.now();
  const result = landmarker.detect(img);
  const elapsed = Math.round(performance.now() - startedAt);

  const hands = buildDetectedHands(
    result.landmarks ?? [],
    result.handedness ?? result.handednesses
  );

  return {
    hands,
    inferenceTimeMs: Math.max(1, elapsed),
    imageWidth: img.naturalWidth || img.width || 1,
    imageHeight: img.naturalHeight || img.height || 1,
    engine: "MediaPipe HandLandmarker (WebAssembly)",
  };
}
