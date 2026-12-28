import * as tf from "@tensorflow/tfjs";
import * as handPoseDetection from "@tensorflow-models/hand-pose-detection";
import { HandDetectionResult, LandmarkPoint } from "../types/hand";
import { buildDetectedHands, RawHandednessCategory } from "./handAnalysis";
import {
  GESTURE_MODEL_META,
  initTfGestureClassifier,
} from "./tfGestureClassifier";

let detectorInstance: handPoseDetection.HandDetector | null = null;
let initPromise: Promise<handPoseDetection.HandDetector> | null = null;

async function ensureTfBackend(): Promise<string> {
  try {
    await tf.setBackend("webgl");
    await tf.ready();
    return tf.getBackend() || "webgl";
  } catch {
    await tf.setBackend("cpu");
    await tf.ready();
    return tf.getBackend() || "cpu";
  }
}

export async function initWebHandDetector(): Promise<handPoseDetection.HandDetector> {
  if (detectorInstance) return detectorInstance;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    await ensureTfBackend();

    // Initialize our custom trained TensorFlow.js Sequential MLP gesture classifier
    initTfGestureClassifier(tf);

    // Initialize TensorFlow.js Hand Pose Detection GraphModels (detector + 3D landmarks)
    const model = handPoseDetection.SupportedModels.MediaPipeHands;
    detectorInstance = await handPoseDetection.createDetector(model, {
      runtime: "tfjs",
      modelType: "full",
      maxHands: 2,
    });

    return detectorInstance;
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
      reject(new Error("Gagal memuat gambar untuk diproses oleh model TensorFlow.js."));
    img.src = src;
  });
}

export async function detectHandOnWeb(
  imageUri: string
): Promise<HandDetectionResult> {
  const detector = await initWebHandDetector();
  const img = await loadHtmlImage(imageUri);

  const imageWidth = img.naturalWidth || img.width || 1;
  const imageHeight = img.naturalHeight || img.height || 1;

  const startedAt = performance.now();
  const predictions = await detector.estimateHands(img, {
    flipHorizontal: false,
    staticImageMode: true,
  });
  const elapsed = Math.round(performance.now() - startedAt);

  const landmarksList: LandmarkPoint[][] = predictions.map((hand) =>
    hand.keypoints.map((kp) => ({
      x: kp.x / imageWidth,
      y: kp.y / imageHeight,
      z: kp.z ?? 0,
    }))
  );

  const handednessList: RawHandednessCategory[][] = predictions.map((hand) => [
    {
      categoryName: hand.handedness,
      displayName: hand.handedness,
      score: hand.score,
    },
  ]);

  const hands = buildDetectedHands(landmarksList, handednessList);
  const backend = (tf.getBackend() || "cpu").toUpperCase();

  return {
    hands,
    inferenceTimeMs: Math.max(1, elapsed),
    imageWidth,
    imageHeight,
    engine: `TensorFlow.js v${tf.version.tfjs} (HandPose + Sequential MLP)`,
    backend,
    classifierInfo: `${GESTURE_MODEL_META.modelType} (${GESTURE_MODEL_META.architecture})`,
  };
}
