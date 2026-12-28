import type * as TfType from "@tensorflow/tfjs";
import { GestureLabel, GesturePrediction, LandmarkPoint } from "../types/hand";
import {
  extractHandFeatures,
  GESTURE_CLASSES,
  GESTURE_FEATURE_DIM,
} from "./gestureFeatures";
import rawWeights from "./gestureModelWeights.json";

interface ExportedDenseLayer {
  name: string;
  activation: string;
  inDim: number;
  outDim: number;
  kernel: number[];
  bias: number[];
}

interface ExportedGestureModel {
  framework: string;
  modelType: string;
  architecture: string;
  inputDim: number;
  numClasses: number;
  classes: string[];
  trainingSummary: {
    epochs: number;
    trainSamples: number;
    valSamples: number;
    trainAccuracy: number;
    valAccuracy: number;
    valLoss: number;
  };
  scaler: {
    mean: number[];
    std: number[];
  };
  layers: ExportedDenseLayer[];
}

const modelArtifact = rawWeights as ExportedGestureModel;

export const GESTURE_MODEL_META = {
  framework: modelArtifact.framework,
  modelType: modelArtifact.modelType,
  architecture: modelArtifact.architecture,
  epochs: modelArtifact.trainingSummary.epochs,
  trainSamples: modelArtifact.trainingSummary.trainSamples,
  valAccuracy: modelArtifact.trainingSummary.valAccuracy,
  numClasses: modelArtifact.numClasses,
  inputDim: modelArtifact.inputDim,
};

let tfRuntime: typeof TfType | null = null;
let tfSequentialModel: TfType.Sequential | null = null;

/**
 * Builds an actual TensorFlow.js `tf.sequential()` LayersModel and loads
 * the trained dense kernels & biases from `gestureModelWeights.json`.
 */
export function initTfGestureClassifier(tf: typeof TfType): void {
  if (tfSequentialModel && tfRuntime === tf) {
    return;
  }

  const layers = modelArtifact.layers.map((layerSpec, idx) =>
    tf.layers.dense({
      ...(idx === 0 ? { inputShape: [layerSpec.inDim] } : {}),
      units: layerSpec.outDim,
      activation: layerSpec.activation === "softmax" ? "softmax" : "relu",
      name: layerSpec.name,
    })
  );

  const model = tf.sequential({ layers });

  modelArtifact.layers.forEach((layerSpec, idx) => {
    const kernelTensor = tf.tensor2d(layerSpec.kernel, [
      layerSpec.inDim,
      layerSpec.outDim,
    ]);
    const biasTensor = tf.tensor1d(layerSpec.bias);
    model.layers[idx].setWeights([kernelTensor, biasTensor]);
    kernelTensor.dispose();
    biasTensor.dispose();
  });

  tfRuntime = tf;
  tfSequentialModel = model;
}

function standardizeFeatures(raw: number[]): number[] {
  const { mean, std } = modelArtifact.scaler;
  const scaled = new Array<number>(GESTURE_FEATURE_DIM);
  for (let i = 0; i < GESTURE_FEATURE_DIM; i++) {
    const denom = std[i] || 1;
    scaled[i] = (raw[i] - mean[i]) / denom;
  }
  return scaled;
}

function softmax(logits: number[]): number[] {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((acc, v) => acc + v, 0) || 1;
  return exps.map((v) => v / sum);
}

/**
 * Pure TypeScript forward pass using the exact exported TensorFlow.js / scikit-learn
 * MLP weights (used on native JS thread when TF.js Layers isn't mounted).
 */
function runExportedMlpForward(scaledFeatures: number[]): number[] {
  let activations = scaledFeatures;

  for (const layer of modelArtifact.layers) {
    const next = new Array<number>(layer.outDim);
    for (let o = 0; o < layer.outDim; o++) {
      let sum = layer.bias[o];
      for (let i = 0; i < layer.inDim; i++) {
        sum += activations[i] * layer.kernel[i * layer.outDim + o];
      }
      next[o] = layer.activation === "relu" ? Math.max(0, sum) : sum;
    }
    activations = layer.activation === "softmax" ? softmax(next) : next;
  }

  return activations;
}

function predictProbabilities(scaledFeatures: number[]): number[] {
  if (tfRuntime && tfSequentialModel) {
    const tf = tfRuntime;
    const model = tfSequentialModel;
    return tf.tidy(() => {
      const input = tf.tensor2d([scaledFeatures], [1, GESTURE_FEATURE_DIM]);
      const output = model.predict(input) as TfType.Tensor;
      return Array.from(output.dataSync());
    });
  }
  return runExportedMlpForward(scaledFeatures);
}

export interface GestureClassificationOutput {
  gesture: GestureLabel;
  confidence: number;
  topPredictions: GesturePrediction[];
  usedTfLayers: boolean;
}

/**
 * Classifies a 21-landmark hand pose using the trained TensorFlow.js Sequential MLP
 * and returns the top gesture + Top-3 softmax probability distribution.
 */
export function classifyGestureWithModel(
  landmarks: LandmarkPoint[]
): GestureClassificationOutput {
  const rawFeatures = extractHandFeatures(landmarks);
  const scaledFeatures = standardizeFeatures(rawFeatures);
  const probabilities = predictProbabilities(scaledFeatures);

  const ranked: GesturePrediction[] = GESTURE_CLASSES.map((cls, idx) => ({
    gesture: {
      id: cls.id,
      name: cls.name,
      englishName: cls.englishName,
      emoji: cls.emoji,
      description: cls.description,
    },
    probability: probabilities[idx] ?? 0,
  })).sort((a, b) => b.probability - a.probability);

  const best = ranked[0] ?? {
    gesture: GESTURE_CLASSES[0],
    probability: 0,
  };

  return {
    gesture: best.gesture,
    confidence: best.probability,
    topPredictions: ranked.slice(0, 3),
    usedTfLayers: Boolean(tfRuntime && tfSequentialModel),
  };
}
