/**
 * Train a TensorFlow.js Sequential Neural Network (MLP) for Hand Gesture Classification.
 *
 * Run with:
 *   node scripts/train-gesture-model.mjs
 *
 * Outputs trained weights + StandardScaler parameters to:
 *   src/ml/gestureModelWeights.json
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as tf from "@tensorflow/tfjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUTPUT_PATH = path.resolve(__dirname, "../src/ml/gestureModelWeights.json");

const CLASS_IDS = [
  "open_palm",   // 0
  "fist",        // 1
  "peace",       // 2
  "thumbs_up",   // 3
  "thumbs_down", // 4
  "pointing",    // 5
  "ok",          // 6
  "rock",        // 7
  "ily",         // 8
  "shaka",       // 9
  "three_four",  // 10
];

// Deterministic PRNG (Mulberry32) for reproducible training runs
function createRng(seed = 20261228) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randRange(rng, min, max) {
  return min + (max - min) * rng();
}

function randGauss(rng, mean, std) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + z * std;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Generates a realistic 18-dim hand landmark feature vector matching
 * `extractHandFeatures()` for a given finger configuration and gesture pose.
 */
function sampleFeatureVector(rng, spec) {
  const { thumb, index, middle, ring, pinky, pinch = false, thumbDir = "neutral" } = spec;

  const sampleThumb = (isUp) => {
    if (isUp) {
      return {
        pinkyRatio: clamp(randGauss(rng, 1.24, 0.08), 1.07, 1.55),
        indexMcpNorm: clamp(randGauss(rng, 0.72, 0.14), 0.42, 1.25),
        wristRatio: clamp(randGauss(rng, 1.38, 0.12), 1.10, 1.85),
        cos: clamp(randGauss(rng, 0.85, 0.12), 0.35, 1.0),
      };
    }
    return {
      pinkyRatio: clamp(randGauss(rng, 0.90, 0.09), 0.60, 1.05),
      indexMcpNorm: clamp(randGauss(rng, 0.30, 0.09), 0.08, 0.48),
      wristRatio: clamp(randGauss(rng, 1.00, 0.09), 0.72, 1.14),
      cos: clamp(randGauss(rng, 0.20, 0.32), -0.8, 0.78),
    };
  };

  const sampleFinger = (isUp) => {
    if (isUp) {
      return {
        wristRatio: clamp(randGauss(rng, 1.44, 0.12), 1.13, 1.88),
        mcpRatio: clamp(randGauss(rng, 1.72, 0.18), 1.22, 2.35),
        cos: clamp(randGauss(rng, 0.92, 0.08), 0.50, 1.0),
      };
    }
    return {
      wristRatio: clamp(randGauss(rng, 0.80, 0.14), 0.40, 1.08),
      mcpRatio: clamp(randGauss(rng, 0.84, 0.16), 0.32, 1.13),
      cos: clamp(randGauss(rng, -0.45, 0.32), -1.0, 0.35),
    };
  };

  const t = sampleThumb(thumb);
  const fIdx = sampleFinger(index);
  const fMid = sampleFinger(middle);
  const fRing = sampleFinger(ring);
  const fPnk = sampleFinger(pinky);

  let pinchNorm;
  if (pinch) {
    pinchNorm = clamp(randGauss(rng, 0.16, 0.07), 0.02, 0.33);
    // In OK sign, index is curved into a ring meeting the thumb
    fIdx.wristRatio = clamp(randGauss(rng, 1.05, 0.11), 0.78, 1.25);
    fIdx.mcpRatio = clamp(randGauss(rng, 1.12, 0.14), 0.80, 1.38);
    fIdx.cos = clamp(randGauss(rng, -0.05, 0.25), -0.65, 0.45);
    t.indexMcpNorm = clamp(randGauss(rng, 0.42, 0.09), 0.22, 0.62);
  } else if (thumb && index) {
    pinchNorm = clamp(randGauss(rng, 1.08, 0.22), 0.48, 1.85);
  } else if (!thumb && !index) {
    pinchNorm = clamp(randGauss(rng, 0.46, 0.14), 0.18, 0.85);
  } else {
    pinchNorm = clamp(randGauss(rng, 0.92, 0.22), 0.42, 1.65);
  }

  let thumbVerticalDelta;
  if (thumbDir === "up") {
    thumbVerticalDelta = clamp(randGauss(rng, -0.58, 0.18), -1.25, -0.18);
  } else if (thumbDir === "down") {
    thumbVerticalDelta = clamp(randGauss(rng, 0.58, 0.18), 0.18, 1.25);
  } else {
    thumbVerticalDelta = clamp(randRange(rng, -0.55, 0.25), -1.0, 0.8);
  }

  return [
    t.pinkyRatio,
    t.indexMcpNorm,
    t.wristRatio,
    fIdx.wristRatio,
    fMid.wristRatio,
    fRing.wristRatio,
    fPnk.wristRatio,
    fIdx.mcpRatio,
    fMid.mcpRatio,
    fRing.mcpRatio,
    fPnk.mcpRatio,
    t.cos,
    fIdx.cos,
    fMid.cos,
    fRing.cos,
    fPnk.cos,
    pinchNorm,
    thumbVerticalDelta,
  ];
}

function buildDataset(samplesPerClass = 420) {
  const rng = createRng(20261228);
  const X = [];
  const y = [];

  const threeFourVariants = [
    { thumb: false, index: true, middle: true, ring: true, pinky: false },
    { thumb: true, index: true, middle: true, ring: false, pinky: false },
    { thumb: false, index: true, middle: true, ring: true, pinky: true },
    { thumb: true, index: true, middle: true, ring: true, pinky: false },
  ];

  const classGenerators = [
    // 0: open_palm
    () => ({ thumb: true, index: true, middle: true, ring: true, pinky: true }),
    // 1: fist
    () => ({ thumb: false, index: false, middle: false, ring: false, pinky: false }),
    // 2: peace
    () => ({ thumb: false, index: true, middle: true, ring: false, pinky: false }),
    // 3: thumbs_up
    () => ({ thumb: true, index: false, middle: false, ring: false, pinky: false, thumbDir: "up" }),
    // 4: thumbs_down
    () => ({ thumb: true, index: false, middle: false, ring: false, pinky: false, thumbDir: "down" }),
    // 5: pointing
    () => ({ thumb: false, index: true, middle: false, ring: false, pinky: false }),
    // 6: ok
    () => ({ thumb: false, index: false, middle: true, ring: true, pinky: true, pinch: true }),
    // 7: rock
    () => ({ thumb: false, index: true, middle: false, ring: false, pinky: true }),
    // 8: ily
    () => ({ thumb: true, index: true, middle: false, ring: false, pinky: true }),
    // 9: shaka
    () => ({ thumb: true, index: false, middle: false, ring: false, pinky: true }),
    // 10: three_four
    () => threeFourVariants[Math.floor(rng() * threeFourVariants.length)],
  ];

  for (let classIdx = 0; classIdx < classGenerators.length; classIdx++) {
    for (let i = 0; i < samplesPerClass; i++) {
      const spec = classGenerators[classIdx]();
      X.push(sampleFeatureVector(rng, spec));
      y.push(classIdx);
    }
  }

  // Deterministic Fisher-Yates shuffle
  const indices = Array.from({ length: X.length }, (_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  return {
    X: indices.map((i) => X[i]),
    y: indices.map((i) => y[i]),
  };
}

function fitStandardScaler(matrix) {
  const numFeatures = matrix[0].length;
  const n = matrix.length;
  const mean = new Array(numFeatures).fill(0);
  const std = new Array(numFeatures).fill(0);

  for (const row of matrix) {
    for (let j = 0; j < numFeatures; j++) {
      mean[j] += row[j];
    }
  }
  for (let j = 0; j < numFeatures; j++) {
    mean[j] /= n;
  }

  for (const row of matrix) {
    for (let j = 0; j < numFeatures; j++) {
      const diff = row[j] - mean[j];
      std[j] += diff * diff;
    }
  }
  for (let j = 0; j < numFeatures; j++) {
    std[j] = Math.sqrt(std[j] / n) || 1;
  }

  return { mean, std };
}

function transformWithScaler(matrix, scaler) {
  return matrix.map((row) =>
    row.map((val, j) => (val - scaler.mean[j]) / scaler.std[j])
  );
}

function roundArray(arr, decimals = 6) {
  const factor = 10 ** decimals;
  return Array.from(arr, (v) => Math.round(v * factor) / factor);
}

async function main() {
  await tf.ready();
  console.log(`TensorFlow.js v${tf.version.tfjs} (backend: ${tf.getBackend()})`);

  const { X, y } = buildDataset(450);
  const splitIdx = Math.floor(X.length * 0.8);

  const XTrainRaw = X.slice(0, splitIdx);
  const yTrainRaw = y.slice(0, splitIdx);
  const XValRaw = X.slice(splitIdx);
  const yValRaw = y.slice(splitIdx);

  const scaler = fitStandardScaler(XTrainRaw);
  const XTrain = transformWithScaler(XTrainRaw, scaler);
  const XVal = transformWithScaler(XValRaw, scaler);

  const numFeatures = XTrain[0].length;
  const numClasses = CLASS_IDS.length;

  const xTrainTensor = tf.tensor2d(XTrain);
  const yTrainTensor = tf.oneHot(tf.tensor1d(yTrainRaw, "int32"), numClasses);
  const xValTensor = tf.tensor2d(XVal);
  const yValTensor = tf.oneHot(tf.tensor1d(yValRaw, "int32"), numClasses);

  // Build TensorFlow.js Sequential MLP Model
  const model = tf.sequential({
    layers: [
      tf.layers.dense({
        inputShape: [numFeatures],
        units: 32,
        activation: "relu",
        kernelInitializer: "heNormal",
        name: "dense_hidden_1",
      }),
      tf.layers.dense({
        units: 24,
        activation: "relu",
        kernelInitializer: "heNormal",
        name: "dense_hidden_2",
      }),
      tf.layers.dense({
        units: numClasses,
        activation: "softmax",
        name: "dense_output",
      }),
    ],
  });

  model.compile({
    optimizer: tf.train.adam(0.008),
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"],
  });

  const epochs = 40;
  console.log(
    `Training TensorFlow.js MLP (${numFeatures} -> 32 -> 24 -> ${numClasses}) on ${XTrain.length} samples...`
  );

  const history = await model.fit(xTrainTensor, yTrainTensor, {
    epochs,
    batchSize: 64,
    validationData: [xValTensor, yValTensor],
    shuffle: true,
    verbose: 0,
  });

  const trainAcc = Number(history.history.acc.at(-1));
  const valAcc = Number(history.history.val_acc.at(-1));
  const valLoss = Number(history.history.val_loss.at(-1));

  console.log(
    `Training complete! Train Acc: ${(trainAcc * 100).toFixed(2)}% | Val Acc: ${(
      valAcc * 100
    ).toFixed(2)}% | Val Loss: ${valLoss.toFixed(4)}`
  );

  // Export dense layer weights cleanly for bundled runtime inference
  const exportedLayers = model.layers.map((layer) => {
    const [kernelTensor, biasTensor] = layer.getWeights();
    const kernelShape = kernelTensor.shape;
    const kernel = roundArray(kernelTensor.dataSync());
    const bias = roundArray(biasTensor.dataSync());
    const config = layer.getConfig();
    return {
      name: layer.name,
      activation: config.activation,
      inDim: kernelShape[0],
      outDim: kernelShape[1],
      kernel,
      bias,
    };
  });

  const artifact = {
    framework: `TensorFlow.js v${tf.version.tfjs}`,
    modelType: "Sequential MLP Classifier",
    architecture: `${numFeatures} -> 32 (ReLU) -> 24 (ReLU) -> ${numClasses} (Softmax)`,
    inputDim: numFeatures,
    numClasses,
    classes: CLASS_IDS,
    trainingSummary: {
      epochs,
      trainSamples: XTrain.length,
      valSamples: XVal.length,
      trainAccuracy: Number(trainAcc.toFixed(4)),
      valAccuracy: Number(valAcc.toFixed(4)),
      valLoss: Number(valLoss.toFixed(4)),
    },
    scaler: {
      mean: roundArray(scaler.mean),
      std: roundArray(scaler.std),
    },
    layers: exportedLayers,
  };

  fs.writeFileSync(OUTPUT_PATH, JSON.stringify(artifact, null, 2) + "\n", "utf8");
  console.log(`Saved trained TensorFlow.js weights to ${OUTPUT_PATH}`);

  tf.dispose([xTrainTensor, yTrainTensor, xValTensor, yValTensor]);
  model.dispose();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
