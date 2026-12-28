export interface LandmarkPoint {
  x: number;
  y: number;
  z: number;
}

export interface HandBoundingBox {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
}

export interface FingerState {
  thumb: boolean;
  index: boolean;
  middle: boolean;
  ring: boolean;
  pinky: boolean;
}

export interface GestureLabel {
  id: string;
  name: string;
  englishName: string;
  emoji: string;
  description: string;
}

export interface GesturePrediction {
  gesture: GestureLabel;
  probability: number;
}

export interface DetectedHand {
  index: number;
  handedness: "Left" | "Right";
  handednessLabel: string;
  confidence: number;
  landmarks: LandmarkPoint[];
  boundingBox: HandBoundingBox;
  fingersUp: FingerState;
  fingerCount: number;
  gesture: GestureLabel;
  gestureConfidence: number;
  topPredictions: GesturePrediction[];
}

export interface HandDetectionResult {
  hands: DetectedHand[];
  inferenceTimeMs: number;
  imageWidth: number;
  imageHeight: number;
  engine: string;
  backend: string;
  classifierInfo: string;
}

export interface DetectionHistoryItem {
  id: string;
  uri: string;
  timestamp: string;
  handCount: number;
  primaryGesture: string;
  result: HandDetectionResult;
}

export type ModelStatus = "idle" | "loading" | "ready" | "error";
