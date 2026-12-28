import {
  DetectedHand,
  FingerState,
  HandBoundingBox,
  LandmarkPoint,
} from "../types/hand";
import { classifyGestureWithModel } from "./tfGestureClassifier";

export const HAND_CONNECTIONS: [number, number][] = [
  // Thumb
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  // Index
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  // Middle
  [0, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  // Ring
  [0, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  // Pinky
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
  // Palm knuckles
  [5, 9],
  [9, 13],
  [13, 17],
];

export const LANDMARK_FINGER_COLOR = (index: number): string => {
  if (index === 0) return "#f8fafc"; // Wrist
  if (index <= 4) return "#fb7185"; // Thumb (rose)
  if (index <= 8) return "#38bdf8"; // Index (sky)
  if (index <= 12) return "#818cf8"; // Middle (indigo)
  if (index <= 16) return "#c084fc"; // Ring (purple)
  return "#34d399"; // Pinky (emerald)
};

function dist2D(a: LandmarkPoint, b: LandmarkPoint): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

export function computeBoundingBox(landmarks: LandmarkPoint[]): HandBoundingBox {
  let minX = 1;
  let minY = 1;
  let maxX = 0;
  let maxY = 0;

  for (const pt of landmarks) {
    if (pt.x < minX) minX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y > maxY) maxY = pt.y;
  }

  const padX = Math.max(0.025, (maxX - minX) * 0.12);
  const padY = Math.max(0.025, (maxY - minY) * 0.12);

  minX = Math.max(0, minX - padX);
  minY = Math.max(0, minY - padY);
  maxX = Math.min(1, maxX + padX);
  maxY = Math.min(1, maxY + padY);

  return {
    minX,
    minY,
    maxX,
    maxY,
    width: Math.max(0, maxX - minX),
    height: Math.max(0, maxY - minY),
  };
}

export function detectFingersUp(landmarks: LandmarkPoint[]): FingerState {
  if (landmarks.length < 21) {
    return { thumb: false, index: false, middle: false, ring: false, pinky: false };
  }

  const wrist = landmarks[0];
  const palmScale = Math.max(dist2D(wrist, landmarks[9]), 0.001);

  const thumbTip = landmarks[4];
  const thumbIp = landmarks[3];
  const thumbMcp = landmarks[2];
  const indexMcp = landmarks[5];
  const pinkyMcp = landmarks[17];

  const thumbOutFromPalm =
    dist2D(thumbTip, pinkyMcp) > dist2D(thumbIp, pinkyMcp) * 1.07 &&
    dist2D(thumbTip, indexMcp) > palmScale * 0.42 &&
    dist2D(thumbTip, wrist) > dist2D(thumbMcp, wrist) * 1.08;

  const isFingerExtended = (
    mcpIdx: number,
    pipIdx: number,
    dipIdx: number,
    tipIdx: number
  ): boolean => {
    const mcp = landmarks[mcpIdx];
    const pip = landmarks[pipIdx];
    const dip = landmarks[dipIdx];
    const tip = landmarks[tipIdx];

    const tipToWrist = dist2D(tip, wrist);
    const pipToWrist = dist2D(pip, wrist);
    const dipToWrist = dist2D(dip, wrist);
    const tipToMcp = dist2D(tip, mcp);
    const pipToMcp = dist2D(pip, mcp);

    return (
      tipToWrist > pipToWrist * 1.12 &&
      tipToWrist > dipToWrist * 1.02 &&
      tipToMcp > pipToMcp * 1.15
    );
  };

  return {
    thumb: thumbOutFromPalm,
    index: isFingerExtended(5, 6, 7, 8),
    middle: isFingerExtended(9, 10, 11, 12),
    ring: isFingerExtended(13, 14, 15, 16),
    pinky: isFingerExtended(17, 18, 19, 20),
  };
}

export interface RawHandednessCategory {
  categoryName?: string;
  displayName?: string;
  score?: number;
}

export function buildDetectedHands(
  landmarksList: LandmarkPoint[][],
  handednessList?: RawHandednessCategory[][]
): DetectedHand[] {
  return landmarksList.map((rawLandmarks, idx) => {
    const landmarks: LandmarkPoint[] = rawLandmarks.map((pt) => ({
      x: Number(pt.x),
      y: Number(pt.y),
      z: Number(pt.z ?? 0),
    }));

    const topCategory = handednessList?.[idx]?.[0];
    const rawSide = topCategory?.categoryName ?? topCategory?.displayName ?? "Right";
    const handedness: "Left" | "Right" = rawSide === "Left" ? "Left" : "Right";
    const confidence =
      typeof topCategory?.score === "number" ? topCategory.score : 0.95;

    const fingersUp = detectFingersUp(landmarks);
    const fingerCount = [
      fingersUp.thumb,
      fingersUp.index,
      fingersUp.middle,
      fingersUp.ring,
      fingersUp.pinky,
    ].filter(Boolean).length;

    const classification = classifyGestureWithModel(landmarks);

    return {
      index: idx,
      handedness,
      handednessLabel: handedness === "Left" ? "Tangan Kiri" : "Tangan Kanan",
      confidence,
      landmarks,
      boundingBox: computeBoundingBox(landmarks),
      fingersUp,
      fingerCount,
      gesture: classification.gesture,
      gestureConfidence: classification.confidence,
      topPredictions: classification.topPredictions,
    };
  });
}
