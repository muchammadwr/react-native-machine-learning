import { GestureLabel, LandmarkPoint } from "../types/hand";

export interface GestureClassDefinition extends GestureLabel {
  classIndex: number;
}

export const GESTURE_CLASSES: GestureClassDefinition[] = [
  {
    classIndex: 0,
    id: "open_palm",
    name: "Telapak Terbuka",
    englishName: "Open Palm",
    emoji: "✋",
    description: "Kelima jari terbuka lebar dan terdeteksi jelas oleh model TensorFlow.",
  },
  {
    classIndex: 1,
    id: "fist",
    name: "Kepalan Tangan",
    englishName: "Closed Fist",
    emoji: "✊",
    description: "Seluruh jari dalam posisi mengepal rapat.",
  },
  {
    classIndex: 2,
    id: "peace",
    name: "Damai / Victory",
    englishName: "Peace Sign",
    emoji: "✌️",
    description: "Jari telunjuk dan jari tengah terangkat membentuk huruf V.",
  },
  {
    classIndex: 3,
    id: "thumbs_up",
    name: "Jempol / Bagus",
    englishName: "Thumbs Up",
    emoji: "👍",
    description: "Ibu jari terangkat ke atas sementara jari lainnya terlipat.",
  },
  {
    classIndex: 4,
    id: "thumbs_down",
    name: "Jempol Ke Bawah",
    englishName: "Thumbs Down",
    emoji: "👎",
    description: "Ibu jari mengarah ke bawah, keempat jari lainnya terlipat.",
  },
  {
    classIndex: 5,
    id: "pointing",
    name: "Menunjuk (1 Jari)",
    englishName: "Pointing Up",
    emoji: "☝️",
    description: "Hanya jari telunjuk yang terangkat lurus ke atas.",
  },
  {
    classIndex: 6,
    id: "ok",
    name: "Tanda OK",
    englishName: "OK Sign",
    emoji: "👌",
    description: "Ujung ibu jari dan telunjuk bertemu membentuk lingkaran, tiga jari lain terbuka.",
  },
  {
    classIndex: 7,
    id: "rock",
    name: "Rock On",
    englishName: "Rock Sign",
    emoji: "🤘",
    description: "Jari telunjuk dan kelingking terangkat bersama.",
  },
  {
    classIndex: 8,
    id: "ily",
    name: "I Love You",
    englishName: "ILY Sign",
    emoji: "🤟",
    description: "Ibu jari, telunjuk, dan kelingking terangkat bersamaan.",
  },
  {
    classIndex: 9,
    id: "shaka",
    name: "Shaka / Telepon",
    englishName: "Call Me",
    emoji: "🤙",
    description: "Ibu jari dan kelingking terbentang keluar, tiga jari tengah terlipat.",
  },
  {
    classIndex: 10,
    id: "three_four",
    name: "Tiga / Empat Jari",
    englishName: "Three or Four Fingers",
    emoji: "🖐️",
    description: "Tiga atau empat jari terdeteksi dalam posisi terbuka.",
  },
];

export const GESTURE_FEATURE_NAMES = [
  "thumb_pinky_ratio",
  "thumb_index_mcp_norm",
  "thumb_wrist_ratio",
  "index_wrist_ratio",
  "middle_wrist_ratio",
  "ring_wrist_ratio",
  "pinky_wrist_ratio",
  "index_mcp_ratio",
  "middle_mcp_ratio",
  "ring_mcp_ratio",
  "pinky_mcp_ratio",
  "thumb_straight_cos",
  "index_straight_cos",
  "middle_straight_cos",
  "ring_straight_cos",
  "pinky_straight_cos",
  "thumb_index_pinch_norm",
  "thumb_vertical_delta",
] as const;

export const GESTURE_FEATURE_DIM = GESTURE_FEATURE_NAMES.length;

function dist2D(a: LandmarkPoint, b: LandmarkPoint): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Cosine of continuation angle between vector (a -> b) and (b -> c).
 * Returns ~1.0 when finger is straight, and closer to -1.0 when strongly curled.
 */
function jointStraightnessCos(
  a: LandmarkPoint,
  b: LandmarkPoint,
  c: LandmarkPoint
): number {
  const v1x = b.x - a.x;
  const v1y = b.y - a.y;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const n1 = Math.hypot(v1x, v1y);
  const n2 = Math.hypot(v2x, v2y);
  if (n1 < 1e-6 || n2 < 1e-6) return 0;
  const cos = (v1x * v2x + v1y * v2y) / (n1 * n2);
  return Math.max(-1, Math.min(1, cos));
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

/**
 * Converts 21 hand landmarks into a scale- and translation-invariant
 * 18-dimensional feature vector used by the TensorFlow.js / scikit-learn gesture MLP.
 */
export function extractHandFeatures(landmarks: LandmarkPoint[]): number[] {
  if (landmarks.length < 21) {
    return new Array<number>(GESTURE_FEATURE_DIM).fill(0);
  }

  const wrist = landmarks[0];
  const palmScale = Math.max(dist2D(wrist, landmarks[9]), 1e-4);

  const thumbMcp = landmarks[2];
  const thumbIp = landmarks[3];
  const thumbTip = landmarks[4];
  const indexMcp = landmarks[5];
  const pinkyMcp = landmarks[17];

  const safeRatio = (num: number, den: number) =>
    clamp(num / Math.max(den, 1e-4), 0, 3.0);

  const thumbPinkyRatio = safeRatio(
    dist2D(thumbTip, pinkyMcp),
    dist2D(thumbIp, pinkyMcp)
  );
  const thumbIndexMcpNorm = clamp(dist2D(thumbTip, indexMcp) / palmScale, 0, 2.5);
  const thumbWristRatio = safeRatio(
    dist2D(thumbTip, wrist),
    dist2D(thumbMcp, wrist)
  );

  const indexWristRatio = safeRatio(
    dist2D(landmarks[8], wrist),
    dist2D(landmarks[6], wrist)
  );
  const middleWristRatio = safeRatio(
    dist2D(landmarks[12], wrist),
    dist2D(landmarks[10], wrist)
  );
  const ringWristRatio = safeRatio(
    dist2D(landmarks[16], wrist),
    dist2D(landmarks[14], wrist)
  );
  const pinkyWristRatio = safeRatio(
    dist2D(landmarks[20], wrist),
    dist2D(landmarks[18], wrist)
  );

  const indexMcpRatio = safeRatio(
    dist2D(landmarks[8], landmarks[5]),
    dist2D(landmarks[6], landmarks[5])
  );
  const middleMcpRatio = safeRatio(
    dist2D(landmarks[12], landmarks[9]),
    dist2D(landmarks[10], landmarks[9])
  );
  const ringMcpRatio = safeRatio(
    dist2D(landmarks[16], landmarks[13]),
    dist2D(landmarks[14], landmarks[13])
  );
  const pinkyMcpRatio = safeRatio(
    dist2D(landmarks[20], landmarks[17]),
    dist2D(landmarks[18], landmarks[17])
  );

  const thumbCos = jointStraightnessCos(thumbMcp, thumbIp, thumbTip);
  const indexCos = jointStraightnessCos(landmarks[5], landmarks[6], landmarks[8]);
  const middleCos = jointStraightnessCos(landmarks[9], landmarks[10], landmarks[12]);
  const ringCos = jointStraightnessCos(landmarks[13], landmarks[14], landmarks[16]);
  const pinkyCos = jointStraightnessCos(landmarks[17], landmarks[18], landmarks[20]);

  const thumbIndexPinchNorm = clamp(
    dist2D(thumbTip, landmarks[8]) / palmScale,
    0,
    2.5
  );
  const thumbVerticalDelta = clamp(
    (thumbTip.y - thumbMcp.y) / palmScale,
    -1.5,
    1.5
  );

  return [
    thumbPinkyRatio,
    thumbIndexMcpNorm,
    thumbWristRatio,
    indexWristRatio,
    middleWristRatio,
    ringWristRatio,
    pinkyWristRatio,
    indexMcpRatio,
    middleMcpRatio,
    ringMcpRatio,
    pinkyMcpRatio,
    thumbCos,
    indexCos,
    middleCos,
    ringCos,
    pinkyCos,
    thumbIndexPinchNorm,
    thumbVerticalDelta,
  ];
}
