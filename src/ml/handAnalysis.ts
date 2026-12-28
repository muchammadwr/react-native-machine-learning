import {
  DetectedHand,
  FingerState,
  GestureLabel,
  HandBoundingBox,
  LandmarkPoint,
} from "../types/hand";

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

  // Thumb: compare tip vs IP distance to pinky MCP (17) and index MCP (5)
  const thumbTip = landmarks[4];
  const thumbIp = landmarks[3];
  const thumbMcp = landmarks[2];
  const indexMcp = landmarks[5];
  const pinkyMcp = landmarks[17];

  const thumbOutFromPalm =
    dist2D(thumbTip, pinkyMcp) > dist2D(thumbIp, pinkyMcp) * 1.07 &&
    dist2D(thumbTip, indexMcp) > palmScale * 0.42 &&
    dist2D(thumbTip, wrist) > dist2D(thumbMcp, wrist) * 1.08;

  const isFingerExtended = (mcpIdx: number, pipIdx: number, dipIdx: number, tipIdx: number): boolean => {
    const mcp = landmarks[mcpIdx];
    const pip = landmarks[pipIdx];
    const dip = landmarks[dipIdx];
    const tip = landmarks[tipIdx];

    const tipToWrist = dist2D(tip, wrist);
    const pipToWrist = dist2D(pip, wrist);
    const dipToWrist = dist2D(dip, wrist);
    const tipToMcp = dist2D(tip, mcp);
    const pipToMcp = dist2D(pip, mcp);

    return tipToWrist > pipToWrist * 1.12 && tipToWrist > dipToWrist * 1.02 && tipToMcp > pipToMcp * 1.15;
  };

  return {
    thumb: thumbOutFromPalm,
    index: isFingerExtended(5, 6, 7, 8),
    middle: isFingerExtended(9, 10, 11, 12),
    ring: isFingerExtended(13, 14, 15, 16),
    pinky: isFingerExtended(17, 18, 19, 20),
  };
}

export function classifyGesture(
  landmarks: LandmarkPoint[],
  fingers: FingerState
): GestureLabel {
  const count = [
    fingers.thumb,
    fingers.index,
    fingers.middle,
    fingers.ring,
    fingers.pinky,
  ].filter(Boolean).length;

  const palmScale = Math.max(dist2D(landmarks[0], landmarks[9]), 0.001);
  const thumbIndexDist = dist2D(landmarks[4], landmarks[8]);

  // OK sign: thumb tip and index tip touching while middle, ring, pinky are up
  if (
    thumbIndexDist < palmScale * 0.35 &&
    fingers.middle &&
    fingers.ring &&
    fingers.pinky
  ) {
    return {
      id: "ok",
      name: "Tanda OK",
      englishName: "OK Sign",
      emoji: "👌",
      description: "Ujung ibu jari dan telunjuk bertemu membentuk lingkaran.",
    };
  }

  if (count === 0) {
    return {
      id: "fist",
      name: "Kepalan Tangan",
      englishName: "Closed Fist",
      emoji: "✊",
      description: "Seluruh jari dalam posisi mengepal.",
    };
  }

  if (count === 5) {
    return {
      id: "open_palm",
      name: "Telapak Terbuka",
      englishName: "Open Palm",
      emoji: "✋",
      description: "Kelima jari terbuka lebar dan terdeteksi jelas.",
    };
  }

  if (count === 1 && fingers.thumb) {
    const isDown = landmarks[4].y > landmarks[2].y + palmScale * 0.15;
    if (isDown) {
      return {
        id: "thumbs_down",
        name: "Jempol Ke Bawah",
        englishName: "Thumbs Down",
        emoji: "👎",
        description: "Ibu jari mengarah ke bawah, jari lainnya terlipat.",
      };
    }
    return {
      id: "thumbs_up",
      name: "Jempol / Bagus",
      englishName: "Thumbs Up",
      emoji: "👍",
      description: "Ibu jari terangkat ke atas sebagai tanda setuju.",
    };
  }

  if (count === 1 && fingers.index) {
    return {
      id: "pointing",
      name: "Menunjuk (1 Jari)",
      englishName: "Pointing Up",
      emoji: "☝️",
      description: "Hanya jari telunjuk yang terangkat lurus.",
    };
  }

  if (count === 2 && fingers.index && fingers.middle) {
    return {
      id: "peace",
      name: "Damai / Victory",
      englishName: "Peace Sign",
      emoji: "✌️",
      description: "Jari telunjuk dan jari tengah terangkat membentuk huruf V.",
    };
  }

  if (count === 2 && fingers.thumb && fingers.pinky) {
    return {
      id: "shaka",
      name: "Shaka / Telepon",
      englishName: "Call Me",
      emoji: "🤙",
      description: "Ibu jari dan kelingking terbentang keluar.",
    };
  }

  if (count === 2 && fingers.index && fingers.pinky) {
    return {
      id: "rock",
      name: "Rock On",
      englishName: "Rock Sign",
      emoji: "🤘",
      description: "Jari telunjuk dan kelingking terangkat.",
    };
  }

  if (count === 3 && fingers.thumb && fingers.index && fingers.pinky) {
    return {
      id: "ily",
      name: "I Love You",
      englishName: "ILY Sign",
      emoji: "🤟",
      description: "Ibu jari, telunjuk, dan kelingking terangkat bersamaan.",
    };
  }

  if (count === 3) {
    return {
      id: "three",
      name: "Tiga Jari",
      englishName: "Three Fingers",
      emoji: "3️⃣",
      description: "Tiga jari terdeteksi dalam posisi terbuka.",
    };
  }

  if (count === 4) {
    return {
      id: "four",
      name: "Empat Jari",
      englishName: "Four Fingers",
      emoji: "4️⃣",
      description: "Empat jari terdeteksi dalam posisi terbuka.",
    };
  }

  return {
    id: "hand_pose",
    name: `Tangan (${count} Jari)`,
    englishName: "Custom Hand Pose",
    emoji: "🤚",
    description: `${count} jari terdeteksi dalam posisi terbuka.`,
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
    const confidence = typeof topCategory?.score === "number" ? topCategory.score : 0.95;

    const fingersUp = detectFingersUp(landmarks);
    const fingerCount = [
      fingersUp.thumb,
      fingersUp.index,
      fingersUp.middle,
      fingersUp.ring,
      fingersUp.pinky,
    ].filter(Boolean).length;

    return {
      index: idx,
      handedness,
      handednessLabel: handedness === "Left" ? "Tangan Kiri" : "Tangan Kanan",
      confidence,
      landmarks,
      boundingBox: computeBoundingBox(landmarks),
      fingersUp,
      fingerCount,
      gesture: classifyGesture(landmarks, fingersUp),
    };
  });
}
