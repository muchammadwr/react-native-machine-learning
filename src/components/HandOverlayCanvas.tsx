import React, { useState } from "react";
import { Image, LayoutChangeEvent, Text, View } from "react-native";
import Svg, { Circle, G, Line, Rect, Text as SvgText } from "react-native-svg";
import { HandDetectionResult } from "../types/hand";
import {
  HAND_CONNECTIONS,
  LANDMARK_FINGER_COLOR,
} from "../ml/handAnalysis";

interface HandOverlayCanvasProps {
  imageUri: string;
  result: HandDetectionResult | null;
  showSkeleton: boolean;
  showBoundingBox: boolean;
  showLandmarks: boolean;
  isDetecting: boolean;
}

const HAND_ACCENT_COLORS = ["#6366f1", "#10b981"];

export function HandOverlayCanvas({
  imageUri,
  result,
  showSkeleton,
  showBoundingBox,
  showLandmarks,
  isDetecting,
}: HandOverlayCanvasProps) {
  const [boxSize, setBoxSize] = useState({ width: 0, height: 0 });
  const [naturalSize, setNaturalSize] = useState({ width: 4, height: 3 });

  const handleLayout = (event: LayoutChangeEvent) => {
    const { width, height } = event.nativeEvent.layout;
    if (width > 0 && height > 0) {
      setBoxSize({ width, height });
    }
  };

  const imgW = result?.imageWidth || naturalSize.width || 1;
  const imgH = result?.imageHeight || naturalSize.height || 1;

  // Compute exact letterboxed rectangle for resizeMode="contain"
  let drawnW = boxSize.width;
  let drawnH = boxSize.height;
  let offsetX = 0;
  let offsetY = 0;

  if (boxSize.width > 0 && boxSize.height > 0 && imgW > 0 && imgH > 0) {
    const imgRatio = imgW / imgH;
    const boxRatio = boxSize.width / boxSize.height;
    if (imgRatio > boxRatio) {
      drawnW = boxSize.width;
      drawnH = boxSize.width / imgRatio;
      offsetX = 0;
      offsetY = (boxSize.height - drawnH) / 2;
    } else {
      drawnH = boxSize.height;
      drawnW = boxSize.height * imgRatio;
      offsetX = (boxSize.width - drawnW) / 2;
      offsetY = 0;
    }
  }

  return (
    <View
      onLayout={handleLayout}
      className="relative w-full h-80 sm:h-96 bg-surface-900 rounded-2xl overflow-hidden border border-slate-700/80"
    >
      <Image
        source={{ uri: imageUri }}
        resizeMode="contain"
        className="w-full h-full"
        onLoad={(e) => {
          const src = e.nativeEvent?.source;
          if (src?.width && src?.height) {
            setNaturalSize({ width: src.width, height: src.height });
          }
        }}
      />

      {result && boxSize.width > 0 && boxSize.height > 0 && (
        <Svg
          width={boxSize.width}
          height={boxSize.height}
          style={{ position: "absolute", top: 0, left: 0 }}
        >
          {result.hands.map((hand, handIdx) => {
            const accent = HAND_ACCENT_COLORS[handIdx % HAND_ACCENT_COLORS.length];
            const bx = offsetX + hand.boundingBox.minX * drawnW;
            const by = offsetY + hand.boundingBox.minY * drawnH;
            const bw = hand.boundingBox.width * drawnW;
            const bh = hand.boundingBox.height * drawnH;
            const labelY = Math.max(18, by - 8);
            const labelText = `${hand.gesture.emoji} ${hand.handednessLabel} • ${Math.round(
              hand.confidence * 100
            )}%`;

            return (
              <G key={`hand-${handIdx}`}>
                {showBoundingBox && (
                  <>
                    <Rect
                      x={bx}
                      y={by}
                      width={bw}
                      height={bh}
                      rx={10}
                      ry={10}
                      fill={`${accent}18`}
                      stroke={accent}
                      strokeWidth={2.2}
                    />
                    <Rect
                      x={bx}
                      y={Math.max(4, labelY - 16)}
                      width={Math.min(drawnW - 8, Math.max(138, labelText.length * 6.8))}
                      height={22}
                      rx={6}
                      fill={accent}
                    />
                    <SvgText
                      x={bx + 8}
                      y={Math.max(19, labelY - 1)}
                      fill="#ffffff"
                      fontSize={11}
                      fontWeight="700"
                    >
                      {labelText}
                    </SvgText>
                  </>
                )}

                {showSkeleton &&
                  HAND_CONNECTIONS.map(([fromIdx, toIdx], connIdx) => {
                    const p1 = hand.landmarks[fromIdx];
                    const p2 = hand.landmarks[toIdx];
                    if (!p1 || !p2) return null;

                    return (
                      <Line
                        key={`conn-${handIdx}-${connIdx}`}
                        x1={offsetX + p1.x * drawnW}
                        y1={offsetY + p1.y * drawnH}
                        x2={offsetX + p2.x * drawnW}
                        y2={offsetY + p2.y * drawnH}
                        stroke="#e2e8f0"
                        strokeOpacity={0.85}
                        strokeWidth={2.2}
                        strokeLinecap="round"
                      />
                    );
                  })}

                {showLandmarks &&
                  hand.landmarks.map((pt, ptIdx) => (
                    <Circle
                      key={`pt-${handIdx}-${ptIdx}`}
                      cx={offsetX + pt.x * drawnW}
                      cy={offsetY + pt.y * drawnH}
                      r={ptIdx === 0 || ptIdx % 4 === 0 ? 4.4 : 3.2}
                      fill={LANDMARK_FINGER_COLOR(ptIdx)}
                      stroke="#0f172a"
                      strokeWidth={1.3}
                    />
                  ))}
              </G>
            );
          })}
        </Svg>
      )}

      {isDetecting && (
        <View className="absolute inset-0 bg-slate-950/65 items-center justify-center px-6">
          <View className="bg-slate-900/95 border border-indigo-500/40 px-5 py-3.5 rounded-2xl items-center">
            <Text className="text-indigo-300 font-semibold text-sm">
              Menganalisis 21 titik landmark tangan...
            </Text>
            <Text className="text-slate-400 text-xs mt-1">
              Menjalankan inferensi TensorFlow.js
            </Text>
          </View>
        </View>
      )}
    </View>
  );
}
