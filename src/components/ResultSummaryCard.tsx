import React from "react";
import { Text, View } from "react-native";
import { DetectedHand, HandDetectionResult } from "../types/hand";

interface ResultSummaryCardProps {
  result: HandDetectionResult;
}

const FINGER_LABELS: {
  key: keyof DetectedHand["fingersUp"];
  label: string;
  color: string;
}[] = [
  { key: "thumb", label: "Jempol", color: "bg-rose-500/20 border-rose-400/50 text-rose-200" },
  { key: "index", label: "Telunjuk", color: "bg-sky-500/20 border-sky-400/50 text-sky-200" },
  { key: "middle", label: "Tengah", color: "bg-indigo-500/20 border-indigo-400/50 text-indigo-200" },
  { key: "ring", label: "Manis", color: "bg-purple-500/20 border-purple-400/50 text-purple-200" },
  { key: "pinky", label: "Kelingking", color: "bg-emerald-500/20 border-emerald-400/50 text-emerald-200" },
];

export function ResultSummaryCard({ result }: ResultSummaryCardProps) {
  const handCount = result.hands.length;

  return (
    <View className="gap-3">
      {/* Metric Strip */}
      <View className="flex-row gap-2.5">
        <View className="flex-1 bg-slate-900/90 border border-slate-800 rounded-2xl p-3.5">
          <Text className="text-slate-400 text-xs font-medium">Tangan Terdeteksi</Text>
          <Text className="text-white text-2xl font-bold mt-1">{handCount}</Text>
          <Text className="text-emerald-400 text-[11px] mt-0.5">
            {handCount > 0 ? "Objek Tangan Valid" : "Tidak Ada Tangan"}
          </Text>
        </View>

        <View className="flex-1 bg-slate-900/90 border border-slate-800 rounded-2xl p-3.5">
          <Text className="text-slate-400 text-xs font-medium">Waktu Inferensi</Text>
          <Text className="text-indigo-300 text-2xl font-bold mt-1">
            {result.inferenceTimeMs} ms
          </Text>
          <Text className="text-slate-400 text-[11px] mt-0.5">
            Backend: {result.backend}
          </Text>
        </View>

        <View className="flex-1 bg-slate-900/90 border border-slate-800 rounded-2xl p-3.5">
          <Text className="text-slate-400 text-xs font-medium">Keypoints</Text>
          <Text className="text-cyan-300 text-2xl font-bold mt-1">
            {handCount * 21}
          </Text>
          <Text className="text-slate-400 text-[11px] mt-0.5">21 titik / tangan</Text>
        </View>
      </View>

      {/* Active TensorFlow Model Banner */}
      <View className="bg-indigo-950/40 border border-indigo-500/30 rounded-2xl px-3.5 py-2.5 gap-0.5">
        <Text className="text-indigo-200 text-xs font-semibold">
          {result.engine}
        </Text>
        <Text className="text-slate-400 text-[11px]">
          Classifier: {result.classifierInfo} • {result.imageWidth} × {result.imageHeight} px
        </Text>
      </View>

      {/* No Hand State */}
      {handCount === 0 ? (
        <View className="bg-amber-500/10 border border-amber-500/30 rounded-2xl p-4">
          <Text className="text-amber-300 font-semibold text-sm">
            Tangan tidak terdeteksi pada gambar ini
          </Text>
          <Text className="text-amber-100/80 text-xs mt-1 leading-5">
            Pastikan tangan terlihat jelas dengan pencahayaan cukup, tidak buram, dan
            tidak terlalu jauh dari kamera, lalu coba lagi.
          </Text>
        </View>
      ) : (
        result.hands.map((hand, idx) => {
          const detectionPct = Math.round(hand.confidence * 100);
          const gesturePct = Math.round(hand.gestureConfidence * 100);

          return (
            <View
              key={`card-hand-${idx}`}
              className="bg-slate-900/95 border border-slate-800 rounded-2xl p-4 gap-3.5"
            >
              {/* Header row */}
              <View className="flex-row items-center justify-between">
                <View className="flex-row items-center gap-3 flex-1">
                  <View className="w-12 h-12 rounded-2xl bg-indigo-500/20 border border-indigo-400/30 items-center justify-center">
                    <Text className="text-2xl">{hand.gesture.emoji}</Text>
                  </View>
                  <View className="flex-1">
                    <Text className="text-white font-bold text-base">
                      {hand.gesture.name}
                    </Text>
                    <Text className="text-slate-400 text-xs mt-0.5">
                      {hand.handednessLabel} • {hand.fingerCount} jari terbuka
                    </Text>
                  </View>
                </View>

                <View className="bg-emerald-500/15 border border-emerald-400/40 px-3 py-1.5 rounded-full">
                  <Text className="text-emerald-300 text-xs font-bold">
                    {gesturePct}% Softmax
                  </Text>
                </View>
              </View>

              {/* Description */}
              <Text className="text-slate-300 text-xs leading-5">
                {hand.gesture.description}
              </Text>

              {/* Hand detection confidence bar */}
              <View className="gap-1.5">
                <View className="flex-row justify-between">
                  <Text className="text-slate-400 text-[11px] font-medium">
                    Skor Deteksi Tangan (TensorFlow HandPose)
                  </Text>
                  <Text className="text-slate-200 text-[11px] font-semibold">
                    {(hand.confidence * 100).toFixed(1)}%
                  </Text>
                </View>
                <View className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
                  <View
                    className="h-full bg-indigo-500 rounded-full"
                    style={{ width: `${Math.min(100, Math.max(4, detectionPct))}%` }}
                  />
                </View>
              </View>

              {/* Top-3 Neural Network Gesture Probabilities */}
              {hand.topPredictions.length > 0 && (
                <View className="gap-2 bg-slate-950/60 border border-slate-800/80 rounded-xl p-3">
                  <Text className="text-slate-300 text-[11px] font-semibold">
                    Distribusi Probabilitas Neural Network (Top-3):
                  </Text>
                  {hand.topPredictions.map((pred, predIdx) => {
                    const probPct = Math.round(pred.probability * 1000) / 10;
                    return (
                      <View key={pred.gesture.id} className="gap-1">
                        <View className="flex-row justify-between items-center">
                          <Text className="text-slate-200 text-[11px]">
                            {pred.gesture.emoji} {pred.gesture.name}
                          </Text>
                          <Text
                            className={`text-[11px] font-semibold ${
                              predIdx === 0 ? "text-emerald-300" : "text-slate-400"
                            }`}
                          >
                            {probPct.toFixed(1)}%
                          </Text>
                        </View>
                        <View className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden">
                          <View
                            className={`h-full rounded-full ${
                              predIdx === 0 ? "bg-emerald-400" : "bg-slate-500"
                            }`}
                            style={{
                              width: `${Math.min(100, Math.max(2, probPct))}%`,
                            }}
                          />
                        </View>
                      </View>
                    );
                  })}
                </View>
              )}

              {/* Finger status chips */}
              <View className="gap-2">
                <Text className="text-slate-400 text-[11px] font-medium">
                  Status Deteksi Jari:
                </Text>
                <View className="flex-row flex-wrap gap-2">
                  {FINGER_LABELS.map((finger) => {
                    const isUp = hand.fingersUp[finger.key];
                    return (
                      <View
                        key={finger.key}
                        className={`px-2.5 py-1 rounded-lg border ${
                          isUp
                            ? finger.color
                            : "bg-slate-800/70 border-slate-700/60"
                        }`}
                      >
                        <Text
                          className={`text-[11px] font-semibold ${
                            isUp ? "text-white" : "text-slate-500"
                          }`}
                        >
                          {isUp ? "● " : "○ "}
                          {finger.label}
                        </Text>
                      </View>
                    );
                  })}
                </View>
              </View>
            </View>
          );
        })
      )}
    </View>
  );
}
