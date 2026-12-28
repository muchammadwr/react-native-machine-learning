import React from "react";
import { Image, ImageSourcePropType, Pressable, Text, View } from "react-native";
import { resolveBundledAssetUri } from "../utils/resolveAssetUri";

export interface SampleHandItem {
  id: string;
  label: string;
  subtitle: string;
  emoji: string;
  source: ImageSourcePropType;
}

const SAMPLE_HANDS: SampleHandItem[] = [
  {
    id: "open-palm",
    label: "Telapak Terbuka",
    subtitle: "5 Jari • Tangan Kanan",
    emoji: "✋",
    source: require("../../assets/samples/hand-open.jpg"),
  },
  {
    id: "peace-sign",
    label: "Tanda Damai",
    subtitle: "2 Jari • Victory",
    emoji: "✌️",
    source: require("../../assets/samples/hand-peace.jpg"),
  },
];

interface SampleGalleryProps {
  disabled: boolean;
  activeUri: string | null;
  onSelectSample: (uri: string) => void;
}

export function SampleGallery({
  disabled,
  activeUri,
  onSelectSample,
}: SampleGalleryProps) {
  return (
    <View className="gap-2.5">
      <View className="flex-row items-center justify-between">
        <Text className="text-slate-200 font-semibold text-sm">
          Coba Gambar Contoh
        </Text>
        <Text className="text-slate-400 text-xs">Ketuk untuk deteksi ML</Text>
      </View>

      <View className="flex-row gap-3">
        {SAMPLE_HANDS.map((sample) => {
          const sampleUri = resolveBundledAssetUri(sample.source);
          const isSelected = activeUri === sampleUri;

          return (
            <Pressable
              key={sample.id}
              disabled={disabled}
              onPress={() => {
                if (sampleUri) onSelectSample(sampleUri);
              }}
              className={`flex-1 flex-row items-center gap-3 p-2.5 rounded-2xl border ${
                isSelected
                  ? "bg-indigo-500/20 border-indigo-400"
                  : "bg-slate-900/90 border-slate-800 active:bg-slate-800"
              } ${disabled ? "opacity-50" : "opacity-100"}`}
            >
              <Image
                source={sample.source}
                className="w-12 h-12 rounded-xl bg-slate-800"
                resizeMode="cover"
              />
              <View className="flex-1">
                <Text className="text-white font-semibold text-xs" numberOfLines={1}>
                  {sample.emoji} {sample.label}
                </Text>
                <Text className="text-slate-400 text-[11px] mt-0.5" numberOfLines={1}>
                  {sample.subtitle}
                </Text>
              </View>
            </Pressable>
          );
        })}
      </View>
    </View>
  );
}
