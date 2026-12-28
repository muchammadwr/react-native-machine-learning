import "./global.css";
import React, { useCallback, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Image,
  Platform,
  Pressable,
  ScrollView,
  Text,
  View,
} from "react-native";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";
import { StatusBar } from "expo-status-bar";
import * as ImagePicker from "expo-image-picker";
import { Ionicons } from "@expo/vector-icons";

import { useHandDetector } from "./src/hooks/useHandDetector";
import { HandOverlayCanvas } from "./src/components/HandOverlayCanvas";
import { ResultSummaryCard } from "./src/components/ResultSummaryCard";
import { SampleGallery } from "./src/components/SampleGallery";
import { DetectionHistoryItem, HandDetectionResult } from "./src/types/hand";

function MainScreen() {
  const {
    modelStatus,
    modelError,
    isDetecting,
    detectImage,
    reloadModel,
    NativeBridgeElement,
  } = useHandDetector();

  const [selectedImageUri, setSelectedImageUri] = useState<string | null>(null);
  const [selectedBase64, setSelectedBase64] = useState<string | null>(null);
  const [result, setResult] = useState<HandDetectionResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [history, setHistory] = useState<DetectionHistoryItem[]>([]);

  const [showSkeleton, setShowSkeleton] = useState(true);
  const [showBoundingBox, setShowBoundingBox] = useState(true);
  const [showLandmarks, setShowLandmarks] = useState(true);

  const runHandDetection = useCallback(
    async (uri: string, base64?: string | null) => {
      setSelectedImageUri(uri);
      setSelectedBase64(base64 ?? null);
      setResult(null);
      setErrorMessage(null);

      try {
        const detection = await detectImage(uri, base64);
        setResult(detection);

        const primaryGesture =
          detection.hands.length > 0
            ? `${detection.hands[0].gesture.emoji} ${detection.hands[0].gesture.name}`
            : "Tidak terdeteksi";

        const timeString = new Date().toLocaleTimeString("id-ID", {
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        });

        setHistory((prev) => [
          {
            id: `${Date.now()}`,
            uri,
            timestamp: timeString,
            handCount: detection.hands.length,
            primaryGesture,
            result: detection,
          },
          ...prev.filter((item) => item.uri !== uri).slice(0, 4),
        ]);
      } catch (err) {
        const msg =
          err instanceof Error
            ? err.message
            : "Terjadi kesalahan saat mendeteksi gambar tangan.";
        setErrorMessage(msg);
      }
    },
    [detectImage]
  );

  const handlePickFromGallery = async () => {
    try {
      if (Platform.OS !== "web") {
        const permission =
          await ImagePicker.requestMediaLibraryPermissionsAsync();
        if (!permission.granted) {
          Alert.alert(
            "Izin Galeri Diperlukan",
            "Aktifkan izin akses foto agar aplikasi dapat membaca gambar tangan."
          );
          return;
        }
      }

      const pickerResult = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: ["images"],
        allowsEditing: false,
        quality: 0.85,
        base64: Platform.OS !== "web",
      });

      if (!pickerResult.canceled && pickerResult.assets[0]) {
        const asset = pickerResult.assets[0];
        await runHandDetection(asset.uri, asset.base64);
      }
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Gagal membuka galeri foto."
      );
    }
  };

  const handleCaptureCamera = async () => {
    try {
      if (Platform.OS !== "web") {
        const permission = await ImagePicker.requestCameraPermissionsAsync();
        if (!permission.granted) {
          Alert.alert(
            "Izin Kamera Diperlukan",
            "Aktifkan izin kamera untuk mengambil foto tangan secara langsung."
          );
          return;
        }
      }

      const cameraResult = await ImagePicker.launchCameraAsync({
        mediaTypes: ["images"],
        allowsEditing: false,
        quality: 0.85,
        base64: Platform.OS !== "web",
      });

      if (!cameraResult.canceled && cameraResult.assets[0]) {
        const asset = cameraResult.assets[0];
        await runHandDetection(asset.uri, asset.base64);
      }
    } catch (err) {
      setErrorMessage(
        err instanceof Error
          ? err.message
          : "Kamera tidak tersedia pada perangkat ini. Gunakan tombol Pilih Galeri."
      );
    }
  };

  const handleClear = () => {
    setSelectedImageUri(null);
    setSelectedBase64(null);
    setResult(null);
    setErrorMessage(null);
  };

  const isActionDisabled = isDetecting || modelStatus === "loading";

  return (
    <SafeAreaView className="flex-1 bg-surface-900">
      <StatusBar style="light" />
      {NativeBridgeElement}

      <ScrollView
        className="flex-1"
        contentContainerClassName="px-4 py-5 pb-12 max-w-2xl w-full self-center gap-5"
        showsVerticalScrollIndicator={false}
      >
        {/* Top Header */}
        <View className="flex-row items-center justify-between gap-3">
          <View className="flex-row items-center gap-3 flex-1">
            <View className="w-11 h-11 rounded-2xl bg-indigo-600 items-center justify-center shadow-lg">
              <Ionicons name="hand-left-outline" size={24} color="#ffffff" />
            </View>
            <View className="flex-1">
              <Text className="text-white font-bold text-xl tracking-tight">
                HandSense ML
              </Text>
              <Text className="text-slate-400 text-xs">
                TensorFlow.js • HandPose &amp; MLP Classifier
              </Text>
            </View>
          </View>

          {/* Model Status Badge */}
          <Pressable
            onPress={modelStatus === "error" ? reloadModel : undefined}
            className={`flex-row items-center gap-1.5 px-3 py-1.5 rounded-full border ${
              modelStatus === "ready"
                ? "bg-emerald-500/15 border-emerald-400/40"
                : modelStatus === "error"
                ? "bg-rose-500/15 border-rose-400/40"
                : "bg-amber-500/15 border-amber-400/40"
            }`}
          >
            {modelStatus === "loading" ? (
              <ActivityIndicator size="small" color="#fbbf24" />
            ) : (
              <View
                className={`w-2 h-2 rounded-full ${
                  modelStatus === "ready" ? "bg-emerald-400" : "bg-rose-400"
                }`}
              />
            )}
            <Text
              className={`text-xs font-semibold ${
                modelStatus === "ready"
                  ? "text-emerald-300"
                  : modelStatus === "error"
                  ? "text-rose-300"
                  : "text-amber-300"
              }`}
            >
              {modelStatus === "ready"
                ? "TF.js Siap"
                : modelStatus === "error"
                ? "Muat Ulang"
                : "Memuat TF.js..."}
            </Text>
          </Pressable>
        </View>

        {/* Model Error Banner */}
        {modelError && (
          <View className="bg-rose-500/10 border border-rose-500/40 rounded-2xl p-3.5 flex-row items-center justify-between gap-3">
            <View className="flex-1">
              <Text className="text-rose-300 font-semibold text-xs">
                Gagal memuat model Machine Learning
              </Text>
              <Text className="text-rose-200/80 text-xs mt-0.5">{modelError}</Text>
            </View>
            <Pressable
              onPress={reloadModel}
              className="bg-rose-500 px-3 py-1.5 rounded-xl"
            >
              <Text className="text-white text-xs font-bold">Coba Lagi</Text>
            </Pressable>
          </View>
        )}

        {/* Image Preview & Landmark Overlay Stage */}
        {selectedImageUri ? (
          <View className="gap-3">
            <HandOverlayCanvas
              imageUri={selectedImageUri}
              result={result}
              showSkeleton={showSkeleton}
              showBoundingBox={showBoundingBox}
              showLandmarks={showLandmarks}
              isDetecting={isDetecting}
            />

            {/* Overlay Controls */}
            <View className="flex-row flex-wrap items-center justify-between gap-2">
              <View className="flex-row flex-wrap gap-2">
                <Pressable
                  onPress={() => setShowSkeleton((v) => !v)}
                  className={`px-3 py-1.5 rounded-xl border ${
                    showSkeleton
                      ? "bg-indigo-500/20 border-indigo-400/60"
                      : "bg-slate-900 border-slate-700"
                  }`}
                >
                  <Text
                    className={`text-xs font-semibold ${
                      showSkeleton ? "text-indigo-200" : "text-slate-400"
                    }`}
                  >
                    Rangka
                  </Text>
                </Pressable>

                <Pressable
                  onPress={() => setShowBoundingBox((v) => !v)}
                  className={`px-3 py-1.5 rounded-xl border ${
                    showBoundingBox
                      ? "bg-indigo-500/20 border-indigo-400/60"
                      : "bg-slate-900 border-slate-700"
                  }`}
                >
                  <Text
                    className={`text-xs font-semibold ${
                      showBoundingBox ? "text-indigo-200" : "text-slate-400"
                    }`}
                  >
                    Kotak Deteksi
                  </Text>
                </Pressable>

                <Pressable
                  onPress={() => setShowLandmarks((v) => !v)}
                  className={`px-3 py-1.5 rounded-xl border ${
                    showLandmarks
                      ? "bg-indigo-500/20 border-indigo-400/60"
                      : "bg-slate-900 border-slate-700"
                  }`}
                >
                  <Text
                    className={`text-xs font-semibold ${
                      showLandmarks ? "text-indigo-200" : "text-slate-400"
                    }`}
                  >
                    21 Titik
                  </Text>
                </Pressable>
              </View>

              <View className="flex-row gap-2">
                <Pressable
                  disabled={isActionDisabled}
                  onPress={() =>
                    runHandDetection(selectedImageUri, selectedBase64)
                  }
                  className="px-3 py-1.5 rounded-xl bg-slate-800 border border-slate-700 active:bg-slate-700"
                >
                  <Text className="text-slate-200 text-xs font-semibold">
                    Scan Ulang
                  </Text>
                </Pressable>

                <Pressable
                  onPress={handleClear}
                  className="px-3 py-1.5 rounded-xl bg-slate-800 border border-slate-700 active:bg-slate-700"
                >
                  <Text className="text-rose-300 text-xs font-semibold">
                    Reset
                  </Text>
                </Pressable>
              </View>
            </View>
          </View>
        ) : (
          <View className="bg-slate-900/80 border-2 border-dashed border-slate-700/90 rounded-3xl p-8 items-center justify-center">
            <View className="w-16 h-16 rounded-2xl bg-indigo-500/15 border border-indigo-400/30 items-center justify-center mb-4">
              <Ionicons name="scan-outline" size={32} color="#818cf8" />
            </View>
            <Text className="text-white font-bold text-base text-center">
              Unggah atau Ambil Foto Tangan
            </Text>
            <Text className="text-slate-400 text-xs text-center mt-1.5 leading-5 max-w-xs">
              Model TensorFlow.js HandPose mendeteksi 21 titik sendi tangan, lalu
              jaringan saraf Sequential MLP (18 → 32 → 24 → 11) mengklasifikasi
              gestur beserta probabilitas softmax-nya.
            </Text>
          </View>
        )}

        {/* Primary Action Buttons */}
        <View className="flex-row gap-3">
          <Pressable
            disabled={isActionDisabled}
            onPress={handlePickFromGallery}
            className={`flex-1 flex-row items-center justify-center gap-2 py-3.5 px-4 rounded-2xl bg-indigo-600 active:bg-indigo-700 ${
              isActionDisabled ? "opacity-50" : "opacity-100"
            }`}
          >
            <Ionicons name="images-outline" size={18} color="#ffffff" />
            <Text className="text-white font-bold text-sm">Pilih Galeri</Text>
          </Pressable>

          <Pressable
            disabled={isActionDisabled}
            onPress={handleCaptureCamera}
            className={`flex-1 flex-row items-center justify-center gap-2 py-3.5 px-4 rounded-2xl bg-slate-800 border border-slate-700 active:bg-slate-700 ${
              isActionDisabled ? "opacity-50" : "opacity-100"
            }`}
          >
            <Ionicons name="camera-outline" size={18} color="#e2e8f0" />
            <Text className="text-slate-100 font-bold text-sm">
              Ambil Kamera
            </Text>
          </Pressable>
        </View>

        {/* Built-in Sample Images */}
        <SampleGallery
          disabled={isActionDisabled}
          activeUri={selectedImageUri}
          onSelectSample={(uri) => runHandDetection(uri)}
        />

        {/* Detection Error Alert */}
        {errorMessage && (
          <View className="bg-rose-500/10 border border-rose-500/40 rounded-2xl p-4">
            <Text className="text-rose-300 font-semibold text-sm">
              Deteksi Gagal
            </Text>
            <Text className="text-rose-200/80 text-xs mt-1 leading-5">
              {errorMessage}
            </Text>
          </View>
        )}

        {/* Detection Results */}
        {result && <ResultSummaryCard result={result} />}

        {/* Detection History */}
        {history.length > 0 && (
          <View className="gap-2.5">
            <Text className="text-slate-200 font-semibold text-sm">
              Riwayat Deteksi Terakhir
            </Text>
            <View className="gap-2">
              {history.map((item) => (
                <Pressable
                  key={item.id}
                  onPress={() => {
                    setSelectedImageUri(item.uri);
                    setResult(item.result);
                    setErrorMessage(null);
                  }}
                  className="flex-row items-center gap-3 p-2.5 bg-slate-900/90 border border-slate-800 rounded-2xl active:bg-slate-800"
                >
                  <Image
                    source={{ uri: item.uri }}
                    className="w-11 h-11 rounded-xl bg-slate-800"
                    resizeMode="cover"
                  />
                  <View className="flex-1">
                    <Text className="text-white font-semibold text-xs">
                      {item.primaryGesture}
                    </Text>
                    <Text className="text-slate-400 text-[11px] mt-0.5">
                      {item.handCount} tangan • {item.result.inferenceTimeMs} ms •{" "}
                      {item.timestamp}
                    </Text>
                  </View>
                  <Ionicons name="chevron-forward" size={16} color="#64748b" />
                </Pressable>
              ))}
            </View>
          </View>
        )}

        {/* Footer Info */}
        <View className="bg-slate-900/50 border border-slate-800/80 rounded-2xl p-3.5">
          <Text className="text-slate-400 text-[11px] text-center leading-4">
            Ditenagai oleh TensorFlow.js (HandPose Detection + Sequential MLP) •
            React Native Expo + TailwindCSS (NativeWind)
          </Text>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

export default function App() {
  return (
    <SafeAreaProvider>
      <MainScreen />
    </SafeAreaProvider>
  );
}
