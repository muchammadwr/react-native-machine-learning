import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Platform } from "react-native";
import { ImageManipulator, SaveFormat } from "expo-image-manipulator";
import {
  HandDetectionResult,
  LandmarkPoint,
  ModelStatus,
} from "../types/hand";
import { buildDetectedHands, RawHandednessCategory } from "../ml/handAnalysis";
import {
  NativeMLBridge,
  NativeMLBridgeHandle,
} from "../components/NativeMLBridge";

interface PendingRequest {
  resolve: (result: HandDetectionResult) => void;
  reject: (error: Error) => void;
  timeoutId: ReturnType<typeof setTimeout>;
}

interface NativeBridgeMessage {
  type: "STATUS" | "RESULT";
  status?: ModelStatus;
  error?: string;
  requestId?: string;
  landmarks?: LandmarkPoint[][];
  handedness?: RawHandednessCategory[][];
  inferenceTimeMs?: number;
  imageWidth?: number;
  imageHeight?: number;
}

export function useHandDetector() {
  const [modelStatus, setModelStatus] = useState<ModelStatus>("loading");
  const [modelError, setModelError] = useState<string | null>(null);
  const [isDetecting, setIsDetecting] = useState(false);

  const bridgeRef = useRef<NativeMLBridgeHandle | null>(null);
  const pendingRef = useRef<Map<string, PendingRequest>>(new Map());
  const requestSeqRef = useRef(0);

  const initWebEngine = useCallback(async () => {
    setModelStatus("loading");
    setModelError(null);
    try {
      const { initWebHandLandmarker } = await import("../ml/webHandDetector");
      await initWebHandLandmarker();
      setModelStatus("ready");
    } catch (err) {
      setModelStatus("error");
      setModelError(
        err instanceof Error
          ? err.message
          : "Gagal memuat model MediaPipe HandLandmarker."
      );
    }
  }, []);

  useEffect(() => {
    if (Platform.OS === "web") {
      initWebEngine();
    }
  }, [initWebEngine]);

  const handleMessageData = useCallback((rawData: string) => {
    try {
      const msg = JSON.parse(rawData) as NativeBridgeMessage;

      if (msg.type === "STATUS") {
        if (msg.status) setModelStatus(msg.status);
        setModelError(msg.error ?? null);
        return;
      }

      if (msg.type === "RESULT" && msg.requestId) {
        const pending = pendingRef.current.get(msg.requestId);
        if (!pending) return;

        clearTimeout(pending.timeoutId);
        pendingRef.current.delete(msg.requestId);

        if (msg.error) {
          pending.reject(new Error(msg.error));
          return;
        }

        const hands = buildDetectedHands(
          msg.landmarks ?? [],
          msg.handedness ?? []
        );

        pending.resolve({
          hands,
          inferenceTimeMs: msg.inferenceTimeMs ?? 1,
          imageWidth: msg.imageWidth ?? 1,
          imageHeight: msg.imageHeight ?? 1,
          engine: "MediaPipe HandLandmarker (WebView Bridge)",
        });
      }
    } catch {
      // Ignore malformed messages from WebView
    }
  }, []);

  const handleBridgeError = useCallback((message: string) => {
    setModelStatus("error");
    setModelError(message);
  }, []);

  const reloadModel = useCallback(() => {
    if (Platform.OS === "web") {
      initWebEngine();
      return;
    }
    setModelStatus("loading");
    setModelError(null);
    bridgeRef.current?.postMessage(JSON.stringify({ type: "RELOAD" }));
  }, [initWebEngine]);

  const detectImage = useCallback(
    async (
      uri: string,
      existingBase64?: string | null
    ): Promise<HandDetectionResult> => {
      setIsDetecting(true);
      try {
        if (Platform.OS === "web") {
          const { detectHandOnWeb } = await import("../ml/webHandDetector");
          const result = await detectHandOnWeb(uri);
          setModelStatus("ready");
          return result;
        }

        // Native iOS / Android: resize image for snappy ML inference and pass as data URI to hidden WebView
        let dataUri: string;
        if (uri.startsWith("data:image/")) {
          dataUri = uri;
        } else if (existingBase64) {
          dataUri = `data:image/jpeg;base64,${existingBase64}`;
        } else {
          const context = ImageManipulator.manipulate(uri);
          context.resize({ width: 720 });
          const imageRef = await context.renderAsync();
          const saved = await imageRef.saveAsync({
            compress: 0.85,
            format: SaveFormat.JPEG,
            base64: true,
          });
          if (!saved.base64) {
            throw new Error("Gagal mengonversi gambar ke format base64.");
          }
          dataUri = `data:image/jpeg;base64,${saved.base64}`;
        }

        if (!bridgeRef.current) {
          throw new Error("Engine deteksi tangan belum aktif.");
        }

        const requestId = `req_${++requestSeqRef.current}`;

        return await new Promise<HandDetectionResult>((resolve, reject) => {
          const timeoutId = setTimeout(() => {
            pendingRef.current.delete(requestId);
            reject(
              new Error(
                "Waktu deteksi habis. Pastikan koneksi internet aktif saat pertama kali memuat model ML."
              )
            );
          }, 25000);

          pendingRef.current.set(requestId, { resolve, reject, timeoutId });

          bridgeRef.current?.postMessage(
            JSON.stringify({
              type: "DETECT",
              requestId,
              dataUri,
            })
          );
        });
      } finally {
        setIsDetecting(false);
      }
    },
    []
  );

  const NativeBridgeElement = useMemo(
    () => (
      <NativeMLBridge
        ref={bridgeRef}
        onMessageData={handleMessageData}
        onBridgeError={handleBridgeError}
      />
    ),
    [handleBridgeError, handleMessageData]
  );

  return {
    modelStatus,
    modelError,
    isDetecting,
    detectImage,
    reloadModel,
    NativeBridgeElement,
  };
}
