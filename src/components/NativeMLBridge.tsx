import React, { useImperativeHandle, useRef } from "react";
import { View } from "react-native";
import WebView, { WebViewMessageEvent } from "react-native-webview";
import type { WebViewErrorEvent } from "react-native-webview/lib/WebViewTypes";
import { NATIVE_HAND_DETECTOR_HTML } from "../ml/nativeWebViewHtml";

export interface NativeMLBridgeHandle {
  postMessage: (data: string) => void;
}

export interface NativeMLBridgeProps {
  onMessageData: (raw: string) => void;
  onBridgeError: (message: string) => void;
}

const TypedWebView = WebView as unknown as React.ComponentType<
  Record<string, unknown> & { ref?: React.Ref<{ postMessage: (data: string) => void }> }
>;

export const NativeMLBridge = React.forwardRef<
  NativeMLBridgeHandle,
  NativeMLBridgeProps
>(function NativeMLBridgeNative({ onMessageData, onBridgeError }, ref) {
  const innerRef = useRef<{ postMessage: (data: string) => void } | null>(null);

  useImperativeHandle(ref, () => ({
    postMessage: (data: string) => {
      innerRef.current?.postMessage(data);
    },
  }));

  return (
    <View
      pointerEvents="none"
      style={{
        position: "absolute",
        width: 1,
        height: 1,
        opacity: 0,
        overflow: "hidden",
      }}
    >
      <TypedWebView
        ref={innerRef}
        originWhitelist={["*"]}
        source={{
          html: NATIVE_HAND_DETECTOR_HTML,
          baseUrl: "https://cdn.jsdelivr.net",
        }}
        javaScriptEnabled
        domStorageEnabled
        mixedContentMode="always"
        onMessage={(event: WebViewMessageEvent) => {
          onMessageData(event.nativeEvent.data);
        }}
        onError={(event: WebViewErrorEvent) => {
          onBridgeError(
            event.nativeEvent.description || "Gagal memuat WebView ML Engine."
          );
        }}
      />
    </View>
  );
});
