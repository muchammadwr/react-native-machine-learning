import React from "react";

export interface NativeMLBridgeHandle {
  postMessage: (data: string) => void;
}

export interface NativeMLBridgeProps {
  onMessageData: (raw: string) => void;
  onBridgeError: (message: string) => void;
}

export const NativeMLBridge = React.forwardRef<
  NativeMLBridgeHandle,
  NativeMLBridgeProps
>(function NativeMLBridgeWeb(_props, _ref) {
  return null;
});
