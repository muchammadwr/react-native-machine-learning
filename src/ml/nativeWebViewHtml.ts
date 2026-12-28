export const NATIVE_HAND_DETECTOR_HTML = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HandSense ML Engine</title>
</head>
<body>
<script type="module">
  import { FilesetResolver, HandLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";

  const WASM_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
  const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

  let handLandmarker = null;

  function postToRN(payload) {
    if (window.ReactNativeWebView && window.ReactNativeWebView.postMessage) {
      window.ReactNativeWebView.postMessage(JSON.stringify(payload));
    }
  }

  async function initModel() {
    try {
      postToRN({ type: "STATUS", status: "loading" });
      const vision = await FilesetResolver.forVisionTasks(WASM_CDN);
      try {
        handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
          runningMode: "IMAGE",
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      } catch (_gpuErr) {
        handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
          runningMode: "IMAGE",
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      }
      postToRN({ type: "STATUS", status: "ready" });
    } catch (err) {
      postToRN({
        type: "STATUS",
        status: "error",
        error: err && err.message ? err.message : String(err),
      });
    }
  }

  function runDetection(requestId, dataUri) {
    if (!handLandmarker) {
      postToRN({
        type: "RESULT",
        requestId,
        error: "Model ML belum siap. Coba muat ulang model.",
      });
      return;
    }

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      try {
        const t0 = performance.now();
        const res = handLandmarker.detect(img);
        const elapsed = Math.max(1, Math.round(performance.now() - t0));
        postToRN({
          type: "RESULT",
          requestId,
          landmarks: res.landmarks || [],
          handedness: res.handedness || res.handednesses || [],
          inferenceTimeMs: elapsed,
          imageWidth: img.naturalWidth || img.width || 1,
          imageHeight: img.naturalHeight || img.height || 1,
        });
      } catch (err) {
        postToRN({
          type: "RESULT",
          requestId,
          error: err && err.message ? err.message : String(err),
        });
      }
    };
    img.onerror = () => {
      postToRN({
        type: "RESULT",
        requestId,
        error: "Gagal membaca data gambar di engine ML.",
      });
    };
    img.src = dataUri;
  }

  window.addEventListener("message", (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "DETECT") {
        runDetection(msg.requestId, msg.dataUri);
      } else if (msg.type === "RELOAD") {
        initModel();
      }
    } catch (_e) {}
  });

  document.addEventListener("message", (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "DETECT") {
        runDetection(msg.requestId, msg.dataUri);
      } else if (msg.type === "RELOAD") {
        initModel();
      }
    } catch (_e) {}
  });

  initModel();
</script>
</body>
</html>`;
