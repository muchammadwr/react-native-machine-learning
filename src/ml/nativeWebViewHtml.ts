export const NATIVE_HAND_DETECTOR_HTML = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HandSense TensorFlow.js Engine</title>
  <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/@tensorflow-models/hand-pose-detection@2.0.1/dist/hand-pose-detection.min.js"></script>
</head>
<body>
<script>
  let detector = null;
  let activeBackend = "cpu";

  function postToRN(payload) {
    if (window.ReactNativeWebView && window.ReactNativeWebView.postMessage) {
      window.ReactNativeWebView.postMessage(JSON.stringify(payload));
    }
  }

  async function initModel() {
    try {
      postToRN({ type: "STATUS", status: "loading" });

      if (!window.tf || !window.handPoseDetection) {
        throw new Error("Library TensorFlow.js gagal dimuat dari CDN.");
      }

      try {
        await window.tf.setBackend("webgl");
        await window.tf.ready();
      } catch (_webglErr) {
        await window.tf.setBackend("cpu");
        await window.tf.ready();
      }
      activeBackend = (window.tf.getBackend() || "cpu").toUpperCase();

      const model = window.handPoseDetection.SupportedModels.MediaPipeHands;
      detector = await window.handPoseDetection.createDetector(model, {
        runtime: "tfjs",
        modelType: "full",
        maxHands: 2,
      });

      postToRN({ type: "STATUS", status: "ready", backend: activeBackend });
    } catch (err) {
      postToRN({
        type: "STATUS",
        status: "error",
        error: err && err.message ? err.message : String(err),
      });
    }
  }

  function runDetection(requestId, dataUri) {
    if (!detector) {
      postToRN({
        type: "RESULT",
        requestId,
        error: "Model TensorFlow.js belum siap. Coba muat ulang model.",
      });
      return;
    }

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = async () => {
      try {
        const imageWidth = img.naturalWidth || img.width || 1;
        const imageHeight = img.naturalHeight || img.height || 1;
        const t0 = performance.now();

        const predictions = await detector.estimateHands(img, {
          flipHorizontal: false,
          staticImageMode: true,
        });

        const elapsed = Math.max(1, Math.round(performance.now() - t0));

        const landmarks = (predictions || []).map((hand) =>
          (hand.keypoints || []).map((kp) => ({
            x: kp.x / imageWidth,
            y: kp.y / imageHeight,
            z: kp.z || 0,
          }))
        );

        const handedness = (predictions || []).map((hand) => [
          {
            categoryName: hand.handedness || "Right",
            displayName: hand.handedness || "Right",
            score: typeof hand.score === "number" ? hand.score : 0.95,
          },
        ]);

        postToRN({
          type: "RESULT",
          requestId,
          landmarks,
          handedness,
          backend: activeBackend,
          inferenceTimeMs: elapsed,
          imageWidth,
          imageHeight,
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
        error: "Gagal membaca data gambar di engine TensorFlow.js.",
      });
    };
    img.src = dataUri;
  }

  function handleIncoming(event) {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "DETECT") {
        runDetection(msg.requestId, msg.dataUri);
      } else if (msg.type === "RELOAD") {
        initModel();
      }
    } catch (_e) {}
  }

  window.addEventListener("message", handleIncoming);
  document.addEventListener("message", handleIncoming);

  initModel();
</script>
</body>
</html>`;
