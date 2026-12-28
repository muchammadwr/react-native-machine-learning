"""
Contoh alternatif pelatihan model klasifikasi gestur tangan menggunakan scikit-learn.
Output JSON-nya menggunakan format bobot & StandardScaler yang sama persis
dengan `src/ml/gestureModelWeights.json` sehingga bisa langsung dipakai oleh aplikasi React Native!

Cara menjalankan (opsional, di virtual environment Python):
    python -m venv .venv
    .venv/Scripts/activate
    pip install scikit-learn numpy
    python scripts/train_gesture_model_sklearn.py
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASS_IDS = [
    "open_palm",
    "fist",
    "peace",
    "thumbs_up",
    "thumbs_down",
    "pointing",
    "ok",
    "rock",
    "ily",
    "shaka",
    "three_four",
]


def sample_feature_vector(rng: np.random.Generator, spec: dict) -> list[float]:
    thumb = spec["thumb"]
    index = spec["index"]
    middle = spec["middle"]
    ring = spec["ring"]
    pinky = spec["pinky"]
    pinch = spec.get("pinch", False)
    thumb_dir = spec.get("thumb_dir", "neutral")

    def sample_thumb(is_up: bool) -> dict[str, float]:
        if is_up:
            return {
                "pinky_ratio": float(np.clip(rng.normal(1.24, 0.08), 1.07, 1.55)),
                "index_mcp_norm": float(np.clip(rng.normal(0.72, 0.14), 0.42, 1.25)),
                "wrist_ratio": float(np.clip(rng.normal(1.38, 0.12), 1.10, 1.85)),
                "cos": float(np.clip(rng.normal(0.85, 0.12), 0.35, 1.0)),
            }
        return {
            "pinky_ratio": float(np.clip(rng.normal(0.90, 0.09), 0.60, 1.05)),
            "index_mcp_norm": float(np.clip(rng.normal(0.30, 0.09), 0.08, 0.48)),
            "wrist_ratio": float(np.clip(rng.normal(1.00, 0.09), 0.72, 1.14)),
            "cos": float(np.clip(rng.normal(0.20, 0.32), -0.8, 0.78)),
        }

    def sample_finger(is_up: bool) -> dict[str, float]:
        if is_up:
            return {
                "wrist_ratio": float(np.clip(rng.normal(1.44, 0.12), 1.13, 1.88)),
                "mcp_ratio": float(np.clip(rng.normal(1.72, 0.18), 1.22, 2.35)),
                "cos": float(np.clip(rng.normal(0.92, 0.08), 0.50, 1.0)),
            }
        return {
            "wrist_ratio": float(np.clip(rng.normal(0.80, 0.14), 0.40, 1.08)),
            "mcp_ratio": float(np.clip(rng.normal(0.84, 0.16), 0.32, 1.13)),
            "cos": float(np.clip(rng.normal(-0.45, 0.32), -1.0, 0.35)),
        }

    t = sample_thumb(thumb)
    f_idx = sample_finger(index)
    f_mid = sample_finger(middle)
    f_ring = sample_finger(ring)
    f_pnk = sample_finger(pinky)

    if pinch:
        pinch_norm = float(np.clip(rng.normal(0.16, 0.07), 0.02, 0.33))
        f_idx["wrist_ratio"] = float(np.clip(rng.normal(1.05, 0.11), 0.78, 1.25))
        f_idx["mcp_ratio"] = float(np.clip(rng.normal(1.12, 0.14), 0.80, 1.38))
        f_idx["cos"] = float(np.clip(rng.normal(-0.05, 0.25), -0.65, 0.45))
        t["index_mcp_norm"] = float(np.clip(rng.normal(0.42, 0.09), 0.22, 0.62))
    elif thumb and index:
        pinch_norm = float(np.clip(rng.normal(1.08, 0.22), 0.48, 1.85))
    elif not thumb and not index:
        pinch_norm = float(np.clip(rng.normal(0.46, 0.14), 0.18, 0.85))
    else:
        pinch_norm = float(np.clip(rng.normal(0.92, 0.22), 0.42, 1.65))

    if thumb_dir == "up":
        thumb_vertical_delta = float(np.clip(rng.normal(-0.58, 0.18), -1.25, -0.18))
    elif thumb_dir == "down":
        thumb_vertical_delta = float(np.clip(rng.normal(0.58, 0.18), 0.18, 1.25))
    else:
        thumb_vertical_delta = float(np.clip(rng.uniform(-0.55, 0.25), -1.0, 0.8))

    return [
        t["pinky_ratio"],
        t["index_mcp_norm"],
        t["wrist_ratio"],
        f_idx["wrist_ratio"],
        f_mid["wrist_ratio"],
        f_ring["wrist_ratio"],
        f_pnk["wrist_ratio"],
        f_idx["mcp_ratio"],
        f_mid["mcp_ratio"],
        f_ring["mcp_ratio"],
        f_pnk["mcp_ratio"],
        t["cos"],
        f_idx["cos"],
        f_mid["cos"],
        f_ring["cos"],
        f_pnk["cos"],
        pinch_norm,
        thumb_vertical_delta,
    ]


def build_dataset(samples_per_class: int = 450):
    rng = np.random.default_rng(20261228)
    three_four_variants = [
        {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": False},
        {"thumb": True, "index": True, "middle": True, "ring": False, "pinky": False},
        {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": True},
        {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": False},
    ]
    specs = [
        lambda: {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        lambda: {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False},
        lambda: {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
        lambda: {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False, "thumb_dir": "up"},
        lambda: {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False, "thumb_dir": "down"},
        lambda: {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False},
        lambda: {"thumb": False, "index": False, "middle": True, "ring": True, "pinky": True, "pinch": True},
        lambda: {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": True},
        lambda: {"thumb": True, "index": True, "middle": False, "ring": False, "pinky": True},
        lambda: {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": True},
        lambda: three_four_variants[int(rng.integers(0, len(three_four_variants)))],
    ]

    X, y = [], []
    for class_idx, gen in enumerate(specs):
        for _ in range(samples_per_class):
            X.append(sample_feature_vector(rng, gen()))
            y.append(class_idx)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def main():
    X, y = build_dataset(450)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 24),
                    activation="relu",
                    solver="adam",
                    max_iter=200,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    train_acc = float(pipeline.score(X_train, y_train))
    val_acc = float(pipeline.score(X_val, y_val))
    print(f"scikit-learn MLPClassifier | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    scaler: StandardScaler = pipeline.named_steps["scaler"]
    mlp: MLPClassifier = pipeline.named_steps["mlp"]

    layers = []
    for idx, (coef, intercept) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        is_output = idx == len(mlp.coefs_) - 1
        layers.append(
            {
                "name": "dense_output" if is_output else f"dense_hidden_{idx + 1}",
                "activation": "softmax" if is_output else "relu",
                "inDim": int(coef.shape[0]),
                "outDim": int(coef.shape[1]),
                "kernel": [round(float(v), 6) for v in coef.flatten()],
                "bias": [round(float(v), 6) for v in intercept.flatten()],
            }
        )

    artifact = {
        "framework": "scikit-learn MLPClassifier",
        "modelType": "StandardScaler + MLPClassifier",
        "architecture": f"{X.shape[1]} -> 32 (ReLU) -> 24 (ReLU) -> {len(CLASS_IDS)} (Softmax)",
        "inputDim": int(X.shape[1]),
        "numClasses": len(CLASS_IDS),
        "classes": CLASS_IDS,
        "trainingSummary": {
            "epochs": int(mlp.n_iter_),
            "trainSamples": int(len(X_train)),
            "valSamples": int(len(X_val)),
            "trainAccuracy": round(train_acc, 4),
            "valAccuracy": round(val_acc, 4),
            "valLoss": round(float(mlp.loss_), 4),
        },
        "scaler": {
            "mean": [round(float(v), 6) for v in scaler.mean_],
            "std": [round(float(v), 6) for v in scaler.scale_],
        },
        "layers": layers,
    }

    out_path = Path(__file__).resolve().parent.parent / "src" / "ml" / "gestureModelWeights.json"
    out_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"Exported scikit-learn weights to {out_path}")


if __name__ == "__main__":
    main()
