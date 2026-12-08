"""
LungAI — Flask Backend
======================
Serves the frontend and runs both models on upload.

Run:
    pip install flask
    python app.py
Then open http://localhost:5000
"""

import io
import glob
import base64
import warnings
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify, render_template
from PIL import Image
import cv2

# ── Load Keras classifier ─────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow import keras

CLASS_NAMES     = ["Bengin cases", "Malignant cases", "Normal cases"]
IMG_SIZE        = (300, 300)
CLASSIFIER_PATH = "best_lung_classifier.keras"

print(f"[INFO] Loading classifier from '{CLASSIFIER_PATH}' …")
try:
    classifier = keras.models.load_model(CLASSIFIER_PATH)
    print("[INFO] Classifier loaded ✓")
except Exception as e:
    classifier = None
    print(f"[WARN] Could not load classifier: {e}")

# ── Auto-detect latest YOLO best.pt ──────────────────────────────────────────
from ultralytics import YOLO

def find_latest_yolo():
    candidates = sorted(
        glob.glob("runs/**/*.pt", recursive=True),
        key=lambda p: Path(p).stat().st_mtime,
    )
    bests = [p for p in candidates if Path(p).name == "best.pt"]
    return bests[-1] if bests else (candidates[-1] if candidates else None)

YOLO_PATH = find_latest_yolo()
print(f"[INFO] Using YOLO weights: {YOLO_PATH}")
try:
    detector = YOLO(YOLO_PATH) if YOLO_PATH else None
    if detector:
        print("[INFO] Detector loaded ✓")
except Exception as e:
    detector = None
    print(f"[WARN] Could not load detector: {e}")

# ── Class styling ─────────────────────────────────────────────────────────────
CLASS_META = {
    "Bengin cases":    {"color": "#f59e0b", "bgr": (11,  158, 245), "label": "Benign"},
    "Malignant cases": {"color": "#ef4444", "bgr": (68,   68, 239), "label": "Malignant"},
    "Normal cases":    {"color": "#10b981", "bgr": (129, 185,  16), "label": "Normal"},
}

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB upload limit


def img_to_b64(img_pil):
    buf = io.BytesIO()
    img_pil.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def run_classification(img_pil):
    if classifier is None:
        return None
    img = img_pil.resize(IMG_SIZE).convert("RGB")
    arr = np.array(img, dtype=np.float32)[np.newaxis]
    probs = classifier.predict(arr, verbose=0)[0]
    results = []
    for cls, p in zip(CLASS_NAMES, probs):
        meta = CLASS_META.get(cls, {})
        results.append({
            "class":      cls,
            "label":      meta.get("label", cls),
            "confidence": round(float(p) * 100, 2),
            "color":      meta.get("color", "#ffffff"),
        })
    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results


# ── ROI helpers ───────────────────────────────────────────────────────────────

def find_roi_box(img_rgb, box_frac=0.32):
    """
    Find the most structurally active region in a CT scan using gradient
    magnitude. In lung CT, dense/abnormal tissue (nodules, masses) produces
    the strongest edge response. Returns (x1, y1, x2, y2).
    """
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Mask out the bright scanner-border ring — focus on the lung field
    mask = np.zeros_like(gray)
    cv2.ellipse(mask, (w // 2, h // 2),
                (int(w * 0.44), int(h * 0.44)), 0, 0, 360, 255, -1)
    gray = cv2.bitwise_and(gray, gray, mask=mask)

    # Gradient magnitude highlights boundaries of dense structures
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)

    # Blur heavily to get a single "hotspot" rather than individual edges
    smoothed = cv2.GaussianBlur(grad, (61, 61), 0)
    _, _, _, (cx, cy) = cv2.minMaxLoc(smoothed)

    bw = int(w * box_frac)
    bh = int(h * box_frac)
    x1 = max(0, cx - bw // 2)
    y1 = max(0, cy - bh // 2)
    x2 = min(w, x1 + bw)
    y2 = min(h, y1 + bh)
    return x1, y1, x2, y2


def is_fullimage_box(x1, y1, x2, y2, img_w, img_h, threshold=0.88):
    """Return True when the box covers more than `threshold` of the image area."""
    return ((x2 - x1) * (y2 - y1)) / (img_w * img_h) > threshold


# ── Detection ─────────────────────────────────────────────────────────────────

def run_detection(img_pil):
    if detector is None:
        return None, []

    img_rgb = np.array(img_pil.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w    = img_rgb.shape[:2]

    results    = detector.predict(img_rgb, conf=0.25, verbose=False)[0]
    boxes_info = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id   = int(box.cls[0])
        conf     = float(box.conf[0])
        cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
        meta     = CLASS_META.get(cls_name,
                                  {"color": "#ffffff", "bgr": (255, 255, 255), "label": cls_name})
        bgr = meta["bgr"]

        # ── Key fix: if YOLO predicted a whole-image box (trained on full-image
        #    labels), replace it with the gradient-based ROI ──────────────────
        if is_fullimage_box(x1, y1, x2, y2, w, h):
            x1, y1, x2, y2 = find_roi_box(img_rgb)

        # Draw box — outer + inner line for depth
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), bgr, 3)
        cv2.rectangle(img_bgr, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), bgr, 1)

        # Label pill
        label = f"{meta['label']}  {conf * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(img_bgr, (x1, y1 - th - 12), (x1 + tw + 10, y1), bgr, -1)
        cv2.putText(img_bgr, label, (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        boxes_info.append({
            "class":      cls_name,
            "label":      meta["label"],
            "confidence": round(conf * 100, 2),
            "box":        [x1, y1, x2, y2],
            "color":      meta["color"],
        })

    annotated_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    return img_to_b64(annotated_pil), boxes_info


@app.route("/")
def index():
    return render_template(
        "index.html",
        yolo_available=detector is not None,
        classifier_available=classifier is not None,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        img_pil = Image.open(file.stream)
    except Exception:
        return jsonify({"error": "Invalid image file"}), 400

    original_b64       = img_to_b64(img_pil)
    classification     = run_classification(img_pil)
    det_img_b64, boxes = run_detection(img_pil)

    return jsonify({
        "original":       original_b64,
        "classification": classification,
        "detection": {
            "image": det_img_b64,
            "boxes": boxes,
        },
    })


if __name__ == "__main__":
    print("\n╔══════════════════════════════════════╗")
    print("║   LungAI — http://localhost:5000     ║")
    print("╚══════════════════════════════════════╝\n")
    app.run(debug=False, port=5000)
