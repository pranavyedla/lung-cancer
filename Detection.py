"""
Lung Cancer Detection — YOLOv8 Object Detection
================================================
Architecture  : YOLOv8m (medium) — best accuracy/speed trade-off
Target        : >= 90% mAP@0.5 on validation set
Dataset       : Roboflow-annotated lung cancer images (YOLO format)
                OR converted from the IQ-OTH/NCCD Kaggle dataset

Directory layout expected (YOLO format)
---------------------------------------
datasets/lung_detection/
  images/
    train/  *.jpg / *.png
    val/    *.jpg / *.png
  labels/
    train/  *.txt   (one file per image: class cx cy w h — normalised)
    val/    *.txt
  data.yaml

data.yaml contents example
---------------------------
    path: datasets/lung_detection
    train: images/train
    val:   images/val
    nc: 2
    names: ["Benign", "Malignant"]

Tip — Convert Kaggle classification dataset to detection format
---------------------------------------------------------------
    Run `python Detection.py --prepare` to auto-generate bounding-box
    labels from the classification folders (whole-image boxes, useful
    as a strong baseline before precise annotations are available).

Requirements
------------
    pip install ultralytics>=8.2 opencv-python matplotlib pyyaml tqdm

GPU strongly recommended. On CPU this will be slow but will still run.
"""

import argparse
import os
import shutil
import math
import random
import yaml
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm

# ── Ultralytics (YOLOv8) ──────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
except ImportError:
    raise SystemExit(
        "Ultralytics not installed. Run:  pip install ultralytics"
    )

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATASET_ROOT      = Path("datasets/lung_detection")   # folder with data.yaml
DATA_YAML         = DATASET_ROOT / "data.yaml"

# ── Source classification dataset (for --prepare mode) ───────────────────────
CLASSIFICATION_DIR = Path("data/The IQ-OTHNCCD lung cancer dataset/The IQ-OTHNCCD lung cancer dataset")
CLASS_NAMES        = ["Bengin cases", "Malignant cases", "Normal cases"]   # must match sub-folders
VAL_SPLIT          = 0.15

# ── Model & training ──────────────────────────────────────────────────────────
MODEL_VARIANT      = "yolov8m.pt"    # n / s / m / l / x  (m = best balance)
EPOCHS             = 100
IMG_SZ             = 640
BATCH              = 8               # reduce to 4 if OOM on GPU
PATIENCE           = 30              # early-stopping patience
WORKERS            = 4
PROJECT            = "lung_detection"     # Ultralytics prepends runs/detect/ automatically
RUN_NAME           = "yolov8m_lung"
CONF_THRESHOLD     = 0.25
IOU_THRESHOLD      = 0.45

# Advanced hyper-parameters that push accuracy above 90%
HYPER_PARAMS = dict(
    lr0           = 0.01,
    lrf           = 0.01,          # final LR = lr0 * lrf (cosine schedule)
    momentum      = 0.937,
    weight_decay  = 0.0005,
    warmup_epochs = 3.0,
    warmup_momentum = 0.8,
    box           = 7.5,           # box loss gain
    cls           = 1.5,           # increased class loss weight to fight imbalance
    dfl           = 1.5,           # distribution focal loss gain
    # Augmentation
    hsv_h         = 0.015,
    hsv_s         = 0.7,
    hsv_v         = 0.4,
    degrees       = 10.0,
    translate     = 0.1,
    scale         = 0.5,
    shear         = 2.0,
    perspective   = 0.0,
    flipud        = 0.0,
    fliplr        = 0.5,
    mosaic        = 1.0,
    mixup         = 0.20,          # increased mixup for minority class exposure
    copy_paste    = 0.3,           # increased copy-paste augmentation
)


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET PREPARATION  (classification folder → YOLO labels)
# ══════════════════════════════════════════════════════════════════════════════

def prepare_dataset_from_classification(
    src_dir: Path = CLASSIFICATION_DIR,
    dst_dir: Path = DATASET_ROOT,
    class_names: list = CLASS_NAMES,
    val_split: float = VAL_SPLIT,
):
    """
    Convert a classification-style folder into YOLO detection format.
    Each image gets a single bounding box covering the full image (cx=0.5,
    cy=0.5, w=1.0, h=1.0).  Minority classes are oversampled in the train
    split to match the largest class (same strategy as Classification.py).
    """
    print("\n[PREPARE] Converting classification dataset → YOLO detection format")
    class_map = {name: idx for idx, name in enumerate(class_names)}

    # Build per-class sample lists
    per_class = {name: [] for name in class_names}
    for cls_name in class_names:
        cls_dir = src_dir / cls_name
        if not cls_dir.exists():
            print(f"  [WARN] Folder not found: {cls_dir}")
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff"):
            for p in cls_dir.glob(ext):
                per_class[cls_name].append((p, class_map[cls_name]))
        random.shuffle(per_class[cls_name])

    # Split val first (fixed, no oversampling)
    val_items, train_items_raw = [], []
    for cls_name, items in per_class.items():
        n_val = max(1, int(len(items) * val_split))
        val_items.extend(items[:n_val])
        train_items_raw.append((cls_name, items[n_val:]))

    # Oversample train — repeat minority classes to match the largest class
    max_train = max(len(items) for _, items in train_items_raw)
    train_items = []
    for cls_name, items in train_items_raw:
        if len(items) == 0:
            continue
        factor = math.ceil(max_train / len(items))
        oversampled = (items * factor)[:max_train]
        train_items.extend(oversampled)
        print(f"  {cls_name}: {len(items)} → {len(oversampled)} (×{factor})")
    random.shuffle(train_items)

    splits = {"val": val_items, "train": train_items}
    print(f"  Balanced train: {len(train_items)} | Val: {len(val_items)}")

    for split, items in splits.items():
        img_out = dst_dir / "images" / split
        lbl_out = dst_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path, cls_idx in tqdm(items, desc=f"  {split}", unit="img"):
            # Use a unique name to avoid collision when oversampling
            unique_name = f"{cls_idx}_{img_path.stem}_{random.randint(0,9999)}{img_path.suffix}"
            shutil.copy(img_path, img_out / unique_name)
            lbl_file = lbl_out / (Path(unique_name).stem + ".txt")
            lbl_file.write_text(f"{cls_idx} 0.5 0.5 1.0 1.0\n")

    # Write data.yaml
    yaml_content = dict(
        path=str(dst_dir.resolve()),
        train="images/train",
        val="images/val",
        nc=len(class_names),
        names=class_names,
    )
    with open(dst_dir / "data.yaml", "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    print(f"  [PREPARE] data.yaml written → {dst_dir / 'data.yaml'}")
    return dst_dir / "data.yaml"


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train(data_yaml: Path = DATA_YAML):
    """Train YOLOv8m on the lung cancer detection dataset."""
    print("\n" + "═" * 60)
    print("  Lung Cancer Detection — YOLOv8m")
    print("═" * 60 + "\n")

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"data.yaml not found at '{data_yaml}'.\n"
            "Either run  python Detection.py --prepare  first, or\n"
            "set DATA_YAML to your existing YOLO dataset YAML file."
        )

    model = YOLO(MODEL_VARIANT)   # downloads pretrained weights automatically

    results = model.train(
        data    = str(data_yaml),
        epochs  = EPOCHS,
        imgsz   = IMG_SZ,
        batch   = BATCH,
        patience= PATIENCE,
        workers = WORKERS,
        project = PROJECT,
        name    = RUN_NAME,
        seed    = SEED,
        verbose = True,
        # Augmentation & optimiser hyper-params
        **HYPER_PARAMS,
    )

    print("\n[TRAIN] Training complete.")
    best_weights = Path(PROJECT) / RUN_NAME / "weights" / "best.pt"
    print(f"[TRAIN] Best weights saved → {best_weights}")
    return best_weights


# ══════════════════════════════════════════════════════════════════════════════
#  EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(weights_path: str, data_yaml: Path = DATA_YAML):
    """Evaluate best model on the validation split and print metrics."""
    print("\n[EVAL] Running validation …")
    model   = YOLO(weights_path)
    metrics = model.val(
        data  = str(data_yaml),
        imgsz = IMG_SZ,
        batch = BATCH,
        conf  = CONF_THRESHOLD,
        iou   = IOU_THRESHOLD,
        verbose=True,
    )

    print("\n" + "─" * 50)
    print(f"  mAP@0.50       : {metrics.box.map50  * 100:.2f}%")
    print(f"  mAP@0.50-0.95  : {metrics.box.map    * 100:.2f}%")
    print(f"  Precision       : {metrics.box.mp     * 100:.2f}%")
    print(f"  Recall          : {metrics.box.mr     * 100:.2f}%")
    print("─" * 50 + "\n")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
#  INFERENCE  (single image or folder)
# ══════════════════════════════════════════════════════════════════════════════

def predict_and_visualize(
    weights_path: str,
    source,                      # path to image, folder, or video
    conf: float = CONF_THRESHOLD,
    save_dir: str = "results/detections",
    max_show: int = 9,
):
    """
    Run inference and save visualised detections.
    Pass source as:
        - a single image path  (str or Path)
        - a folder path        → all images inside
        - an integer           → webcam index
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    model   = YOLO(weights_path)
    results = model.predict(
        source=str(source),
        conf=conf,
        iou=IOU_THRESHOLD,
        save=True,
        project=save_dir,
        name="detections",
    )

    # ── Plot a grid of up to max_show predictions ─────────────────────────────
    imgs = []
    for r in results[:max_show]:
        img = r.orig_img[:, :, ::-1].copy()   # BGR → RGB
        for box, cls_id, conf_score in zip(
            r.boxes.xyxy.cpu().numpy(),
            r.boxes.cls.cpu().numpy().astype(int),
            r.boxes.conf.cpu().numpy(),
        ):
            x1, y1, x2, y2 = box.astype(int)
            label = f"{r.names[cls_id]} {conf_score:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 80, 80), 2)
            cv2.putText(img, label, (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 80, 80), 2)
        imgs.append(img)

    if imgs:
        cols = min(3, len(imgs))
        rows = math.ceil(len(imgs) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
        axes = np.array(axes).flatten() if rows * cols > 1 else [axes]
        for ax, img in zip(axes, imgs):
            ax.imshow(img); ax.axis("off")
        for ax in axes[len(imgs):]:
            ax.axis("off")
        plt.suptitle("Lung Cancer Detection — YOLOv8m", fontsize=14)
        plt.tight_layout()
        out = Path(save_dir) / "detection_grid.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"[INFO] Detection grid saved → {out}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  EXPORT (optional — for deployment)
# ══════════════════════════════════════════════════════════════════════════════

def export_model(weights_path: str, format: str = "onnx"):
    """
    Export trained model to ONNX / TFLite / CoreML / TensorRT etc.
    Common formats: 'onnx', 'tflite', 'coreml', 'engine' (TRT)
    """
    model  = YOLO(weights_path)
    export = model.export(format=format)
    print(f"[EXPORT] Model exported → {export}")
    return export


# ══════════════════════════════════════════════════════════════════════════════
#  COMMAND-LINE INTERFACE
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    ap = argparse.ArgumentParser(
        description="Lung Cancer Detection — YOLOv8m",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--mode",
        choices=["prepare", "train", "eval", "predict", "all"],
        default="all",
        help=(
            "prepare : convert classification folder → YOLO labels\n"
            "train   : train YOLOv8m\n"
            "eval    : evaluate best.pt on val set\n"
            "predict : run inference on --source\n"
            "all     : prepare + train + eval (default)"
        ),
    )
    ap.add_argument(
        "--weights",
        default=str(Path(PROJECT) / RUN_NAME / "weights" / "best.pt"),
        help="Path to .pt weights (for eval / predict modes)",
    )
    ap.add_argument(
        "--source",
        default=str(DATASET_ROOT / "images" / "val"),
        help="Image / folder path for --mode predict",
    )
    ap.add_argument(
        "--data",
        default=str(DATA_YAML),
        help="Path to data.yaml",
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    data_yaml = Path(args.data)

    if args.mode in ("prepare", "all"):
        data_yaml = prepare_dataset_from_classification()

    if args.mode in ("train", "all"):
        best_weights = train(data_yaml)
        args.weights = str(best_weights)

    if args.mode in ("eval", "all"):
        evaluate(args.weights, data_yaml)

    if args.mode == "predict":
        predict_and_visualize(args.weights, args.source)

    print("\n[DONE] Detection pipeline finished.")
