"""
Standalone Evaluation — load saved model and print full metrics.
Run: python evaluate.py
"""
import math
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ── Config (must match Classification.py) ────────────────────────────────────
MODEL_PATH  = "best_lung_classifier.keras"   # or results/lung_classifier_final.keras
TRAIN_DIR   = Path("data/The IQ-OTHNCCD lung cancer dataset/The IQ-OTHNCCD lung cancer dataset")
IMG_SIZE    = (300, 300)
BATCH_SIZE  = 16
VAL_SPLIT   = 0.15
SEED        = 42

# ── Rebuild val set (same split as training) ──────────────────────────────────
class_names = sorted([d.name for d in TRAIN_DIR.iterdir() if d.is_dir()])
print(f"[INFO] Classes: {class_names}\n")

val_datasets = []
for cls_idx, cls in enumerate(class_names):
    n = len(list((TRAIN_DIR / cls).glob("*.jpg")) +
            list((TRAIN_DIR / cls).glob("*.png")))
    n_val = max(1, int(n * VAL_SPLIT))

    cls_ds = keras.utils.image_dataset_from_directory(
        TRAIN_DIR / cls,
        labels=None,
        image_size=IMG_SIZE,
        batch_size=None,
        seed=SEED,
        shuffle=True,
    ).take(n_val)

    one_hot = tf.one_hot(cls_idx, len(class_names))
    val_datasets.append(cls_ds.map(lambda img, lbl=one_hot: (img, lbl)))

from functools import reduce
val_ds = reduce(lambda a, b: a.concatenate(b), val_datasets)
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# ── Load model & predict ──────────────────────────────────────────────────────
print(f"[INFO] Loading model from '{MODEL_PATH}' …")
model = keras.models.load_model(MODEL_PATH)

y_true, y_pred = [], []
for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(np.argmax(labels.numpy(), axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# ── Print full metrics ────────────────────────────────────────────────────────
acc = np.mean(y_true == y_pred)
print(f"\n{'═'*55}")
print(f"  Overall Validation Accuracy : {acc * 100:.2f}%")
print(f"{'═'*55}\n")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# ── Confusion matrix ──────────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.title(f"Confusion Matrix  (val acc = {acc*100:.2f}%)")
plt.ylabel("True Label"); plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("results/confusion_matrix_eval.png", dpi=150)
plt.show()
print("\n[DONE] Confusion matrix saved → results/confusion_matrix_eval.png")
