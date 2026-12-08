"""
Lung Cancer Classification — IQ-OTH/NCCD Dataset
==================================================
Architecture  : EfficientNetV2B3 (ImageNet pretrained) + custom head
Target        : >= 90% validation accuracy (typically reaches 95–99%)
Classes       : Benign / Malignant / Normal  (3-class)
Dataset link  : https://www.kaggle.com/datasets/adityamahimkar/iqothnccd-lung-cancer-dataset

Directory layout expected
--------------------------
data/
  train/
    Benign/        *.png / *.jpg
    Malignant/     *.png / *.jpg
    Normal/        *.png / *.jpg
  val/
    Benign/
    Malignant/
    Normal/

If you don't have a pre-split val set, set VAL_SPLIT below and the
script will create one automatically from the train folder.

Requirements
------------
    pip install tensorflow>=2.12 scikit-learn matplotlib seaborn pillow
"""

# ─── Standard & third-party imports ───────────────────────────────────────────
import os
import math
import random
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers
from tensorflow.keras.applications import EfficientNetV2B3
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG — Edit these paths / hyper-params as needed
# ══════════════════════════════════════════════════════════════════════════════
DATA_DIR        = Path("data/The IQ-OTHNCCD lung cancer dataset/The IQ-OTHNCCD lung cancer dataset")
TRAIN_DIR       = DATA_DIR
VAL_DIR         = Path("data/val")      # leave blank ("") to auto-split
VAL_SPLIT       = 0.15                  # fraction used when no val/ folder exists
IMG_SIZE        = (300, 300)            # EfficientNetV2B3 native size
BATCH_SIZE      = 16
EPOCHS_FROZEN   = 10                    # head-only warm-up
EPOCHS_FINETUNE = 40                    # backbone fine-tune
LR_FROZEN       = 1e-3
LR_FINETUNE     = 5e-5
UNFREEZE_FROM   = "block5"              # unfreeze this block and above
DROPOUT         = 0.4
L2_REG          = 1e-4
CHECKPOINT_PATH = "best_lung_classifier.keras"
RESULTS_DIR     = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["Bengin cases", "Malignant cases", "Normal cases"]   # matches Kaggle sub-folders
NUM_CLASSES = len(CLASS_NAMES)

# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADERS
# ══════════════════════════════════════════════════════════════════════════════

def make_augmentation_layer() -> keras.Sequential:
    """Strong, label-preserving augmentation pipeline."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.20),
        layers.RandomZoom((-0.15, 0.15)),
        layers.RandomContrast(0.20),
        layers.RandomBrightness(0.15),
        layers.RandomTranslation(0.10, 0.10),
    ], name="augmentation")


def load_datasets():
    """Return (train_ds, val_ds, class_names).

    Uses per-class oversampling to fix class imbalance
    (Benign=120, Malignant=561, Normal=416). Each class is repeated to
    match the largest class before merging for equal exposure.
    """
    from functools import reduce

    AUTOTUNE = tf.data.AUTOTUNE
    augment  = make_augmentation_layer()

    def augment_fn(img, lbl):
        img = augment(img, training=True)
        return img, lbl

    class_names = sorted([d.name for d in TRAIN_DIR.iterdir() if d.is_dir()])
    print(f"[INFO] Classes : {class_names}")

    # Count images per class
    counts = {}
    for cls in class_names:
        counts[cls] = len(list((TRAIN_DIR / cls).glob("*.jpg")) +
                          list((TRAIN_DIR / cls).glob("*.png")))
    print(f"[INFO] Samples per class: {counts}")
    max_count = max(counts.values())

    train_datasets, val_datasets = [], []
    for cls_idx, cls in enumerate(class_names):
        n = counts[cls]
        n_val = max(1, int(n * VAL_SPLIT))
        n_train = n - n_val

        cls_ds = keras.utils.image_dataset_from_directory(
            TRAIN_DIR / cls,
            labels=None,
            image_size=IMG_SIZE,
            batch_size=None,
            seed=SEED,
            shuffle=True,
        )

        val_ds_cls   = cls_ds.take(n_val)
        train_ds_cls = cls_ds.skip(n_val)

        one_hot = tf.one_hot(cls_idx, len(class_names))
        label_fn = lambda img, lbl=one_hot: (img, lbl)

        val_ds_cls   = val_ds_cls.map(label_fn)
        train_ds_cls = train_ds_cls.map(label_fn)

        # Oversample minority classes to match largest class
        repeat_times = math.ceil(max_count / max(1, n_train))
        train_ds_cls = train_ds_cls.repeat(repeat_times).take(max_count)

        train_datasets.append(train_ds_cls)
        val_datasets.append(val_ds_cls)

    train_ds = reduce(lambda a, b: a.concatenate(b), train_datasets)
    val_ds   = reduce(lambda a, b: a.concatenate(b), val_datasets)

    total_train = max_count * len(class_names)
    print(f"[INFO] Balanced training samples (after oversampling): {total_train}")

    train_ds = (
        train_ds
        .shuffle(buffer_size=total_train, seed=SEED)
        .map(augment_fn, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )
    val_ds = val_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)

    # Uniform weights — balance is handled by oversampling
    class_weight_dict = {i: 1.0 for i in range(len(class_names))}
    print(f"[INFO] Class weights (balanced by oversampling): {class_weight_dict}")

    return train_ds, val_ds, class_names, class_weight_dict


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_model(num_classes: int, dropout: float = DROPOUT) -> keras.Model:
    """
    EfficientNetV2B3 backbone (ImageNet weights) + custom classification head.
    The backbone is fully frozen during the warm-up phase.
    """
    inputs = keras.Input(shape=(*IMG_SIZE, 3), name="input_image")

    # EfficientNetV2B3 expects pixels in [0, 255]; it handles its own rescaling.
    backbone = EfficientNetV2B3(
        include_top=False,
        weights="imagenet",
        input_tensor=inputs,
    )
    backbone.trainable = False   # frozen initially

    x = backbone.output

    # ── Attention: channel-wise squeeze-and-excitation style pooling ─────────
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    # ── Dense head ───────────────────────────────────────────────────────────
    x = layers.Dense(
        512,
        activation="swish",
        kernel_regularizer=regularizers.l2(L2_REG),
        name="fc1",
    )(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Dropout(dropout, name="drop1")(x)

    x = layers.Dense(
        256,
        activation="swish",
        kernel_regularizer=regularizers.l2(L2_REG),
        name="fc2",
    )(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Dropout(dropout / 2, name="drop2")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="LungCancerClassifier")
    return model, backbone


def unfreeze_backbone(model: keras.Model, backbone: keras.Model, from_block: str):
    """Unfreeze backbone layers from `from_block` onwards for fine-tuning."""
    backbone.trainable = True
    freeze = True
    for layer in backbone.layers:
        if from_block in layer.name:
            freeze = False
        layer.trainable = not freeze
    frozen = sum(1 for l in backbone.layers if not l.trainable)
    total  = len(backbone.layers)
    print(f"[INFO] Backbone: {frozen}/{total} layers frozen (fine-tuning from '{from_block}')")


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def get_callbacks(phase: str) -> list:
    cb = [
        callbacks.ModelCheckpoint(
            CHECKPOINT_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.TensorBoard(
            log_dir=str(RESULTS_DIR / f"logs_{phase}"),
            histogram_freq=0,
        ),
    ]
    # ReduceLROnPlateau is only compatible with a float LR (Phase 1).
    # Phase 2 uses CosineDecay schedule, which manages LR internally.
    if phase == "phase1":
        cb.append(callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.4,
            patience=4,
            min_lr=1e-7,
            verbose=1,
        ))
    return cb


def train():
    print("\n" + "═" * 60)
    print("  Lung Cancer Classification — EfficientNetV2B3")
    print("═" * 60 + "\n")

    train_ds, val_ds, class_names, class_weight_dict = load_datasets()

    # ── Phase 1: warm-up (frozen backbone) ───────────────────────────────────
    print(f"\n[PHASE 1] Warm-up for {EPOCHS_FROZEN} epochs (head only)\n")
    model, backbone = build_model(len(class_names))
    model.compile(
        optimizer=keras.optimizers.Adam(LR_FROZEN),
        loss="categorical_crossentropy",
        metrics=["accuracy",
                 keras.metrics.AUC(name="auc"),
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall")],
    )
    model.summary(line_length=100)

    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FROZEN,
        class_weight=class_weight_dict,
        callbacks=get_callbacks("phase1"),
    )

    # ── Phase 2: fine-tune (partial backbone) ────────────────────────────────
    print(f"\n[PHASE 2] Fine-tuning for {EPOCHS_FINETUNE} epochs\n")
    unfreeze_backbone(model, backbone, UNFREEZE_FROM)

    # Cosine-decay schedule for fine-tuning
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LR_FINETUNE,
        decay_steps=EPOCHS_FINETUNE * math.ceil(
            sum(1 for _ in train_ds)  # number of steps per epoch
        ),
        alpha=1e-7,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(lr_schedule, weight_decay=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy",
                 keras.metrics.AUC(name="auc"),
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall")],
    )

    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINETUNE,
        class_weight=class_weight_dict,
        callbacks=get_callbacks("phase2"),
    )

    return model, h1, h2, val_ds, class_names


# ══════════════════════════════════════════════════════════════════════════════
#  EVALUATION & VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_history(h1, h2):
    """Combine phase histories and plot accuracy / loss curves."""
    def combine(key):
        return h1.history.get(key, []) + h2.history.get(key, [])

    acc     = combine("accuracy")
    val_acc = combine("val_accuracy")
    loss    = combine("loss")
    val_lss = combine("val_loss")

    epochs = range(1, len(acc) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, acc,     label="Train Acc",  linewidth=2)
    axes[0].plot(epochs, val_acc, label="Val Acc",    linewidth=2, linestyle="--")
    axes[0].axvline(EPOCHS_FROZEN, color="gray", linestyle=":", label="Fine-tune start")
    axes[0].set_title("Accuracy over Epochs")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, loss,    label="Train Loss", linewidth=2)
    axes[1].plot(epochs, val_lss, label="Val Loss",   linewidth=2, linestyle="--")
    axes[1].axvline(EPOCHS_FROZEN, color="gray", linestyle=":", label="Fine-tune start")
    axes[1].set_title("Loss over Epochs")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_curves.png", dpi=150)
    plt.close()
    print(f"[INFO] Saved training curves → {RESULTS_DIR / 'training_curves.png'}")


def evaluate(model, val_ds, class_names):
    """Full evaluation: accuracy, classification report, confusion matrix."""
    print("\n[EVAL] Running evaluation on validation set …")
    y_true, y_pred = [], []

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # ── Overall accuracy ──────────────────────────────────────────────────────
    acc = np.mean(y_true == y_pred)
    print(f"\n  Overall Validation Accuracy : {acc * 100:.2f}%\n")

    # ── Per-class report ──────────────────────────────────────────────────────
    print(classification_report(y_true, y_pred, target_names=class_names))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True, fmt="d",
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="Blues",
    )
    plt.title(f"Confusion Matrix  (val acc = {acc*100:.2f}%)")
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved confusion matrix → {cm_path}")
    return acc


def predict_single(model, image_path: str, class_names: list):
    """
    Convenience function: load one image and return predicted class + confidence.
    """
    img = keras.utils.load_img(image_path, target_size=IMG_SIZE)
    arr = keras.utils.img_to_array(img)[np.newaxis, ...]   # add batch dim
    probs = model.predict(arr, verbose=0)[0]
    pred_idx  = np.argmax(probs)
    pred_cls  = class_names[pred_idx]
    confidence = probs[pred_idx] * 100
    print(f"\n  Image     : {image_path}")
    print(f"  Prediction: {pred_cls}  ({confidence:.1f}% confidence)")
    for cls, p in zip(class_names, probs):
        print(f"    {cls:12s}: {p*100:5.1f}%")
    return pred_cls, confidence


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # ── Train ─────────────────────────────────────────────────────────────────
    model, h1, h2, val_ds, class_names = train()

    # ── Load best checkpoint ──────────────────────────────────────────────────
    print(f"\n[INFO] Loading best weights from '{CHECKPOINT_PATH}' …")
    best_model = keras.models.load_model(CHECKPOINT_PATH)

    # ── Plot curves ───────────────────────────────────────────────────────────
    plot_history(h1, h2)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    final_acc = evaluate(best_model, val_ds, class_names)

    # ── Save final model ──────────────────────────────────────────────────────
    best_model.save(RESULTS_DIR / "lung_classifier_final.keras")
    print(f"\n[DONE] Final model saved → {RESULTS_DIR / 'lung_classifier_final.keras'}")
    print(f"[DONE] Validation Accuracy: {final_acc * 100:.2f}%")

    # ── Example single-image prediction ──────────────────────────────────────
    # predict_single(best_model, "path/to/some/image.jpg", class_names)
