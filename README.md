# LungAI — Lung Cancer Detection & Classification

> **AI-powered clinical decision support system** for lung cancer screening using deep learning.  
> Combines a high-accuracy image classifier with a real-time object detector and a web-based diagnostic interface.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [System Architecture](#3-system-architecture)
4. [Classification Pipeline](#4-classification-pipeline)
5. [Detection Pipeline](#5-detection-pipeline)
6. [Class Imbalance Strategy](#6-class-imbalance-strategy)
7. [Web Interface](#7-web-interface)
8. [Results](#8-results)
9. [Project Structure](#9-project-structure)
10. [Commands Reference](#10-commands-reference)
11. [Requirements](#11-requirements)
12. [Limitations & Disclaimers](#12-limitations--disclaimers)

---

## 1. Project Overview

LungAI is a two-stage deep learning pipeline designed to assist in the screening of lung CT scans. Given a CT image, the system:

1. **Classifies** the scan into one of three diagnostic categories — *Benign*, *Malignant*, or *Normal* — with per-class confidence scores.
2. **Detects and localises** regions of diagnostic interest by drawing bounding boxes over suspect areas with associated confidence scores.
3. **Exposes** both models through a professional dark-themed web interface built with Flask.

The entire pipeline is trainable on a consumer GPU (tested on NVIDIA RTX 4070 Laptop, 8 GB VRAM).

---

## 2. Dataset

**Name:** [IQ-OTH/NCCD Lung Cancer Dataset](https://www.kaggle.com/datasets/adityamahimkar/iqothnccd-lung-cancer-dataset)  
**Source:** Kaggle  
**Format:** Classification-style folder structure

```
data/
└── The IQ-OTHNCCD lung cancer dataset/
    └── The IQ-OTHNCCD lung cancer dataset/
        ├── Bengin cases/      # 120 images
        ├── Malignant cases/   # 561 images
        └── Normal cases/      # 416 images
```

| Class | Images | Share |
|---|---|---|
| Benign cases | 120 | 10.9% |
| Malignant cases | 561 | 51.1% |
| Normal cases | 416 | 37.9% |
| **Total** | **1,097** | 100% |

> **Note:** The dataset has a 4.7× imbalance between the majority class (Malignant) and minority class (Benign). See [Section 6](#6-class-imbalance-strategy) for how this is addressed.

---

## 3. System Architecture

### High-Level System

```mermaid
flowchart TD
    A[CT Scan Image] --> B{Input Stage}
    B --> C[Classification Pipeline\nEfficientNetV2B3]
    B --> D[Detection Pipeline\nYOLOv8m]
    C --> E[Class Probabilities\nBenign · Malignant · Normal]
    D --> F[Region Proposals\nBounding Boxes + Confidence]
    E --> G[Flask Web Server\napp.py]
    F --> G
    G --> H[LungAI Web Interface\nlocalhost:5000]
```

### Classification Architecture

```mermaid
flowchart LR
    A["Input\n300×300×3"] --> B["EfficientNetV2B3\nImageNet Pretrained\nBackbone"]
    B --> C["GlobalAveragePooling2D\n1792-dim"]
    C --> D["Dense 512\nSwish · L2 reg · BN · Dropout 0.4"]
    D --> E["Dense 256\nSwish · L2 reg · BN · Dropout 0.2"]
    E --> F["Dense 3\nSoftmax"]
    F --> G["Benign\nMalignant\nNormal"]

    style A fill:#0b1130,stroke:#6d28d9,color:#a78bfa
    style B fill:#0b1130,stroke:#6d28d9,color:#a78bfa
    style G fill:#0b1130,stroke:#059669,color:#34d399
```

### Two-Phase Training Strategy

```mermaid
sequenceDiagram
    participant D as Dataset
    participant P1 as Phase 1 — Warm-up
    participant P2 as Phase 2 — Fine-tuning
    participant M as Saved Model

    D->>P1: Balanced oversampled dataset
    Note over P1: Backbone FROZEN<br/>Only head layers train<br/>Adam LR = 1e-3<br/>ReduceLROnPlateau<br/>10 epochs

    P1->>P2: Transfer best weights
    Note over P2: Backbone UNFROZEN<br/>from block6e onwards<br/>CosineDecay LR 1e-4→1e-6<br/>Up to 40 epochs<br/>EarlyStopping patience=8

    P2->>M: best_lung_classifier.keras
    P2->>M: results/lung_classifier_final.keras
```

### Detection Pipeline

```mermaid
flowchart TD
    A["IQ-OTH/NCCD\nClassification Folders"] --> B["prepare_dataset_from_classification\nDetection.py --mode prepare"]
    B --> C["YOLO Label Generation\ncx=0.5 cy=0.5 w=1.0 h=1.0\nWhole-image baseline boxes"]
    B --> D["Per-class Oversampling\nTrain split only"]
    C --> E["datasets/lung_detection/\nimages/ labels/ data.yaml"]
    D --> E
    E --> F["YOLOv8m Training\n100 epochs · patience=30\nGPU CUDA 12.4"]
    F --> G["runs/detect/lung_detection/\nyolov8m_lung/weights/best.pt"]

    style A fill:#0b1130,stroke:#dc2626,color:#f87171
    style G fill:#0b1130,stroke:#059669,color:#34d399
```

### Inference Flow (Web App)

```mermaid
sequenceDiagram
    participant U as Browser
    participant F as Flask app.py
    participant C as Keras Classifier
    participant Y as YOLOv8 Detector
    participant R as Response JSON

    U->>F: POST /predict (image file)
    F->>C: resize to 300×300, predict()
    C-->>F: [p_benign, p_malignant, p_normal]
    F->>Y: predict(img_rgb, conf=0.25)
    Y-->>F: boxes [x1,y1,x2,y2, cls, conf]
    F->>F: cv2.rectangle + label overlay
    F->>F: encode annotated image as base64
    F-->>R: {classification, detection:{image, boxes}}
    R-->>U: Render confidence bars + annotated image
```

---

## 4. Classification Pipeline

**Script:** `Classification.py`  
**Model:** EfficientNetV2B3 (pretrained on ImageNet)

### Preprocessing

| Step | Detail |
|---|---|
| Image loading | `keras.utils.image_dataset_from_directory` |
| Resize | 300 × 300 px (EfficientNetV2B3 native input) |
| Pixel scaling | Handled internally by EfficientNetV2B3 (expects raw [0, 255]) |
| Label encoding | One-hot categorical |
| Validation split | 15% holdout (fixed seed = 42) |

### Data Augmentation

Applied **only during training** via an inline Keras `Sequential` augmentation layer:

| Layer | Parameters |
|---|---|
| `RandomFlip` | Horizontal + Vertical |
| `RandomRotation` | ±20° (factor = 0.20) |
| `RandomZoom` | −15% to +15% |
| `RandomContrast` | factor = 0.20 |
| `RandomBrightness` | factor = 0.15 |
| `RandomTranslation` | ±10% height, ±10% width |

### Model Architecture

```
Input (300, 300, 3)
    │
    ├─ EfficientNetV2B3 backbone (frozen in Phase 1)
    │   └─ 1000+ layers, ImageNet weights
    │
    ├─ GlobalAveragePooling2D  →  1792-dim feature vector
    │
    ├─ Dense(512, activation='swish')
    │   └─ L2 regularization (λ = 1e-4)
    ├─ BatchNormalization
    ├─ Dropout(0.40)
    │
    ├─ Dense(256, activation='swish')
    │   └─ L2 regularization (λ = 1e-4)
    ├─ BatchNormalization
    ├─ Dropout(0.20)
    │
    └─ Dense(3, activation='softmax')  →  [P_benign, P_malignant, P_normal]
```

### Training Configuration

| Parameter | Phase 1 (Warm-up) | Phase 2 (Fine-tuning) |
|---|---|---|
| Backbone | Frozen | Unfrozen from `block6e` |
| Epochs | 10 | Up to 40 |
| Optimizer | Adam | Adam |
| Learning Rate | 1e-3 | CosineDecay (1e-4 → 1e-6) |
| LR Scheduler | ReduceLROnPlateau | CosineDecay (built-in) |
| Loss | Categorical Crossentropy | Categorical Crossentropy |
| Metrics | Accuracy, AUC, Precision, Recall | Same |
| EarlyStopping | patience = 8 | patience = 8 |
| Batch Size | 16 | 16 |

### Callbacks

- `ModelCheckpoint` — saves `best_lung_classifier.keras` on `val_accuracy` improvement
- `EarlyStopping` — restores best weights on no improvement for 8 epochs
- `TensorBoard` — logs to `results/logs_phase1/` and `results/logs_phase2/`
- `ReduceLROnPlateau` — Phase 1 only (factor = 0.4, patience = 3)

---

## 5. Detection Pipeline

**Script:** `Detection.py`  
**Model:** YOLOv8m (medium, 25.8M parameters, 78.7 GFLOPs)

### Dataset Preparation (`--mode prepare`)

Since the IQ-OTH/NCCD dataset has no bounding-box annotations, whole-image baseline labels are generated:

```
YOLO label format: <class_id> <cx> <cy> <w> <h>
Generated label:    <class_id>  0.5  0.5  1.0  1.0
```

Each image receives a label box covering the full image. This is a strong baseline when precise nodule-level annotations are unavailable.

The preparation step also applies **per-class oversampling** to the training split (see Section 6).

### Augmentation (YOLOv8 built-in)

| Augmentation | Value |
|---|---|
| Mosaic | 1.0 (always on) |
| MixUp | 0.20 |
| Copy-Paste | 0.30 |
| HSV Hue | 0.015 |
| HSV Saturation | 0.70 |
| HSV Value | 0.40 |
| Rotation | ±10° |
| Translation | ±10% |
| Scale | ±50% |
| Shear | 2.0° |
| Horizontal Flip | 0.50 |

### Hyperparameters

| Parameter | Value | Note |
|---|---|---|
| `lr0` | 0.01 | Initial learning rate |
| `lrf` | 0.01 | Final LR ratio (cosine decay) |
| `momentum` | 0.937 | SGD momentum |
| `weight_decay` | 0.0005 | L2 penalty |
| `warmup_epochs` | 3 | Linear warmup |
| `box` | 7.5 | Box regression loss weight |
| `cls` | 1.5 | **Increased** class loss weight (imbalance) |
| `dfl` | 1.5 | Distribution focal loss weight |
| `patience` | 30 | Early stopping patience |
| `batch` | 8 | GPU batch size |
| `imgsz` | 640 | YOLOv8 input resolution |

---

## 6. Class Imbalance Strategy

Both pipelines implement **per-class oversampling** to combat the 4.7× dataset imbalance.

### Classification (Classification.py)

```
Original counts:  Benign=102,  Malignant=477,  Normal=354  (train split)
Target count:     477 (match largest class)

Benign   → repeated ×5  →  477 effective samples
Malignant → kept as-is  →  477 samples
Normal   → repeated ×2  →  477 effective samples

Total balanced training set: 1,431 samples
```

The oversampled dataset is deeply shuffled before batching. Augmentation layers ensure each repeated image appears with different random transforms — preventing naive memorisation.

### Detection (Detection.py)

The same oversampling logic is applied during dataset preparation:

```
Benign   (102 train) → ×5  →  477  (unique filenames with random suffix to prevent collision)
Malignant (477 train) → ×1 →  477
Normal   (354 train) → ×2  →  477

Balanced training images: 1,431
Validation set: 164 images (NOT oversampled — prevents inflated scores)
```

Additionally, `cls = 1.5` triples the class loss weight in YOLOv8 to penalise class misclassification more heavily, and `copy_paste = 0.30` encourages the model to see rare-class objects pasted into different backgrounds.

---

## 7. Web Interface

**Script:** `app.py`  
**Framework:** Flask 3.x  
**Frontend:** Vanilla HTML/CSS/JS with inline SVGs (no external dependencies)

### Architecture

```mermaid
flowchart LR
    Browser -->|"POST /predict\nmultipart/form-data"| Flask
    Flask -->|"PIL open"| Classifier["Keras Classifier\nbest_lung_classifier.keras"]
    Flask -->|"np array"| Detector["YOLOv8\nbest.pt (auto-detected)"]
    Classifier -->|"softmax probs"| Flask
    Detector -->|"boxes + labels"| Flask
    Flask -->|"cv2 draw\nbase64 encode"| Browser
    Browser -->|"Renders"| UI["Dark Glassmorphism UI\n Confidence bars\n Annotated image\n Detection chips"]
```

### Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Serves the web interface |
| `/predict` | `POST` | Accepts `multipart/form-data` with an `image` field, returns JSON |

### Response Format

```json
{
  "classification": [
    { "class": "Malignant cases", "label": "Malignant", "confidence": 97.3, "color": "#ef4444" },
    { "class": "Normal cases",    "label": "Normal",    "confidence": 2.1,  "color": "#10b981" },
    { "class": "Bengin cases",    "label": "Benign",    "confidence": 0.6,  "color": "#f59e0b" }
  ],
  "detection": {
    "image": "<base64-encoded-PNG-with-boxes>",
    "boxes": [
      { "class": "Malignant cases", "label": "Malignant", "confidence": 94.5,
        "box": [12, 18, 498, 480], "color": "#ef4444" }
    ]
  },
  "original": "<base64-encoded-original-PNG>"
}
```

---

## 8. Results

### Classification

| Metric | Value |
|---|---|
| **Overall Accuracy** | **95.12%** |
| Benign — Precision | 0.7826 |
| Benign — Recall | 1.0000 |
| Benign — F1 | 0.8780 |
| Malignant — Precision | 1.0000 |
| Malignant — Recall | 0.9643 |
| Malignant — F1 | **0.9818** |
| Normal — Precision | 0.9500 |
| Normal — Recall | 0.9194 |
| Normal — F1 | 0.9344 |
| Weighted Avg F1 | **0.9525** |
| Val AUC | **0.9652** |

### Detection

| Class | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| Benign cases | 0.9085 | 1.0000 | 0.9520 | 0.9892 | 0.9892 |
| Malignant cases | 0.9651 | 0.9869 | 0.9759 | 0.9942 | 0.9908 |
| Normal cases | 0.9826 | 0.9105 | 0.9452 | 0.9820 | 0.9744 |
| **All (macro avg)** | **0.9520** | **0.9658** | **0.9589** | **0.9885** | **0.9848** |

---

## 9. Project Structure

```
X:\P\
├── Classification.py          # Classifier training pipeline
├── Detection.py               # Detector preparation + training pipeline
├── app.py                     # Flask web server
├── evaluate_classification.py # Standalone classifier evaluation
│   └── evaluate.py            # (alias)
├── evaluate_detection.py      # Standalone detector evaluation
├── requirements.txt           # Python dependencies
│
├── templates/
│   └── index.html             # Web UI (dark glassmorphism, SVG icons)
│
├── best_lung_classifier.keras # Best classifier checkpoint (saved by training)
├── results/
│   ├── lung_classifier_final.keras  # Final classifier weights
│   ├── confusion_matrix.png         # Confusion matrix
│   ├── training_curves.png          # Accuracy + loss curves
│   ├── logs_phase1/                 # TensorBoard logs
│   └── logs_phase2/
│
├── datasets/
│   └── lung_detection/        # YOLO-format dataset (generated by --prepare)
│       ├── images/train/
│       ├── images/val/
│       ├── labels/train/
│       ├── labels/val/
│       └── data.yaml
│
├── runs/
│   └── detect/
│       └── lung_detection/
│           └── yolov8m_lung*/
│               └── weights/
│                   ├── best.pt   # Best YOLO checkpoint
│                   └── last.pt
│
└── data/
    └── The IQ-OTHNCCD lung cancer dataset/
        └── The IQ-OTHNCCD lung cancer dataset/
            ├── Bengin cases/
            ├── Malignant cases/
            └── Normal cases/
```

---

## 10. Commands Reference

### Environment Setup

```powershell
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt

# Install PyTorch with CUDA 12.4 support (GPU acceleration)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Verify GPU is detected
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Classification

```powershell
# Train the classifier (both phases)
python Classification.py

# Evaluate saved classifier — prints full classification report
python evaluate_classification.py

# Monitor training with TensorBoard
tensorboard --logdir results/
```

### Detection

```powershell
# Step 1: Prepare YOLO dataset from classification folders (run once)
python Detection.py --mode prepare

# Step 2: Train YOLOv8m detector (uses prepared dataset)
python Detection.py --mode train

# Step 3: Prepare AND train in one command
python Detection.py

# Evaluate saved detector — prints per-class mAP, P, R, F1
python evaluate_detection.py

# Evaluate with custom weights path
python evaluate_detection.py --weights runs/detect/lung_detection/yolov8m_lung/weights/best.pt

# Evaluate with lower confidence threshold (catches more Benign detections)
python evaluate_detection.py --conf 0.15
```

### Web Interface

```powershell
# Start the Flask web server
python app.py

# Open in browser
# http://localhost:5000
```

### TensorBoard

```powershell
# View classification training logs
tensorboard --logdir results/

# View YOLO training logs
tensorboard --logdir runs/detect/lung_detection/
```

---

## 11. Requirements

### Python Dependencies

```
tensorflow>=2.15
keras>=3.0
torch>=2.6.0+cu124       # CUDA build — see setup above
torchvision
torchaudio
ultralytics>=8.0         # YOLOv8
opencv-python
Pillow
scikit-learn
numpy
matplotlib
seaborn
pandas
tensorboard
flask>=3.0
tqdm
pyyaml
```

Full pinned list: [`requirements.txt`](requirements.txt)

### Hardware

| Component | Minimum | Tested |
|---|---|---|
| GPU | 6 GB VRAM | NVIDIA RTX 4070 Laptop 8 GB |
| RAM | 16 GB | 16 GB |
| Storage | 5 GB free | — |
| CUDA | 11.8+ | 12.4 (driver 13.2) |
| Python | 3.10+ | 3.10.11 |

> **Note:** TensorFlow does not support GPU on native Windows for versions ≥ 2.11. The Keras classifier runs on CPU during inference via `app.py`. YOLOv8 uses CUDA via PyTorch and runs on GPU for both training and inference.

---

## 12. Limitations & Disclaimers

- **Not for clinical use.** This system is a research prototype. It must not be used for actual medical diagnosis without validation by a licensed radiologist.
- **Bounding box quality.** The detection model uses whole-image bounding boxes (generated automatically) rather than precise nodule-level annotations. The boxes localise the scan class, not the exact tumour location.
- **Dataset size.** With only 1,097 images, the model may not generalise to CT scans from different scanners, acquisition protocols, or patient populations.
- **Class naming.** The dataset spells "Benign" as "Bengin" — this is preserved exactly to match folder names on disk.

---

*Dataset: IQ-OTH/NCCD Lung Cancer Dataset (Kaggle) · Models: EfficientNetV2B3, YOLOv8m · Framework: TensorFlow/Keras, Ultralytics, Flask*
