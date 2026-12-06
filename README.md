# Bolt Loosening Detection — Training & Evaluation Workspace

**Project:** PBL2 E-Society Team 3  
**Role of this repo:** Data processing, model training, and evaluation (Rio / TzRIO)  
**Dataset & annotations:** Collected and labeled by teammates (Ghifari, Erlangga, Anas) — repo: [ws26deeplearning-esociety-screw-detection](https://github.com/2oog/ws26deeplearning-esociety-screw-detection)

This repo contains the full training pipeline — from raw dataset validation to multi-model training, evaluation, and unseen-image testing. Dataset images and model weights are stored on Google Drive (too large for GitHub).

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Version History](#2-version-history)
3. [How Machine Learning Works Here](#3-how-machine-learning-works-here)
4. [How the Data Flows](#4-how-the-data-flows)
5. [Workspace Structure](#5-workspace-structure)
6. [Google Drive Structure & What Each Output Means](#6-google-drive-structure--what-each-output-means)
7. [How to Run](#7-how-to-run)
8. [Results](#8-results)
9. [How to Read the Results](#9-how-to-read-the-results)
10. [Known Limitations](#10-known-limitations)
11. [Next Steps](#11-next-steps)

---

## 1. Project Overview

This project builds a computer vision model that detects bolt tightness on motorcycles from a photo. The original degree-based detection approach (from the POS report) was replaced with a three-class gap indicator system:

| Class | Label | Meaning |
|-------|-------|---------|
| `tight` | baut rapat | Bolt is properly fastened, gap is closed |
| `loose` | baut longgar | Bolt is visibly loose, gap is open |
| `slack` | baut lepas | Bolt is missing or completely detached |

Three YOLO models were trained and compared: **YOLO11n**, **YOLO11s**, and **YOLOv8s**.

---

## 2. Version History

| Version | Date | Dataset | Label errors | Key change |
|---------|------|---------|-------------|------------|
| v1.0 | 2026-12-02 | `datasets/all` | 22/300 (7.33%) | Initial training run |
| **v1.1** | 2026-12-05 | `datasets/all-v2` | 14/300 (4.67%) | Label cleanup + unseen-sample testing |

### What changed in v1.1

Ghifari re-examined every label against rendered model outputs and corrected:

| Error type | Meaning |
|-----------|---------|
| WC — Wrong Class | Bolt is labeled but assigned to the wrong class |
| BGwC — Background with Class | A region with no bolt was incorrectly labeled |
| BnC — Bolt no Class | A visible bolt had no label at all |

Error rate dropped from 7.33% → 4.67%. Remaining 14 errors are mostly in the `tight` class and kept as-is for now.

Erlangga also contributed 100 raw unseen photos (never used in training) for a generalization test.

Full analysis: [`docs/TRAINING_REPORT_v1.1.md`](docs/TRAINING_REPORT_v1.1.md)

---

## 3. How Machine Learning Works Here

This section explains the full ML pipeline from data to model, for anyone unfamiliar with the process.

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TRAINING PHASE                               │
│                                                                     │
│  Raw photos  →  Compress  →  Label  →  Split 80/20  →  Train YOLO  │
│                                                                     │
│  Input: 300 photos of motorcycle bolts                              │
│  Labels: each photo has a .txt file marking where the bolt is       │
│          and what class it is (tight/loose/slack)                   │
│  Output: best.pt — a trained model file                             │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│                       EVALUATION PHASE                              │
│                                                                     │
│  Val set (20%) → Run model → Compare predictions vs labels          │
│                                                                     │
│  Output: metrics (mAP50, Precision, Recall, Confusion Matrix)       │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│                     UNSEEN TESTING PHASE                            │
│                                                                     │
│  New photos (never seen before) → Run model → Inspect predictions   │
│                                                                     │
│  Input: 100 raw photos from Erlangga (no labels, never in training) │
│  Output: rendered photos with bounding boxes drawn by the model     │
│          → these boxes are the model's own prediction, not labels   │
└─────────────────────────────────────────────────────────────────────┘
```

### What is YOLO?

YOLO (You Only Look Once) is an object detection model. It takes a photo as input and outputs:
- **Where** the object is (a bounding box — the rectangle drawn on the photo)
- **What** the object is (the class: tight / loose / slack)
- **How confident** it is (a score from 0.0 to 1.0)

We use a pretrained YOLO model (trained on COCO with 80 general classes) and **fine-tune** it on our bolt dataset. Fine-tuning means we replace the final detection head from 80 classes to 3 classes and continue training with our data, keeping the visual feature knowledge the model already learned.

### Why three models?

We trained YOLO11n, YOLO11s, and YOLOv8s to compare them under identical conditions (same split, same augmentation, same seed). Each has a different tradeoff:

| Model | Params | Architecture | Strength |
|-------|--------|-------------|---------|
| YOLO11n | 2.6M | YOLO11 (C3k2+C2PSA) | Lightest, fastest inference |
| YOLO11s | 9.4M | YOLO11 (C3k2+C2PSA) | More capacity, same family |
| YOLOv8s | 11.2M | YOLOv8 (C2f) | Different architecture, high recall |

---

## 4. How the Data Flows

This section shows exactly what happens to the data at each step.

```
Dataset/ws26deeplearning-esociety-screw-detection/
│
├── images/raw/                     ← Step 0: original photos (full resolution)
│       ↓
│   compress_images.py              ← Step 1: resize to 960×1280, JPEG 95%
│       ↓
├── images/compressed/              ← 300 compressed photos, ready for training
│       ↓
│   validate_dataset.py             ← Step 2: check every label has a matching photo
│       ↓
├── datasets/all-v2/labels/         ← 299 label files (1 image had no label — skipped)
│   Each .txt file contains one line per bolt:
│   [class_id]  [x_center]  [y_center]  [width]  [height]
│   e.g.: 2 0.512 0.438 0.145 0.201   ← class 2 = tight
│       ↓
│   prepare_split() in notebook     ← Step 3: shuffle & split 80/20, seed=42
│       ↓
├── datasets/split_seed42/
│   ├── images/train/  (240 images) ← model learns from these
│   └── images/val/    (59 images)  ← model never trained on these, used for evaluation
│       ↓
│   YOLO model.train()              ← Step 4: training (100 epochs, ~11 min per model)
│       ↓
├── runs/<model>/bolt_final/
│   └── weights/best.pt             ← trained model — checkpoint with best val mAP50
│       ↓
│   YOLO model.val()                ← Step 5: evaluate best.pt on val set
│       ↓
│   metrics: mAP50, P, R, confusion matrix (saved to runs/ folder)
│       ↓
│   render_predictions.py           ← Step 6: run best.pt on unseen-sample photos
│       ↓
└── images/unseen-rendered/         ← photos with bounding boxes drawn by the model
    ├── loose/
    ├── slack/
    ├── tight/
    └── multiple/
```

### What is a label file?

Each `.txt` label file corresponds to one photo. Each line inside describes one bolt annotation:

```
2 0.512 0.438 0.145 0.201
│    │       │       │      └── box height (as fraction of image height)
│    │       │       └───────── box width (as fraction of image width)
│    │       └───────────────── y center of the box (fraction)
│    └───────────────────────── x center of the box (fraction)
└────────────────────────────── class ID: 0=loose, 1=slack, 2=tight
```

All values are normalized (0.0–1.0 relative to image dimensions), which makes labels resolution-independent.

### What is the train/val split?

The 299 labeled images are shuffled randomly (seed=42, so it's always the same shuffle) and split:
- **80% → train (240 images):** the model updates its weights using these
- **20% → val (59 images):** the model never trains on these; they are used only to measure performance

The same seed=42 is used in all versions so the split is identical across v1.0 and v1.1 — any difference in results comes purely from label quality, not from getting different val images.

### What is unseen testing?

After training, we take 100 completely new photos (from Erlangga) that were **never in the dataset at all** — no label, never seen during training or validation. We run the trained model on them and visually inspect the predictions.

This is different from val evaluation: val has labels so we can measure accuracy. Unseen testing has no labels, so we just look at whether the model's bounding boxes make visual sense. It tests real-world generalization.

---

## 5. Workspace Structure

```
Project Bolt/
│
├── docs/
│   ├── POS_...Report.pdf              ← original project specification
│   ├── PROJECT_REPORT.md              ← full technical report for v1.0
│   └── TRAINING_REPORT_v1.1.md        ← v1.1: label changes, comparison, unseen analysis
│
├── scripts/
│   ├── validate_dataset.py            ← checks label-image pairs, reports class counts
│   ├── compress_images.py             ← resizes raw photos to 960×1280 JPEG 95%
│   ├── compare_models.py              ← reads results.csv, prints comparison table
│   └── render_predictions.py          ← draws colored bounding boxes on images
│
├── notebooks/
│   ├── bolt_training.ipynb            ← v1.0 Colab notebook
│   └── bolt_training_v1.1.ipynb       ← v1.1 Colab notebook (all sections including
│                                         unseen testing in Section 8)
│
├── log/
│   └── 2026-12-02 TzRIO.md            ← chronological work log
│
├── requirements.txt
├── README.md
└── Dataset/                           ← teammate's repo (do not modify)
                                           https://github.com/2oog/ws26deeplearning-esociety-screw-detection
```

---

## 6. Google Drive Structure & What Each Output Means

Training outputs are saved to Google Drive. Here is exactly what each file and folder contains and how to read it.

### v1.1 — `MyDrive/PBL_Bolt_Detection_v1.1/`

```
PBL_Bolt_Detection_v1.1/
│
├── datasets/
│   ├── all-v2/
│   │   └── labels/                    ← 299 YOLO .txt label files (corrected annotations)
│   │
│   └── split_seed42/
│       ├── images/
│       │   ├── train/                 ← 240 images the model trained on
│       │   └── val/                   ← 59 images used for evaluation only
│       └── data.yaml                  ← tells YOLO where the data is and what the classes are
│
├── images/
│   ├── compressed/                    ← 300 training images at 960×1280 JPEG 95%
│   ├── unseen-sample/                 ← 100 raw photos from Erlangga (never in training)
│   │   ├── loose/   (26 photos)
│   │   ├── slack/   (25 photos)
│   │   ├── tight/   (27 photos)
│   │   └── multiple/ (22 photos)      ← multiple bolts per frame, out-of-distribution
│   ├── unseen-compressed/             ← unseen-sample after compression
│   ├── unseen-rendered/               ← unseen photos with model predictions drawn on them
│   │   ├── loose/                     ← each .jpg here is an unseen photo + colored boxes
│   │   ├── slack/                     │   drawn by the model (NOT manual labels)
│   │   ├── tight/                     │   🔴 red = loose · 🟡 orange = slack · 🟢 green = tight
│   │   └── multiple/                  │
│   └── unseen-previews/               ← grid images: 3 sample photos per class side by side
│       ├── preview_loose.png              saved automatically when Section 8 runs
│       ├── preview_slack.png
│       ├── preview_tight.png
│       └── preview_multiple.png
│
├── runs/
│   ├── yolo11n/bolt_final/            ─┐
│   ├── yolo11s/bolt_final/             ├── one folder per model, same structure inside
│   └── yolov8s/bolt_final/            ─┘
│       │
│       ├── weights/
│       │   ├── best.pt                ← the trained model (best val mAP50 checkpoint)
│       │   └── last.pt                ← checkpoint from final epoch (usually not used)
│       │
│       ├── results.csv                ← per-epoch metrics table (100 rows)
│       │   columns: epoch, train loss, val loss, precision, recall, mAP50, mAP50-95
│       │
│       ├── results.png                ← training curves chart (10 subplots)
│       │   shows how loss and metrics changed over 100 epochs
│       │
│       ├── confusion_matrix_normalized.png  ← shows error patterns per class
│       │
│       ├── labels.jpg                 ← distribution of bounding box sizes and positions
│       │   useful to see if annotations are consistent
│       │
│       ├── PR_curve.png               ← precision-recall tradeoff curve
│       └── F1_curve.png               ← F1 score vs confidence threshold
│
└── scripts/                           ← copy of this repo's scripts/ folder
```

---

## 7. How to Run

### Step 1 — Validate dataset (local, optional but recommended)

```powershell
cd "e:\Rio\College\Semester 5\PBL\Project Bolt"
python scripts/validate_dataset.py
```

Expected output:
```
Matched pairs : 299
loose         : 107
slack         : 105
tight         : 139
Result: OK
```

### Step 2 — Upload to Google Drive

Create folder `PBL_Bolt_Detection_v1.1` and upload:

| What | From (local) | To (Drive) |
|------|-------------|------------|
| Corrected labels | `Dataset/.../datasets/all-v2/` | `datasets/all-v2/` |
| Training images | `Dataset/.../images/compressed/` | `images/compressed/` |
| Unseen photos | `Dataset/.../images/unseen-sample/` | `images/unseen-sample/` |
| Scripts | `scripts/` (this repo) | `scripts/` |

### Step 3 — Open notebook in Colab

1. Upload `notebooks/bolt_training_v1.1.ipynb` to Google Colab
2. Set runtime: **Runtime → Change runtime type → T4 GPU**
3. Run all cells top-to-bottom

**What each section does:**

| Section | What it does | Output |
|---------|-------------|--------|
| 1 — Setup | Mounts Drive, checks paths, installs ultralytics | Confirms all paths exist |
| 2 — Validate | Runs `validate_dataset.py` | Confirms 299 matched pairs |
| 3 — Split | Shuffles and splits dataset 80/20 (seed=42) | `datasets/split_seed42/` |
| 4 — Train Config | Defines shared training settings | Printed config |
| 5 — Training | Trains YOLO11n, YOLO11s, YOLOv8s sequentially | `runs/*/bolt_final/weights/best.pt` |
| 6 — Compare | Reads results.csv, prints comparison table | `runs/comparison_report.md` |
| 7 — Resume | Restores variables in a new session | No new files |
| 8 — Unseen Testing | Compresses + renders unseen photos, saves previews | `images/unseen-rendered/` + `images/unseen-previews/` |

### Step 4 — Resume in a new Colab session

If Colab disconnects after training is done, do not retrain. Instead:
1. Run Section 1 (Setup)
2. Run Section 7 (Resume) — this restores all path variables
3. Continue from any section you need

---

## 8. Results

### v1.1

| Model | mAP50 | mAP50-95 | Precision | Recall | Weights |
|-------|-------|----------|-----------|--------|---------|
| YOLO11n | 0.939 | 0.647 | 0.897 | 0.870 | 5.5 MB |
| YOLO11s | 0.926 | 0.656 | 0.868 | 0.927 | 19.2 MB |
| **YOLOv8s** | **0.933** | **0.649** | **0.913** | **0.934** | **22.5 MB** |

**YOLOv8s per-class:**

| Class | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| loose | 0.888 | 0.947 | 0.985 | 0.731 |
| slack | 1.000 | 0.999 | 1.000 | 0.776 |
| tight | 0.823 | 0.857 | 0.809 | 0.454 |

### v1.0 vs v1.1 (mAP50)

| Model | v1.0 | v1.1 | Change |
|-------|------|------|--------|
| YOLO11n | 0.918 | 0.939 | +0.021 |
| YOLO11s | 0.941 | 0.926 | -0.015 |
| YOLOv8s | 0.936 | 0.933 | -0.003 |

---

## 9. How to Read the Results

### Metrics

**Precision** — Of all detections the model made, what fraction were correct?  
High precision = few false alarms. The model doesn't report a loose bolt when it isn't.

**Recall** — Of all actual bolts in the images, what fraction did the model find?  
High recall = few misses. For safety applications this matters more than precision — missing a loose bolt is worse than a false alarm.

**mAP50** — Mean Average Precision at IoU ≥ 0.5. A detection counts as correct if the predicted box overlaps the ground truth box by at least 50%. This is the standard YOLO comparison metric.

**mAP50-95** — Same as mAP50 but averaged across overlap thresholds from 50% to 95%. This measures how precisely the box is placed, not just whether the bolt was found.

### Training curves (`results.png`)

The chart has 10 subplots. Here is what each one means:

| Subplot | Good sign |
|---------|-----------|
| `train/box_loss` | Goes down steadily |
| `train/cls_loss` | Goes down steadily |
| `train/dfl_loss` | Goes down steadily |
| `val/box_loss` | Goes down and tracks train loss (not much higher) |
| `val/cls_loss` | Same |
| `metrics/precision` | Goes up and stabilizes |
| `metrics/recall` | Goes up and stabilizes |
| `metrics/mAP50` | Goes up — this is the main convergence indicator |
| `metrics/mAP50-95` | Goes up |

If val loss is much higher than train loss, the model is overfitting (memorizing training data instead of learning general features).

### Confusion matrix (`confusion_matrix_normalized.png`)

Rows = actual class · Columns = predicted class · Values = proportion (0.0–1.0)

```
                  Predicted
              loose   slack   tight   background
Actual loose [ 0.95    0.02    0.03     0.00 ]  → 95% of loose bolts correctly identified
       slack [ 0.01    0.97    0.00     0.02 ]  → 97% of slack bolts correctly identified
       tight [ 0.05    0.02    0.88     0.05 ]  → 88% correct, 5% confused with loose
```

- **Diagonal** = correct predictions. Want these close to 1.0.
- **Off-diagonal** = errors. `tight → loose` row means tight bolt was called loose.
- **background column** = model missed the bolt completely (false negative).

The most dangerous error in this project is `loose → background` (a loose bolt not detected) or `loose → tight` (a loose bolt called tight). The `tight` row consistently shows the most errors across all versions.

### Unseen-rendered photos

The images in `unseen-rendered/` are the original unseen photos with colored boxes drawn on them **by the model**. These are predictions, not labels — there are no ground truth labels for these photos.

Color guide:
- 🔴 **Red box** = model predicts `loose`
- 🟡 **Orange box** = model predicts `slack`
- 🟢 **Green box** = model predicts `tight`

A number next to each box (e.g., `0.87`) is the confidence score — how certain the model is. Above 0.25 means the model is confident enough to report a detection.

The preview grids in `unseen-previews/` show 3 sample images per class side by side, saved as PNG for easy sharing.

---

## 10. Known Limitations

- **`tight` is consistently the weakest class** (mAP50 ~0.81–0.94). Tight and loose bolts look almost identical — the only difference is gap width, which can be just a few pixels at 640px resolution.
- **Multi-bolt images not supported.** The model was trained on single-bolt images only. The `multiple` folder in unseen-sample shows inconsistent results because this scenario was never in training.
- **14 label errors remain** in `all-v2`, mostly in `tight`. These affect the model's ability to distinguish tight from loose in edge cases.
- **Small val set (59 images).** Results carry ±2% uncertainty — a few hard images can shift mAP noticeably.

---

## 11. Next Steps

- Fix remaining 14 label errors in `all-v2`, prioritize `tight` images
- Collect dedicated multi-bolt training images
- Expand dataset via Roboflow auto-labeling (target: 500+ images)
- Experiment with `imgsz=1280` for better `tight` detection
- Add a formal test set once dataset exceeds ~500 images
