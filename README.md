# Bolt Loosening Detection — Training & Evaluation Workspace

**Project:** PBL2 E-Society Team 3  
**Role of this repo:** Data processing, model training, and evaluation (Rio / TzRIO)  
**Dataset & annotations:** Collected and labeled by teammates (Ghifari, Erlangga, Anas)

This repo contains everything needed to reproduce the training pipeline — from raw dataset validation to multi-model comparison and unseen-image testing. It does **not** contain the dataset images themselves (those are on Google Drive, see below).

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Version History](#2-version-history)
3. [Workspace Structure](#3-workspace-structure)
4. [Google Drive Structure](#4-google-drive-structure)
5. [How to Run](#5-how-to-run)
6. [Results](#6-results)
7. [How to Read the Results](#7-how-to-read-the-results)
8. [Known Limitations](#8-known-limitations)
9. [Next Steps](#9-next-steps)

---

## 1. Project Overview

This project builds a computer vision model that detects bolt tightness on motorcycles from a photo. The original degree-based detection approach (from the POS report) was replaced with a simpler three-class gap indicator system:

| Class | Label | Meaning |
|-------|-------|---------|
| `tight` | baut rapat | Bolt is properly fastened |
| `loose` | baut longgar | Bolt is visibly loose, needs attention |
| `slack` | baut lepas | Bolt is missing or completely detached |

Three YOLO models were trained and compared: **YOLO11n**, **YOLO11s**, and **YOLOv8s**.

---

## 2. Version History

| Version | Date | Dataset | Label errors | Key change |
|---------|------|---------|-------------|------------|
| **v1.0** | 2026-12-02 | `datasets/all` | 22/300 (7.33%) | Initial training run |
| **v1.1** | 2026-12-05 | `datasets/all-v2` | 14/300 (4.67%) | Label cleanup + unseen-sample testing |

### What changed in v1.1

Ghifari re-examined every label against rendered model outputs and corrected:
- **WC (Wrong Class):** bolt labeled as the wrong class
- **BGwC (Background with Class):** background region incorrectly labeled as a bolt
- **BnC (Bolt no Class):** visible bolt with no label at all

This brought the error rate from 7.33% → 4.67%. The remaining 14 errors are mostly in the `tight` class and kept as-is for now.

Erlangga also contributed 100 raw unseen photos (never used in training) for visual testing.

For full analysis of v1.0 vs v1.1 differences, see [`docs/TRAINING_REPORT_v1.1.md`](docs/TRAINING_REPORT_v1.1.md).

---

## 3. Workspace Structure

```
Project Bolt/
│
├── docs/
│   ├── POS_Bolt Loosening Detection on Two-Wheeled vehicles POS Report.pdf
│   │   └── Original project specification document
│   ├── PROJECT_REPORT.md
│   │   └── Full technical report for v1.0 (methods, config, results, analysis)
│   └── TRAINING_REPORT_v1.1.md
│       └── v1.1 report (label changes, v1.0 vs v1.1 comparison, unseen testing)
│
├── scripts/
│   ├── validate_dataset.py
│   │   └── Checks every label has a matching image, reports class distribution
│   ├── compress_images.py
│   │   └── Resizes raw photos to 960×1280 JPEG 95% for training
│   ├── compare_models.py
│   │   └── Reads results.csv from each training run, prints comparison table
│   └── render_predictions.py
│       └── Runs inference and draws colored bounding boxes on images
│
├── notebooks/
│   ├── bolt_training.ipynb
│   │   └── v1.0 — full training pipeline (validate → split → train → compare)
│   ├── bolt_training_v1.1.ipynb
│   │   └── v1.1 — same pipeline using all-v2 labels + Section 8 unseen testing
│   └── unseen_testing_v1.1.ipynb
│       └── Standalone unseen testing notebook — runs all 3 models on unseen-sample,
│           generates side-by-side comparison grids and confidence distributions
│
├── log/
│   └── 2026-12-02 TzRIO.md
│       └── Chronological work log (decisions, errors, outputs, timestamps)
│
├── requirements.txt
├── README.md
└── Dataset/                    ← teammate's repo (do not modify)
    └── ws26deeplearning-esociety-screw-detection/
        ├── datasets/all/       ← v1.0 labels
        ├── datasets/all-v2/    ← v1.1 labels (corrected)
        └── images/
            ├── raw/            ← original full-resolution photos
            ├── compressed/     ← resized training images (960×1280)
            └── unseen-sample/  ← 100 raw photos for testing (never used in training)
```

---

## 4. Google Drive Structure

Training outputs and dataset images are stored on Google Drive in two separate folders (one per version). The repo does not contain images or model weights — those are too large for GitHub.

### v1.0 — `MyDrive/PBL_Bolt_Detecion/`

```
PBL_Bolt_Detecion/
├── datasets/
│   ├── all/labels/              ← 299 YOLO label files (original annotations)
│   └── split_seed42/            ← 80/20 train/val split (seed=42)
│       ├── images/train/        ← 240 training images
│       ├── images/val/          ← 59 validation images
│       └── data.yaml            ← YOLO dataset config
├── images/
│   └── compressed/              ← 300 compressed images used for training
├── runs/
│   ├── yolo11n/bolt_final/      ← YOLO11n training outputs
│   │   ├── weights/best.pt      ← best checkpoint (5.5 MB)
│   │   ├── results.csv          ← per-epoch metrics (100 rows)
│   │   ├── results.png          ← training curves (loss + mAP over epochs)
│   │   └── confusion_matrix_normalized.png
│   ├── yolo11s/bolt_final/      ← same structure, 19.2 MB weights
│   ├── yolov8s/bolt_final/      ← same structure, 22.5 MB weights
│   └── comparison_report.md     ← auto-generated model comparison table
└── scripts/                     ← copy of this repo's scripts/
```

### v1.1 — `MyDrive/PBL_Bolt_Detection_v1.1/`

```
PBL_Bolt_Detection_v1.1/
├── datasets/
│   ├── all-v2/labels/           ← 299 corrected label files (4.67% error rate)
│   └── split_seed42/            ← same 80/20 split as v1.0 (seed=42, for fair comparison)
├── images/
│   ├── compressed/              ← same 300 compressed images as v1.0
│   ├── unseen-sample/           ← 100 raw unseen photos (from Erlangga), organized by class
│   │   ├── loose/  (26 images)
│   │   ├── slack/  (25 images)
│   │   ├── tight/  (27 images)
│   │   └── multiple/ (22 images — multiple bolts in one frame)
│   ├── unseen-compressed/       ← unseen-sample after compression
│   └── unseen-rendered/         ← predictions drawn on unseen images, one folder per model
│       ├── yolo11n/
│       ├── yolo11s/
│       ├── yolov8s/
│       ├── comparison_loose.png     ← side-by-side 3 models × 3 samples
│       ├── comparison_slack.png
│       ├── comparison_tight.png
│       ├── comparison_multiple.png
│       └── confidence_distribution.png  ← histogram of detection confidence per class
├── runs/
│   ├── yolo11n/bolt_final/      ← YOLO11n v1.1 weights + metrics
│   ├── yolo11s/bolt_final/      ← YOLO11s v1.1 weights + metrics
│   ├── yolov8s/bolt_final/      ← YOLOv8s v1.1 weights + metrics
│   └── comparison_report.md
└── scripts/
```

---

## 5. How to Run

### Prerequisites
- Google account with Google Drive
- Google Colab (free tier is enough, select T4 GPU)
- This repo cloned or downloaded locally

### Step 1 — Validate dataset (local)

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

Create folder `PBL_Bolt_Detection_v1.1` in your Drive and upload:

| Local path | Drive destination |
|-----------|------------------|
| `Dataset/.../datasets/all-v2/` | `datasets/all-v2/` |
| `Dataset/.../images/compressed/` | `images/compressed/` |
| `Dataset/.../images/unseen-sample/` | `images/unseen-sample/` |
| `scripts/` (this repo) | `scripts/` |

### Step 3 — Run training

1. Upload `notebooks/bolt_training_v1.1.ipynb` to Google Colab
2. Set runtime: **Runtime → Change runtime type → T4 GPU**
3. Run cells top-to-bottom
4. Training finishes in ~33 minutes (3 models × ~11 min each)
5. Resume after disconnect: run Section 1 → Section 7, then continue

### Step 4 — Run unseen testing

After training (or in a new session with existing weights):

1. Upload `notebooks/unseen_testing_v1.1.ipynb` to Google Colab
2. Run all cells — this compresses unseen images, runs all 3 models, and generates comparison grids
3. **Download the notebook after running** (File → Download → Download .ipynb) to save outputs permanently

---

## 6. Results

### v1.1 Final Results

| Model | mAP50 | mAP50-95 | Precision | Recall | Weights |
|-------|-------|----------|-----------|--------|---------|
| YOLO11n | 0.939 | 0.647 | 0.897 | 0.870 | 5.5 MB |
| YOLO11s | 0.926 | 0.656 | 0.868 | 0.927 | 19.2 MB |
| **YOLOv8s** | **0.933** | **0.649** | **0.913** | **0.934** | **22.5 MB** |

**Per-class breakdown (YOLOv8s v1.1):**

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

## 7. How to Read the Results

### Metrics explained

**Precision** — Of all detections the model made, how many were correct?  
→ High precision = few false alarms.

**Recall** — Of all actual bolts in the images, how many did the model find?  
→ High recall = few misses. For safety applications, this matters more than precision.

**mAP50** — Mean Average Precision at IoU 0.5. A detection counts as correct if the predicted bounding box overlaps the ground truth by at least 50%. This is the main metric for comparing models.

**mAP50-95** — Same as mAP50 but averaged across stricter overlap thresholds (50% to 95%). This measures how precisely the box is placed, not just whether the bolt was found.

### Training curves (`results.png`)

Each run folder contains a `results.png` with 10 subplots:

| Plot | What it shows |
|------|--------------|
| `train/box_loss` | Bounding box regression loss during training — should decrease |
| `train/cls_loss` | Classification loss during training — should decrease |
| `train/dfl_loss` | Distribution focal loss — should decrease |
| `val/box_loss` | Box loss on validation set — should decrease and track train loss |
| `val/cls_loss` | Classification loss on validation — same |
| `metrics/precision(B)` | Precision over epochs — should increase and stabilize |
| `metrics/recall(B)` | Recall over epochs — should increase and stabilize |
| `metrics/mAP50(B)` | mAP50 over epochs — the main convergence indicator |
| `metrics/mAP50-95(B)` | mAP50-95 over epochs |

A healthy training run shows all loss curves going down and all metric curves going up, with val and train curves tracking each other without a large gap (which would indicate overfitting).

### Confusion matrix (`confusion_matrix_normalized.png`)

The confusion matrix is a grid where:
- **Rows** = actual class (what the bolt really is)
- **Columns** = predicted class (what the model said)
- **Values** = normalized proportion (0.0–1.0) per row

```
Example:
              Predicted →
              loose   slack   tight   background
Actual loose [ 0.95    0.02    0.03     0.00 ]
       slack [ 0.01    0.97    0.00     0.02 ]
       tight [ 0.05    0.02    0.88     0.05 ]
```

- **Diagonal** = correct predictions. Want these close to 1.0.
- **Off-diagonal** = errors. `tight → loose` means a tight bolt was predicted as loose.
- **background column** = model missed the bolt entirely.

The most dangerous error in this project is `loose → background` (a loose bolt not detected at all), or `loose → tight` (a loose bolt called tight). Watch the `tight` row — it consistently has the most errors across all versions.

### Unseen-sample results

The comparison grids (`comparison_loose.png`, etc.) show the **same image** predicted by all three models side by side. This lets you see directly where models agree or disagree on new data.

The confidence distribution chart shows how certain the model was for each class. A spike near 1.0 means the model detects bolts confidently. A spread or empty histogram means the model is uncertain or misses detections.

---

## 8. Known Limitations

- **`tight` is consistently the weakest class** (mAP50 ~0.81–0.94). Tight and loose bolts look almost identical in photos — the only difference is the gap width, which can be just a few pixels at 640px resolution.
- **Multi-bolt images are not supported.** The model was trained on single-bolt crops. The `multiple` subfolder in unseen-sample shows this clearly — detections are inconsistent.
- **14 label errors remain** in `all-v2`, mostly in `tight`. These will affect the model's ability to distinguish tight from loose in edge cases.
- **Val set is small (59 images).** With this few images, a single hard image can shift mAP by ~2%. All results should be read with ±2% uncertainty.

---

## 9. Next Steps

- Fix remaining 14 label errors in `all-v2`, prioritize `tight` images
- Collect dedicated multi-bolt training images to handle real-world frames
- Expand dataset via Roboflow auto-labeling (target: 500+ images for a proper test set)
- Experiment with `imgsz=1280` to give the model more pixel detail on small gaps
- Add a formal test set once dataset exceeds ~500 images
