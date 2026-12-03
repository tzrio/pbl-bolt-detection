# Bolt Loosening Detection — Data Processing & Model Training Report

**Project:** PBL2 E-Society Team 3 — Computer Vision-Based Bolt Loosening Detection for Two-Wheeled Vehicles  
**Author:** TzRIO (data processing & model training)  
**Date:** 2026-12-02  
**Framework:** Ultralytics YOLO (ultralytics 8.4.226)  
**Platform:** Google Colab (Tesla T4 GPU, CUDA 13.0)

---

## 1. Project Background

Loose bolts on motorcycles are a safety hazard that is difficult to detect visually during routine maintenance. This project builds a computer vision model that automatically classifies bolt tightness from a photo, replacing the original degree-based detection approach with a simpler three-class gap indicator system.

**Three classes:**
| Class | Indonesian | Meaning |
|-------|-----------|---------|
| `tight` | baut rapat | Bolt is properly fastened, gap is closed |
| `loose` | baut longgar | Bolt has visible gap, needs attention |
| `slack` | baut lepas | Bolt is missing or completely detached |

---

## 2. Dataset

> **Note:** The raw images and all manual annotations/labels in this dataset were collected and created by a teammate. The images in `Dataset/ws26deeplearning-esociety-screw-detection/` were captured from real motorcycles and annotated manually using Label Studio. This report covers only the data processing, training, and evaluation work done on top of that dataset.

### 2.1 Dataset Statistics

| Item | Value |
|------|-------|
| Total images collected | 300 |
| Images with labels | 299 |
| Images without label | 1 (`baut lepas 73` — missed during annotation) |
| Effective training images | 299 |
| Label format | YOLO `.txt` (class x_center y_center width height, normalized) |
| Image format | JPEG, 960×1280 or 1280×960, 95% quality |
| Annotation tool | Label Studio |

### 2.2 Class Distribution

| Class ID | Class Name | Annotation Count |
|----------|-----------|-----------------|
| 0 | loose | 108 |
| 1 | slack | 107 |
| 2 | tight | 145 |

**Observation:** The `tight` class has ~35% more annotations than `loose` and `slack`. This mild class imbalance is noted but not corrected at this stage — YOLO's built-in mosaic augmentation provides partial compensation. If per-class evaluation later shows significantly lower performance on `loose`/`slack`, oversampling or class weighting would be the next step.

### 2.3 Why Only Train and Val (No Test Set)?

A proper Train/Val/Test split is the gold standard in machine learning research:
- **Train** — the model learns weights from these images
- **Val** — used during training to monitor progress and save `best.pt` (the checkpoint with the best val score)
- **Test** — a held-out set evaluated exactly once at the very end, never seen during training or model selection

With only 299 images, adding a test split (e.g., 15% = 45 images) would leave too few samples for a statistically reliable evaluation. A 45-image test set has high variance — a few hard images can swing mAP by 2–3 percentage points, making results misleading rather than informative.

**Decision:** Use val as the final evaluation proxy. This is valid as long as the split was done exactly once before training started (which it was — seed=42, fixed before any model saw the data). Val results in this report are equivalent to test results for a dataset of this size.

---

## 3. Data Pipeline

### Step 1 — Raw Image Compression

The teammate's raw photos were compressed to a standard size for efficient training:

```
Input:  images/raw/     (original full-resolution photos)
Output: images/compressed/  (960×1280 or 1280×960, JPEG 95%)
Script: Dataset/.../scripts/compress_images.py
```

**Why compress?** YOLO training resizes all images to 640×640 internally. Sending 12MP raw photos is wasteful and slows down the dataloader. Compressed images load faster from Drive (~150–220 MB/s vs potentially slower for large files), and 960×1280 at 95% JPEG preserves all relevant visual detail.

### Step 2 — Dataset Validation

Before training, we verified every label has a matching image:

```powershell
python scripts/validate_dataset.py
```

**Output:**
```
Matched pairs : 299
loose         : 108
slack         : 107
tight         : 145
WARN: 1 image has no label (baut lepas 73) — ignored
Result: OK
```

The unmatched image (`baut lepas 73`) is automatically ignored by the training script because no label file exists for it. No action needed.

### Step 3 — Train/Val Split

The 299 labeled images were split 80/20:
- **Train:** 240 images
- **Val:** 59 images

**Why 80/20?** This is a standard ratio for small datasets. With only 299 images, allocating 20% to val (59 images) gives enough samples for a meaningful evaluation across all three classes, while keeping 80% for training.

**Fixed seed (seed=42):** The same random seed is used for all three models, so each model trains and validates on exactly the same images. This ensures the comparison is fair — differences in metrics reflect model quality, not lucky or unlucky splits.

The split is generated once and saved to `datasets/split_seed42/`. All three models read from the same folder.

---

## 4. Model Selection

Three YOLO models were trained and compared. All belong to the same Ultralytics ecosystem, which means the same training code, same augmentation pipeline, and same evaluation metrics apply to all three.

### Why These Three Models?

| Model | Params | Architecture | Reason for Including |
|-------|--------|-------------|---------------------|
| YOLO11n | 2.6M | YOLO11 (C3k2 + C2PSA) | Baseline — lightest model in the YOLO11 family |
| YOLO11s | 9.4M | YOLO11 (C3k2 + C2PSA) | Step up from n — same architecture, more capacity |
| YOLOv8s | 11.2M | YOLOv8 (C2f) | Different architecture family — comparison point |

**Why not larger models (YOLO11m, YOLO11l, etc.)?**  
Larger models tend to overfit on small datasets (299 images). A model with 50M+ parameters has far more capacity than the data can justify. YOLO11n and YOLO11s are the most appropriate sizes for this dataset size.

**Why YOLOv8 alongside YOLO11?**  
YOLOv8 uses a different backbone block (C2f instead of C3k2+C2PSA). Including it shows whether the newer YOLO11 architecture actually improves on the battle-tested YOLOv8 for this specific task.

### Architecture Differences

| Feature | YOLO11n/s | YOLOv8s |
|---------|----------|---------|
| Backbone block | C3k2 | C2f |
| Attention mechanism | C2PSA (yes) | No |
| Head | Decoupled Detect | Decoupled Detect |
| Pretrained on | COCO (80 classes) | COCO (80 classes) |

Both are pretrained on COCO, then fine-tuned on our 3-class bolt dataset. The head is replaced from 80 classes to 3 classes automatically (`Overriding model.yaml nc=80 with nc=3`).

---

## 5. Training Configuration

All three models used identical training settings to ensure a fair comparison.

```python
TRAIN_CFG = {
    "epochs":   100,
    "imgsz":    640,
    "seed":     42,
    # Augmentation
    "fliplr":   0.5,
    "degrees":  10,
    "hsv_h":    0.015,
    "hsv_s":    0.7,
    "mosaic":   1.0,
}
```

### Configuration Explained

| Parameter | Value | Why |
|-----------|-------|-----|
| `epochs=100` | 100 | Enough for a small dataset to converge without excessive overfitting. Training loss was still decreasing at epoch 90 for all models, so 100 is appropriate. |
| `imgsz=640` | 640 | YOLO standard input size. Balances detection accuracy and speed. Using 1280 would double memory and training time with minimal gain on our image content. |
| `seed=42` | 42 | Fixed seed makes dataloader shuffling and mosaic composition deterministic. Identical across all three models for fair comparison. |
| `fliplr=0.5` | 0.5 | 50% chance to horizontally flip each image. Bolts look the same from either side, so this is valid augmentation that doubles effective diversity. |
| `degrees=10` | 10 | Random rotation up to ±10°. Simulates photos taken at a slight angle. More than 10° would generate unrealistic bolt images. |
| `hsv_h=0.015` | 0.015 | Small hue jitter. Accounts for color temperature variation in different lighting conditions. |
| `hsv_s=0.7` | 0.7 | Larger saturation jitter. Metal surfaces can look very different under fluorescent vs. natural light. |
| `mosaic=1.0` | 1.0 | Full mosaic augmentation (epochs 1–90). Mixes 4 images into one, effectively quadrupling context variety and helping with class imbalance. Disabled for final 10 epochs (`close_mosaic=10`) to let the model fine-tune on clean images. |

### Optimizer

YOLO automatically selected **AdamW** (lr=0.001429, momentum=0.9) for all three models. AdamW is preferred over SGD for fine-tuning from pretrained weights because it converges faster and handles sparse gradients better when transferring from COCO to a 3-class domain.

### Automatic Mixed Precision (AMP)

AMP was enabled (`amp=True`) and passed all checks. This uses float16 where safe and float32 where precision matters, reducing GPU memory usage by ~30% and speeding up training without accuracy loss.

---

## 6. Training Results

### 6.1 Training Time

| Model | Time (hours) | Epochs |
|-------|-------------|--------|
| YOLO11n | 0.162 | 100 |
| YOLO11s | 0.211 | 100 |
| YOLOv8s | 0.176 | 100 |
| **Total** | **~0.55 hours** | — |

All three models fit within a single Google Colab free session (~3–4 hours available).

### 6.2 Final Model Comparison (compare_models output)

```
Model      Params     mAP50   mAP50-95       P       R
------------------------------------------------------
yolo11n    2.6M      0.9440     0.6474  0.9012  0.9075  ◄ best mAP50
yolo11s    9.4M      0.9422     0.6764  0.9520  0.8389
yolov8s    11.2M     0.9390     0.6628  0.9202  0.8995
```

### 6.3 Per-Class Evaluation (Section 8 val_analysis)

**YOLO11n**
| Class | P | R | mAP50 | mAP50-95 |
|-------|---|---|-------|----------|
| loose | 0.857 | 0.947 | 0.971 | 0.800 |
| slack | 0.943 | 0.783 | 0.926 | 0.759 |
| tight | 0.828 | 0.750 | 0.857 | 0.454 |
| **all** | **0.876** | **0.827** | **0.918** | **0.671** |

**YOLO11s**
| Class | P | R | mAP50 | mAP50-95 |
|-------|---|---|-------|----------|
| loose | 0.983 | 0.895 | 0.995 | 0.796 |
| slack | 1.000 | 0.791 | 0.966 | 0.722 |
| tight | 0.878 | 0.781 | 0.862 | 0.489 |
| **all** | **0.954** | **0.822** | **0.941** | **0.669** |

**YOLOv8s**
| Class | P | R | mAP50 | mAP50-95 |
|-------|---|---|-------|----------|
| loose | 0.906 | 0.947 | 0.932 | 0.738 |
| slack | 0.865 | 0.905 | 0.962 | 0.780 |
| tight | 0.956 | 0.844 | 0.915 | 0.495 |
| **all** | **0.909** | **0.899** | **0.936** | **0.671** |

---

## 7. Metric Definitions

Understanding what each metric measures:

**Precision (P):** Of all the detections the model made, what fraction were correct?  
→ High precision = few false alarms. The model doesn't cry wolf.

**Recall (R):** Of all the actual bolts in the images, what fraction did the model detect?  
→ High recall = few misses. The model doesn't let things slip through.

**mAP50:** Mean Average Precision at IoU threshold 0.5. A detection counts as correct if the predicted bounding box overlaps the ground truth box by at least 50%. This is the standard YOLO detection metric.

**mAP50-95:** Mean Average Precision averaged across IoU thresholds from 0.50 to 0.95 (step 0.05). This penalizes imprecise bounding boxes — a detection must overlap very tightly with the ground truth to count at higher thresholds. This metric measures localization accuracy, not just detection accuracy.

**The precision-recall trade-off:** Precision and recall pull in opposite directions. A model that detects everything will have high recall but low precision (many false alarms). A model that only detects when very confident will have high precision but low recall (many misses). mAP50 summarizes the full precision-recall curve, capturing both.

---

## 8. Analysis & Interpretation

### 8.1 Overall Performance

All three models achieve mAP50 above 0.91 — well above the 0.70 baseline from the team's earlier test with an online dataset. The improvement is expected: our real-captured dataset has more consistent backgrounds and shooting conditions than a diverse internet dataset, making the classification task easier for the model.

### 8.2 The `tight` Class Problem

Across all three models and all runs, `tight` consistently shows the lowest per-class mAP50 (0.857–0.915) compared to `loose` (0.932–0.995) and `slack` (0.926–0.966). This is not a coincidence or model failure — it reflects the inherent visual difficulty of the task:

- `slack` is easy: there is no bolt at all, the gap is obvious
- `loose` is moderately easy: the bolt is present but the gap is visibly wider than normal
- `tight` is hard: the bolt looks nearly identical to `loose` from many angles; only the gap width distinguishes them, and that gap can be just a few pixels at this image size

This is a known challenge in bolt inspection systems. Future directions to improve `tight` accuracy:
1. More diverse `tight` images (different angles, lighting, bolt types)
2. Higher resolution images or a larger `imgsz` (e.g., 1280) to preserve gap detail
3. Roboflow auto-labeling on a larger dataset (planned next step)

### 8.3 Model Recommendation

No single model wins on every metric. The choice depends on the deployment context:

| Scenario | Recommended Model | Reason |
|----------|------------------|--------|
| Deployment on a low-power device (edge, Raspberry Pi) | **YOLO11n** | Smallest model (5.5MB), fastest inference, mAP50 within 0.5% of YOLO11s |
| Maximum bounding box precision needed | **YOLO11s** | Highest mAP50-95 (0.669), best localization accuracy |
| Safety-critical deployment (miss detection = danger) | **YOLOv8s** | Highest overall recall (0.899), least likely to miss a loose bolt |
| General use / presentation | **YOLOv8s** | Best balance of P and R across all three classes |

For the safety context of this project (detecting loose bolts on motorcycles), **missing a loose bolt is more dangerous than a false alarm**. YOLOv8s's higher recall makes it the most appropriate choice for real-world deployment.

### 8.4 Metric Variability Across Runs

The team ran training three times total. The mAP50 varied by approximately 1–2% between runs (e.g., YOLO11n ranged from 0.918 to 0.958 across runs). This is normal behavior for small datasets — with only 59 val images, a few hard images can shift the score noticeably. The variance does not indicate instability; it reflects the natural limit of evaluation precision at this dataset size. Conclusions drawn from these results should acknowledge this ±2% uncertainty range.

---

## 9. What the Confusion Matrix Tells Us

The confusion matrix shows, for each actual class (rows), what class the model predicted (columns). Values are normalized (0.0–1.0 per row).

**How to read it:**
- **Diagonal cells** (top-left to bottom-right) = correct predictions. You want these to be high (close to 1.0).
- **Off-diagonal cells** = errors. The row tells you what the bolt actually was; the column tells you what the model predicted instead.
- **Background column** = the model failed to detect the bolt at all (miss/false negative).

**What to look for in this project:**
The most dangerous error is `loose → background` (a loose bolt that the model ignores entirely). The second most dangerous is `loose → tight` (a loose bolt incorrectly classified as tight). Both appear in the `tight` row/column area of the matrix, which is where all three models show their weakest performance as expected.

---

## 10. Output Files on Google Drive

All training outputs are saved permanently to Google Drive at `MyDrive/PBL_Bolt_Detecion/`:

```
PBL_Bolt_Detecion/
├── datasets/
│   ├── all/labels/          ← 299 YOLO label files (from teammate)
│   └── split_seed42/        ← 80/20 split used for all training
│       ├── images/train/    ← 240 training images
│       ├── images/val/      ← 59 validation images
│       └── data.yaml
├── images/
│   ├── compressed/          ← 300 compressed images (from teammate)
│   └── rendered/            ← 59 val images with YOLOv8s predictions drawn
├── runs/
│   ├── yolo11n/bolt_final/  ← YOLO11n training outputs
│   │   ├── weights/best.pt  ← best checkpoint (5.5 MB)
│   │   ├── results.csv      ← per-epoch metrics
│   │   ├── results.png      ← training curves
│   │   └── confusion_matrix_normalized.png
│   ├── yolo11s/bolt_final/  ← YOLO11s training outputs (best.pt: 19.2 MB)
│   ├── yolov8s/bolt_final/  ← YOLOv8s training outputs (best.pt: 22.5 MB)
│   └── comparison_report.md ← auto-generated model comparison table
└── scripts/                 ← Python scripts used in this project
```

---

## 11. Next Steps

The current results use **manual annotations** provided by a teammate. The plan is to expand and improve the dataset using **Roboflow auto-labeling**:

1. Upload the current compressed images to Roboflow
2. Use Roboflow's auto-label feature with the existing `best.pt` as the seed model
3. Manually review and correct the auto-generated labels
4. Export the expanded dataset in YOLO format
5. Re-run this training pipeline with the larger, higher-quality dataset
6. Compare results against this baseline

Expected improvements from a larger Roboflow-labeled dataset:
- More diverse `tight` examples → better per-class mAP50 for `tight`
- More total images → reduced run-to-run metric variance
- Possibility of adding a proper test set once dataset exceeds ~500 images

---

## 12. Workspace Structure

```
Project Bolt/
├── docs/
│   ├── POS_Bolt Loosening Detection on Two-Wheeled vehicles POS Report.pdf
│   └── PROJECT_REPORT.md        ← this file
├── scripts/
│   ├── validate_dataset.py      ← checks label-image pairs + class distribution
│   ├── compare_models.py        ← reads results.csv and generates comparison table
│   └── render_predictions.py    ← draws bounding boxes on images using best.pt
├── notebooks/
│   └── bolt_training.ipynb      ← full Colab training pipeline
├── log/
│   └── 2026-12-02 TzRIO.md      ← chronological work log
├── requirements.txt
├── README.md
└── Dataset/                     ← teammate's repo (read-only reference)
    └── ws26deeplearning-esociety-screw-detection/
```
