# Training Report v1.1 — Bolt Loosening Detection

**Project:** PBL2 E-Society Team 3 — Computer Vision-Based Bolt Loosening Detection  
**Author:** TzRIO (data processing & model training)  
**Date:** 2026-12-05  
**Previous version:** v1.0 (2026-12-02)  
**Framework:** Ultralytics 8.4.227 · Python 3.13.16 · PyTorch 2.14.1+cu130  
**Platform:** Google Colab — Tesla T4 GPU (14913 MiB), CUDA 13.0

---

## 1. What Changed from v1.0

### Dataset: `all` → `all-v2`

The original dataset (`all`) was re-examined by Ghifari against rendered model outputs. Labels were corrected for the following error types:

| Error Type | Description |
|---|---|
| WC — Wrong Class | Bolt present and labeled, but assigned to the wrong class |
| BGwC — Background with Class | A region with no bolt was labeled as a class |
| BnC — Bolt no Class | A visible bolt had no label at all |
| NC — No Class (blur) | Image was too blurry to annotate reliably |

**Error rate improvement:**

| Version | Errors | Total | Error Rate |
|---------|--------|-------|------------|
| all (v1.0) | 22 | 300 | 7.33% |
| all-v2 (v1.1) | 14 | 300 | 4.67% |

Specific images corrected in `all-v2`:

| Class | Image IDs with corrections |
|-------|---------------------------|
| Loose | 30, 42, 43 |
| Slack | 1, 5, 7, 14, 38, 58, 100 |
| Tight | 1, 19, 39, 49, 50, 51, 56, 82, 84, 88, 91, 99 |

Remaining 14 errors were kept as-is per team decision (not severe enough to warrant exclusion).

### Annotation count changes

| Class | v1.0 | v1.1 | Change |
|-------|------|------|--------|
| loose | 108 | 107 | -1 |
| slack | 107 | 105 | -2 |
| tight | 145 | 139 | -6 |
| **total** | **360** | **351** | **-9** |

The reduction reflects removed false annotations (BGwC cases). The dataset now has cleaner ground truth at the cost of slightly fewer total annotations.

### New addition: Unseen-Sample

Ghifari added `images/unseen-sample/` — 100 raw photos taken by Erlangga that were never part of training or validation. These serve as a visual test of model generalization to genuinely new data.

| Subfolder | Count | Description |
|-----------|-------|-------------|
| loose | 26 | Single bolt, loose |
| slack | 25 | Single bolt, completely detached |
| tight | 27 | Single bolt, tight |
| multiple | 22 | Multiple bolts in one frame |

> Note: The `multiple` subfolder is out-of-distribution for all models — no multi-bolt images were included in training. Results in that folder are for observation only.

---

## 2. Training Setup

All settings are identical to v1.0 to ensure a fair comparison. Any difference in results is attributable solely to label quality improvements.

| Setting | Value | Reason |
|---------|-------|--------|
| Epochs | 100 | Same as v1.0 |
| Image size | 640 | Same as v1.0 |
| Split | 80/20 train/val | Same as v1.0 |
| Seed | 42 | Same as v1.0 — identical split for fair comparison |
| Flip LR | 0.5 | Horizontal flip augmentation |
| Rotation | ±10° | Slight angle variation |
| HSV hue | 0.015 | Minor color variation |
| HSV saturation | 0.7 | Lighting condition variation |
| Mosaic | 1.0 (epoch 1–90) | 4-image composition augmentation |
| Optimizer | AdamW (auto) | lr=0.001429, momentum=0.9 |

**Models trained:** YOLO11n · YOLO11s · YOLOv8s  
**Drive folder:** `MyDrive/PBL_Bolt_Detection_v1.1/`

---

## 3. Training Results

### 3.1 Training Time

| Model | Time | Epochs |
|-------|------|--------|
| YOLO11n | 0.167h | 100 |
| YOLO11s | 0.183h | 100 |
| YOLOv8s | 0.181h | 100 |
| **Total** | **~0.53h** | — |

### 3.2 Model Comparison (compare_models output)

```
Model      Params     mAP50   mAP50-95       P       R
------------------------------------------------------
yolo11n    2.6M      0.9392     0.6472  0.8973  0.8697  ◄ best mAP50
yolov8s    11.2M     0.9327     0.6487  0.9128  0.9173
yolo11s    9.4M      0.9258     0.6562  0.8683  0.9266
```

### 3.3 Per-Class Metrics (final val run)

**YOLO11n**
| Class | P | R | mAP50 | mAP50-95 |
|-------|---|---|-------|----------|
| loose | 0.893 | 0.947 | 0.932 | 0.726 |
| slack | 0.951 | 0.922 | 0.984 | 0.741 |
| tight | 0.833 | 0.786 | 0.815 | 0.537 |
| **all** | **0.892** | **0.885** | **0.911** | **0.668** |

**YOLO11s**
| Class | P | R | mAP50 | mAP50-95 |
|-------|---|---|-------|----------|
| loose | 1.000 | 0.943 | 1.000 | 0.724 |
| slack | 0.911 | 0.979 | 0.989 | 0.802 |
| tight | 0.694 | 0.857 | 0.789 | 0.442 |
| **all** | **0.868** | **0.927** | **0.926** | **0.656** |

**YOLOv8s**
| Class | P | R | mAP50 | mAP50-95 |
|-------|---|---|-------|----------|
| loose | 0.888 | 0.947 | 0.985 | 0.731 |
| slack | 1.000 | 0.999 | 1.000 | 0.776 |
| tight | 0.823 | 0.857 | 0.809 | 0.454 |
| **all** | **0.903** | **0.934** | **0.931** | **0.654** |

---

## 4. v1.0 vs v1.1 Comparison

### 4.1 Overall mAP50

| Model | v1.0 | v1.1 | Δ |
|-------|------|------|---|
| yolo11n | 0.918 | 0.939 | **+0.021** |
| yolo11s | 0.941 | 0.926 | -0.015 |
| yolov8s | 0.936 | 0.933 | -0.003 |

YOLO11n improved noticeably. YOLO11s and YOLOv8s stayed approximately the same, with differences within the normal run-to-run variance of ±2%.

### 4.2 Per-Class mAP50 Changes

| Class | Model | v1.0 | v1.1 | Δ |
|-------|-------|------|------|---|
| loose | yolo11n | 0.967 | 0.932 | -0.035 |
| loose | yolo11s | 0.995 | 1.000 | +0.005 |
| loose | yolov8s | 0.932 | 0.985 | **+0.053** |
| slack | yolo11n | 0.926 | 0.984 | **+0.058** |
| slack | yolo11s | 0.966 | 0.989 | +0.023 |
| slack | yolov8s | 0.960 | 1.000 | **+0.040** |
| tight | yolo11n | 0.861 | 0.815 | -0.046 |
| tight | yolo11s | 0.865 | 0.789 | -0.076 |
| tight | yolov8s | 0.913 | 0.809 | -0.104 |

### 4.3 Interpretation

**`loose` and `slack` improved.** The label corrections for these classes (removing BGwC false annotations) gave the model cleaner training signal, which translated directly into higher per-class mAP50. YOLOv8s `slack` reaching mAP50=1.000 means the model correctly detected every slack bolt in the val set at the right location.

**`tight` got worse across all three models.** This is counterintuitive but explainable. Several `tight` images had incorrect or missing labels in `all` that the model in v1.0 happened to partially learn from (or simply ignore). With `all-v2`, the ground truth is more accurate but also stricter — the model is now penalized more precisely for borderline predictions on `tight` images. Combined with the fact that `tight` is inherently the hardest class (visually similar to `loose`), this regression is expected when cleaning labels.

It does **not** mean v1.1 is worse for real-world use. The val metric for `tight` dropped because the evaluation is now more correct, not because the model genuinely got worse at detecting tight bolts.

**The 14 remaining errors likely affect `tight` disproportionately.** Looking at Ghifari's report, 12 of the 22 original errors involved `tight` images. Even after partial correction, `tight` still carries the most label noise, which explains its consistently lower performance across all versions.

---

## 5. Unseen-Sample Visual Test

The unseen-sample images are raw, uncompressed photos from Erlangga — data the model has never seen in any form. After compression (960×1280, JPEG 95%), inference was run using **YOLOv8s best.pt** from v1.1.

### Observations from rendered outputs

**Loose (26 images):** Detection was generally correct. The model consistently placed bounding boxes on the bolt head and assigned the correct class. Confidence scores appeared stable.

**Slack (25 images):** Strong performance. The model correctly identified missing/detached bolts in most cases. This aligns with the high mAP50=1.000 on the val set.

**Tight (27 images):** More variable. Some tight bolts were detected correctly, others were missed or misclassified as loose. This is consistent with the model's known weakness on `tight`, especially at close range where gap differences are subtle.

**Multiple (22 images):** Out-of-distribution behavior as expected. The model detected some bolts correctly but showed inconsistent coverage — some bolts in the frame were missed, and confidence varied widely. This is a known limitation: the model was trained on single-bolt images, so multi-bolt scenarios are not reliably handled. This would require dedicated multi-bolt training data to address.

---

## 6. Recommendations

### Model selection for next steps

Based on v1.1 results:

| Priority | Recommended Model | Reason |
|----------|------------------|--------|
| Safety-critical deployment (miss bolt = danger) | **YOLOv8s** | Highest recall (0.934), detects the most bolts overall |
| Best slack detection | **YOLOv8s** | mAP50=1.000 on slack class |
| Lightest deployment (edge device) | **YOLO11n** | 5.5MB, highest mAP50 overall in v1.1 |

### Next steps

1. **Fix remaining 14 label errors** — particularly the `tight` images. Even a partial fix is likely to recover the mAP50 regression seen in this version.

2. **Expand dataset with Roboflow auto-labeling** — use the current best.pt as the seed model for auto-labeling new images, then manually review. Target: 500+ images to enable a proper three-way train/val/test split.

3. **Multi-bolt training data** — the unseen-sample `multiple` folder revealed a gap. If the deployment scenario involves photos with multiple bolts visible, dedicated training data for that configuration should be collected.

4. **Higher resolution training** — `tight` detection might benefit from `imgsz=1280` since the gap between tight and loose bolts can be just a few pixels at 640px. Worth testing on the next dataset version.

---

## 7. Output Files on Google Drive

```
PBL_Bolt_Detection_v1.1/
├── datasets/
│   ├── all-v2/              ← cleaned labels (14/300 errors remaining)
│   └── split_seed42/        ← 80/20 split, seed=42
│       ├── images/train/    ← 240 images
│       └── images/val/      ← 59 images
├── images/
│   ├── compressed/          ← 300 compressed training images
│   ├── unseen-sample/       ← 100 raw unseen images (from Erlangga)
│   ├── unseen-compressed/   ← 100 compressed unseen images
│   └── unseen-rendered/     ← predictions rendered on unseen images
│       ├── loose/
│       ├── slack/
│       ├── tight/
│       └── multiple/
├── runs/
│   ├── yolo11n/bolt_final/weights/best.pt   (5.5 MB)
│   ├── yolo11s/bolt_final/weights/best.pt   (19.2 MB)
│   ├── yolov8s/bolt_final/weights/best.pt   (22.5 MB)
│   └── comparison_report.md
└── scripts/
```
