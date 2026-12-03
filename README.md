# Bolt Loosening Detection — Personal Workspace

Data processing and model training workspace for the PBL2 E-Society Team 3 project.  
Raw images and manual annotations were collected by a teammate (see `Dataset/` folder).

For the full technical report, see [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md).

## Workspace Structure

```
Project Bolt/
├── docs/
│   ├── POS_Bolt Loosening Detection on Two-Wheeled vehicles POS Report.pdf
│   └── PROJECT_REPORT.md    ← full report: methods, results, analysis
├── scripts/
│   ├── validate_dataset.py  ← step 1: verify label-image pairs before training
│   ├── compare_models.py    ← step 5: generate comparison table from results.csv
│   └── render_predictions.py ← step 6: draw predictions on images
├── notebooks/
│   └── bolt_training.ipynb  ← Google Colab notebook: full training pipeline
├── log/
│   └── 2026-12-02 TzRIO.md  ← chronological work log
├── requirements.txt
├── README.md
└── Dataset/                 ← teammate's repo (do not modify)
```

## Quick Start

### 1. Validate dataset locally
```powershell
cd "e:\Rio\College\Semester 5\PBL\Project Bolt"
python scripts/validate_dataset.py
```

### 2. Upload to Google Drive
Upload these folders to `MyDrive/PBL_Bolt_Detecion/`:
- `Dataset/.../datasets/all/` → `datasets/all/`
- `Dataset/.../images/compressed/` → `images/compressed/`
- `scripts/` → `scripts/`

### 3. Train on Google Colab
1. Open `notebooks/bolt_training.ipynb` in Colab
2. Set runtime to **T4 GPU** (Runtime → Change runtime type)
3. Run all cells top-to-bottom for a full training run (~33 minutes for 3 models)
4. To resume in a new session without retraining: run Section 1 → Section 7

## Results Summary

| Model | mAP50 | mAP50-95 | P | R | Weights size |
|-------|-------|----------|---|---|-------------|
| YOLO11n | 0.918 | 0.671 | 0.876 | 0.827 | 5.5 MB |
| YOLO11s | 0.941 | 0.669 | 0.954 | 0.822 | 19.2 MB |
| **YOLOv8s** | **0.936** | **0.671** | **0.909** | **0.899** | **22.5 MB** |

**Recommended model: YOLOv8s** — highest recall (0.899), meaning it misses the fewest loose bolts.  
For edge deployment: YOLO11n (5.5 MB, nearly identical mAP50).

## Next Steps
- Expand dataset with Roboflow auto-labeling
- Re-run pipeline with larger dataset
- Add test set once dataset exceeds ~500 images
