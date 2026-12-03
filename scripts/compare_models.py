"""
compare_models.py

Reads results.csv from each model's training run on Google Drive,
then prints a comparison table and writes comparison_report.md.

Usage (run inside Colab after all 3 training runs finish):
    python scripts/compare_models.py --runs-root /content/drive/MyDrive/bolt-detection/runs

Output:
    {runs_root}/comparison_report.md
"""

import argparse
import csv
from pathlib import Path


MODEL_DIRS = {
    "yolo11n": "yolo11n/bolt_final",
    "yolo11s": "yolo11s/bolt_final",
    "yolov8s": "yolov8s/bolt_final",
}

# Column names as they appear in YOLO results.csv (spaces stripped)
METRIC_COLS = {
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50-95",
    "metrics/precision(B)": "P",
    "metrics/recall(B)": "R",
}


def read_best_row(results_csv: Path) -> dict[str, float] | None:
    """Return the row with the highest mAP50 from results.csv."""
    if not results_csv.exists():
        return None
    with results_csv.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # Strip whitespace from header keys
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in reader]
    if not rows:
        return None
    key = "metrics/mAP50(B)"
    best = max(rows, key=lambda r: float(r.get(key, 0) or 0))
    return {new: float(best.get(old, 0) or 0) for old, new in METRIC_COLS.items()}


def model_param_count(model_name: str) -> str:
    sizes = {"yolo11n": "2.6M", "yolo11s": "9.4M", "yolov8s": "11.2M"}
    return sizes.get(model_name, "?")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare training results of multiple YOLO models.")
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("/content/drive/MyDrive/bolt-detection/runs"),
        help="Root directory containing per-model run folders",
    )
    args = parser.parse_args()

    rows: list[dict] = []
    for model_name, rel_dir in MODEL_DIRS.items():
        csv_path = args.runs_root / rel_dir / "results.csv"
        metrics = read_best_row(csv_path)
        if metrics is None:
            print(f"[WARN] results.csv not found for {model_name}: {csv_path}")
            continue
        rows.append({"Model": model_name, "Params": model_param_count(model_name), **metrics})

    if not rows:
        print("[ERROR] No results found. Make sure training has completed and paths are correct.")
        return

    # Sort by mAP50 descending
    rows.sort(key=lambda r: r["mAP50"], reverse=True)
    best_model = rows[0]["Model"]

    # --- Print table to terminal ---
    header = f"{'Model':<10} {'Params':<8} {'mAP50':>7} {'mAP50-95':>10} {'P':>7} {'R':>7}"
    separator = "-" * len(header)
    print("\n" + "=" * len(header))
    print("  MODEL COMPARISON RESULTS")
    print("=" * len(header))
    print(header)
    print(separator)
    for r in rows:
        marker = " ◄ best" if r["Model"] == best_model else ""
        print(
            f"{r['Model']:<10} {r['Params']:<8} "
            f"{r['mAP50']:>7.4f} {r['mAP50-95']:>10.4f} "
            f"{r['P']:>7.4f} {r['R']:>7.4f}"
            f"{marker}"
        )
    print("=" * len(header))

    # --- Write markdown report ---
    report_path = args.runs_root / "comparison_report.md"
    lines = [
        "# Model Comparison Report — Bolt Loosening Detection\n",
        f"**Best model:** `{best_model}`\n",
        "| Model | Params | mAP50 | mAP50-95 | P | R |",
        "|-------|--------|-------|----------|---|---|",
    ]
    for r in rows:
        marker = " ✓" if r["Model"] == best_model else ""
        lines.append(
            f"| {r['Model']}{marker} | {r['Params']} | {r['mAP50']:.4f} | "
            f"{r['mAP50-95']:.4f} | {r['P']:.4f} | {r['R']:.4f} |"
        )
    lines += [
        "",
        "## Notes",
        "- Split: 80/20 train/val, seed=42, identical for all models",
        "- Epochs: 100",
        "- Image size: 640",
        "- Augmentation: fliplr=0.5, degrees=10, hsv_h=0.015, hsv_s=0.7, mosaic=1.0",
        "- Dataset: 3 classes (loose, slack, tight), ~300 images real capture",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
