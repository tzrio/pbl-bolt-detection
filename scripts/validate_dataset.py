"""
validate_dataset.py

Checks that every label in datasets/all/labels/ has a matching image in
images/compressed/, and reports per-class distribution.

Usage (run from Project Bolt root or pass explicit paths):
    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --labels path/to/labels --images path/to/compressed

Exit code 0 = all OK, exit code 1 = mismatches found.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

CLASS_NAMES = {0: "loose", 1: "slack", 2: "tight"}

DATASET_ROOT = Path(__file__).resolve().parent.parent / "Dataset" / "ws26deeplearning-esociety-screw-detection"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate label-image pairs and class distribution.")
    parser.add_argument(
        "--labels",
        type=Path,
        default=DATASET_ROOT / "datasets" / "all" / "labels",
        help="Directory containing YOLO .txt label files",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=DATASET_ROOT / "images" / "compressed",
        help="Directory containing compressed images",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.labels.exists():
        sys.exit(f"[ERROR] Labels directory not found: {args.labels}")
    if not args.images.exists():
        sys.exit(f"[ERROR] Images directory not found: {args.images}")

    # Index all images by stem for fast lookup
    image_by_stem: dict[str, Path] = {
        p.stem: p
        for p in args.images.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }

    label_paths = sorted(p for p in args.labels.glob("*.txt") if p.is_file())
    if not label_paths:
        sys.exit(f"[ERROR] No .txt label files found in {args.labels}")

    matched: list[tuple[Path, Path]] = []
    labels_missing_image: list[Path] = []
    class_counter: Counter = Counter()

    for lbl in label_paths:
        clean_stem = unquote(lbl.stem)
        img = image_by_stem.get(clean_stem)
        if img is None:
            labels_missing_image.append(lbl)
        else:
            matched.append((img, lbl))
            # Count classes from label content
            for line in lbl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    cls_id = int(line.split()[0])
                    class_counter[cls_id] += 1

    # Images that have no label
    matched_image_stems = {img.stem for img, _ in matched}
    images_missing_label = [
        p for stem, p in image_by_stem.items() if stem not in matched_image_stems
    ]

    # --- Report ---
    print("=" * 50)
    print("  DATASET VALIDATION REPORT")
    print("=" * 50)
    print(f"  Labels directory : {args.labels}")
    print(f"  Images directory : {args.images}")
    print("-" * 50)
    print(f"  Total label files : {len(label_paths)}")
    print(f"  Total image files : {len(image_by_stem)}")
    print(f"  Matched pairs     : {len(matched)}")
    print("-" * 50)

    if class_counter:
        print("  Class distribution (annotation counts):")
        for cls_id, name in CLASS_NAMES.items():
            count = class_counter.get(cls_id, 0)
            bar = "█" * (count // 5)
            print(f"    [{cls_id}] {name:<8} : {count:>4}  {bar}")
    else:
        print("  [WARN] No annotation data read (labels may be empty).")

    print("-" * 50)

    has_errors = False

    if labels_missing_image:
        has_errors = True
        print(f"  [FAIL] {len(labels_missing_image)} label(s) have NO matching image:")
        for p in labels_missing_image[:10]:
            print(f"         - {unquote(p.stem)}")
        if len(labels_missing_image) > 10:
            print(f"         ... and {len(labels_missing_image) - 10} more")

    if images_missing_label:
        print(f"  [WARN] {len(images_missing_label)} image(s) have NO matching label (will be ignored):")
        for p in images_missing_label[:5]:
            print(f"         - {p.stem}")
        if len(images_missing_label) > 5:
            print(f"         ... and {len(images_missing_label) - 5} more")

    print("=" * 50)

    if has_errors:
        print("  Result: FAIL — fix missing images before training.")
        sys.exit(1)
    else:
        print("  Result: OK — dataset is ready for training.")
        sys.exit(0)


if __name__ == "__main__":
    main()
