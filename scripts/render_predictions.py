"""Render YOLO predictions onto ./compressed images into ./loose, ./slack, ./tight."""

import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
COLORS = {
    0: ("loose", "#e74c3c"),
    1: ("slack", "#f39c12"),
    2: ("tight", "#2ecc71"),
}


def find_default_weights() -> Path:
    candidates = [
        Path("runs/detect/runs/final/bolt_final/weights/best.pt"),
        Path("runs/final/bolt_final/weights/best.pt"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render YOLO predictions with 3px CSS-style outline.")
    parser.add_argument("--weights", type=Path, default=find_default_weights(), help="Path to best.pt")
    parser.add_argument("--source", type=Path, default=Path("images/compressed"), help="Input images directory")
    parser.add_argument("--output", type=Path, default=Path("images/rendered"), help="Output root directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")

    image_paths = sorted(
        p for p in args.source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        raise SystemExit(f"No images found in {args.source}")

    model = YOLO(str(args.weights))
    results = model.predict(
        source=[str(p) for p in image_paths],
        conf=args.conf,
        imgsz=args.imgsz,
        stream=True,
        verbose=False,
    )

    for img_path, res in zip(image_paths, results):
        rel = img_path.relative_to(args.source)
        out_path = args.output / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            draw = ImageDraw.Draw(im)

            if res.boxes is not None:
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    name, color = COLORS.get(cls_id, (str(cls_id), "#ffffff"))

                    # 3px CSS-style outline (drawn outside the bounding box)
                    draw.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=color, width=3)
                    draw.text((x1 - 3, max(0, y1 - 16)), f"{name} {conf:.2f}", fill=color)

            im.save(out_path, format="JPEG", quality=95)

    print(f"Rendered {len(image_paths)} images to {args.output.resolve()}")


if __name__ == "__main__":
    main()
