"""Batch-resize and compress dataset images for annotation."""

import argparse
from pathlib import Path
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def compress_image(
    src_path: Path,
    dst_path: Path,
    short_edge: int,
    long_edge: int,
    quality: int,
) -> tuple[int, int]:
    """Resize an image to fit within (short_edge, long_edge) based on orientation and save as JPEG."""
    with Image.open(src_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")

        target_size = (long_edge, short_edge) if img.width >= img.height else (short_edge, long_edge)
        img.thumbnail(target_size, Image.Resampling.LANCZOS)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst_path, format="JPEG", quality=quality, optimize=True)

    return src_path.stat().st_size, dst_path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resize and compress images while preserving aspect ratio and EXIF orientation."
    )
    parser.add_argument("--input", type=Path, default=Path("images/raw"), help="Input directory (default: images/raw)")
    parser.add_argument("--output", type=Path, default=Path("images/compressed"), help="Output directory (default: images/compressed)")
    parser.add_argument("--short-edge", type=int, default=960, help="Max short edge in pixels (default: 960)")
    parser.add_argument("--long-edge", type=int, default=1280, help="Max long edge in pixels (default: 1280)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality 1-100 (default: 95)")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input directory not found: {args.input}")

    image_paths = [
        p for p in args.input.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not image_paths:
        print(f"No supported images found in {args.input}")
        return

    total_before = 0
    total_after = 0

    for src in image_paths:
        rel = src.relative_to(args.input).with_suffix(".jpg")
        dst = args.output / rel
        before, after = compress_image(src, dst, args.short_edge, args.long_edge, args.quality)
        total_before += before
        total_after += after

    mb_before = total_before / (1024 * 1024)
    mb_after = total_after / (1024 * 1024)
    ratio = (1 - total_after / total_before) * 100 if total_before else 0.0
    print(
        f"Processed {len(image_paths)} images: "
        f"{mb_before:.2f} MB -> {mb_after:.2f} MB ({ratio:.1f}% reduction)"
    )


if __name__ == "__main__":
    main()
