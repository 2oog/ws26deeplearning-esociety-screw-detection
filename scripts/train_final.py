"""Split dataset_all (80/20 train/val) and train final YOLO11n model."""

import argparse
import random
import shutil
from pathlib import Path
from urllib.parse import unquote
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def prepare_split(src_dir: Path, images_root: Path, dst_dir: Path, val_ratio: float, seed: int) -> Path:
    labels_dir = src_dir / "labels"
    label_paths = sorted(p for p in labels_dir.glob("*.txt") if p.is_file())
    if not label_paths:
        raise SystemExit(f"No labels found in {labels_dir}")

    # Index all images in images_root (e.g. ./compressed) by stem
    image_by_stem = {
        p.stem: p
        for p in images_root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }

    pairs: list[tuple[Path, Path]] = []
    skipped_empty = 0
    for lbl_path in label_paths:
        if lbl_path.stat().st_size == 0:
            skipped_empty += 1
            continue
        clean_stem = unquote(lbl_path.stem)
        img_path = image_by_stem.get(clean_stem)
        if img_path is not None:
            pairs.append((img_path, lbl_path))

    if skipped_empty:
        print(f"Skipped {skipped_empty} empty label files")

    if not pairs:
        raise SystemExit(f"No matching images found in {images_root} for labels in {labels_dir}")

    random.Random(seed).shuffle(pairs)
    val_count = max(1, int(len(pairs) * val_ratio))
    splits = {
        "val": pairs[:val_count],
        "train": pairs[val_count:],
    }

    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    for split_name, split_pairs in splits.items():
        (dst_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (dst_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        for img_path, lbl_path in split_pairs:
            shutil.copy2(img_path, dst_dir / "images" / split_name / img_path.name)
            shutil.copy2(lbl_path, dst_dir / "labels" / split_name / f"{img_path.stem}.txt")

    data_yaml = dst_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {dst_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        "  0: loose\n"
        "  1: slack\n"
        "  2: tight\n",
        encoding="utf-8",
    )
    print(f"Prepared split: {len(splits['train'])} train, {len(splits['val'])} val -> {dst_dir}")
    return data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Split dataset_all and train final YOLO model.")
    parser.add_argument("--src", type=Path, default=Path("datasets/all-v2"), help="Exported dataset directory")
    parser.add_argument("--images-root", type=Path, default=Path("images/compressed"), help="Root directory of images")
    parser.add_argument("--dst", type=Path, default=Path("datasets/split"), help="Split dataset directory")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base YOLO model (default: yolo11n.pt)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs (default: 100)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    args = parser.parse_args()

    data_yaml = prepare_split(args.src, args.images_root, args.dst, args.val_ratio, args.seed)
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        project="runs/final",
        name="bolt_final",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
