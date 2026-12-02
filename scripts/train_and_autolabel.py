"""Train a seed YOLO model on dataset_seed and auto-label compressed images."""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a seed YOLO model and auto-label remaining images."
    )
    parser.add_argument("--data", type=Path, default=Path("datasets/seed/data.yaml"), help="Path to data.yaml")
    parser.add_argument("--source", type=Path, default=Path("images/compressed"), help="Directory of images to auto-label")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base YOLO model (default: yolo11n.pt)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for auto-labeling")
    parser.add_argument("--weights", type=Path, default=None, help="Skip training and use existing weights (.pt)")
    args = parser.parse_args()

    if args.weights:
        best_weights = args.weights
    else:
        # 1. Train seed model
        model = YOLO(args.model)
        results = model.train(
            data=str(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            project="runs/seed",
            name="bolt_seed",
            exist_ok=True,
        )
        best_weights = Path(results.save_dir) / "weights" / "best.pt"
        print(f"\nSeed model saved to: {best_weights}")

    # 2. Auto-label compressed images (recursively)
    image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    sources = [str(p) for p in args.source.rglob("*") if p.is_file() and p.suffix.lower() in image_exts]
    if not sources:
        raise SystemExit(f"No images found in {args.source}")

    best_model = YOLO(str(best_weights))
    best_model.predict(
        source=sources,
        imgsz=args.imgsz,
        conf=args.conf,
        save_txt=True,
        save_conf=False,
        project="runs/autolabel",
        name="compressed_draft",
        exist_ok=True,
    )
    print("\nAuto-labeled .txt files saved to: runs/autolabel/compressed_draft/labels")


if __name__ == "__main__":
    main()
