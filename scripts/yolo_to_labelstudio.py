"""Convert YOLO draft labels + compressed images into a Label Studio import JSON."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote
from PIL import Image

CLASSES = ["loose", "slack", "tight"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Label Studio JSON from YOLO predictions.")
    parser.add_argument("--images", type=Path, default=Path("images/compressed"), help="Images directory")
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("runs/detect/runs/autolabel/compressed_draft/labels"),
        help="YOLO labels directory",
    )
    parser.add_argument("--output", type=Path, default=Path("ls_import.json"), help="Output JSON file")
    args = parser.parse_args()

    image_paths = sorted(
        p for p in args.images.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        raise SystemExit(f"No images found in {args.images}")

    tasks = []
    matched_labels = 0

    for img_path in image_paths:
        rel_posix = img_path.relative_to(args.images).as_posix()
        with Image.open(img_path) as im:
            orig_w, orig_h = im.size

        label_file = args.labels / f"{img_path.stem}.txt"
        results = []

        if label_file.exists():
            matched_labels += 1
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:5])
                results.append(
                    {
                        "from_name": "label",
                        "to_name": "image",
                        "type": "rectanglelabels",
                        "original_width": orig_w,
                        "original_height": orig_h,
                        "value": {
                            "x": (xc - w / 2) * 100,
                            "y": (yc - h / 2) * 100,
                            "width": w * 100,
                            "height": h * 100,
                            "rotation": 0,
                            "rectanglelabels": [CLASSES[cls_id]],
                        },
                    }
                )

        tasks.append(
            {
                "data": {"image": f"http://localhost:8081/{quote(rel_posix)}"},
                "predictions": [{"result": results}] if results else [],
            }
        )

    args.output.write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    print(f"Wrote {len(tasks)} tasks ({matched_labels} with draft labels) to {args.output}")


if __name__ == "__main__":
    main()
