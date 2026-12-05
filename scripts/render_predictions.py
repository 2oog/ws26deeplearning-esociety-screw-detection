"""Render YOLO predictions onto ./images/compressed and ./images/unseen-sample."""

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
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


def compute_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def has_overlaps(boxes_xyxy: list[list[float]], iou_thresh: float = 0.25) -> bool:
    for i in range(len(boxes_xyxy)):
        for j in range(i + 1, len(boxes_xyxy)):
            if compute_iou(boxes_xyxy[i], boxes_xyxy[j]) >= iou_thresh:
                return True
    return False


def render_dir(model: YOLO, source_dir: Path, output_dir: Path, conf: float, imgsz: int) -> int:
    image_paths = sorted(
        p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        return 0

    results = model.predict(
        source=[str(p) for p in image_paths],
        conf=conf,
        agnostic_nms=True,
        imgsz=imgsz,
        stream=True,
        verbose=False,
    )

    label_font = ImageFont.load_default(size=24)
    for img_path, res in zip(image_paths, results):
        rel = img_path.relative_to(source_dir)
        out_path = output_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            draw = ImageDraw.Draw(im)

            boxes_xyxy: list[list[float]] = []
            if res.boxes is not None:
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    box_conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].tolist()
                    boxes_xyxy.append(xyxy)
                    x1, y1, x2, y2 = xyxy
                    name, color = COLORS.get(cls_id, (str(cls_id), "#ffffff"))

                    # 3px CSS-style outline (drawn outside the bounding box)
                    draw.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=color, width=3)
                    label = f"{name} {box_conf:.2f}"
                    text_y = max(0, y1 - 32)
                    bbox = draw.textbbox((x1 - 3, text_y), label, font=label_font)
                    draw.rectangle([bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2], fill=color)
                    draw.text((x1 - 3, text_y), label, fill="#ffffff", font=label_font)

            if has_overlaps(boxes_xyxy):
                banner_h = max(24, int(im.height * 0.05))
                draw.rectangle([0, 0, im.width, banner_h], fill="#ff0000")
                font = ImageFont.load_default(size=int(banner_h * 0.65))
                draw.text((im.width / 2, banner_h / 2), "OVERLAPS", fill="#ffffff", anchor="mm", font=font)

            im.save(out_path, format="JPEG", quality=95)

    return len(image_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render YOLO predictions with 3px CSS-style outline.")
    parser.add_argument("--weights", type=Path, default=find_default_weights(), help="Path to best.pt")
    parser.add_argument("--source", type=Path, default=Path("images/compressed"), help="Input images directory")
    parser.add_argument("--output", type=Path, default=Path("images/rendered"), help="Output root directory")
    parser.add_argument("--sample-source", type=Path, default=Path("images/unseen-sample"), help="Extra unseen sample directory")
    parser.add_argument("--sample-output", type=Path, default=Path("images/rendered-sample"), help="Output directory for unseen samples")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold (default: 0.50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640)")
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(f"Weights not found: {args.weights}")

    model = YOLO(str(args.weights))
    count = render_dir(model, args.source, args.output, args.conf, args.imgsz)
    print(f"Rendered {count} images to {args.output.resolve()}")

    if args.sample_source.exists():
        sample_count = render_dir(model, args.sample_source, args.sample_output, args.conf, args.imgsz)
        if sample_count:
            print(f"Rendered {sample_count} sample images to {args.sample_output.resolve()}")


if __name__ == "__main__":
    main()
