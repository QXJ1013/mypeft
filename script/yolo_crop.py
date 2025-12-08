#!/usr/bin/env python3
"""
使用已训练的 YOLO 模型批量裁剪表格/ROI。
默认仅保留指定 class_id（如 0: table），可设置 padding。
"""
from pathlib import Path
import argparse
import cv2
from ultralytics import YOLO


def crop_box(img, box, pad_ratio=0.02):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    pw = pad_ratio * (x2 - x1)
    ph = pad_ratio * (y2 - y1)
    x1 = max(0, int(x1 - pw))
    y1 = max(0, int(y1 - ph))
    x2 = min(w, int(x2 + pw))
    y2 = min(h, int(y2 + ph))
    return img[y1:y2, x1:x2]


def main():
    ap = argparse.ArgumentParser(description="YOLO 模型裁剪 ROI")
    ap.add_argument("--model", required=True, help="已训练好的 YOLO 模型路径")
    ap.add_argument("--images", required=True, type=Path, help="输入图片目录")
    ap.add_argument("--out", required=True, type=Path, help="裁剪输出目录")
    ap.add_argument("--class-ids", default="0", help="保留的类别 id，逗号分隔，默认 0")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--max-det", type=int, default=50)
    ap.add_argument("--pad", type=float, default=0.02, help="裁剪 padding 比例")
    ap.add_argument("--device", default=0)
    args = ap.parse_args()

    class_ids = {int(x) for x in args.class_ids.split(",") if x != ""}
    model = YOLO(args.model)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted([p for p in args.images.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if not imgs:
        print(f"No images found in {args.images}")
        return

    idx = 0
    for img_path in imgs:
        res_list = model.predict(
            source=img_path.as_posix(),
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            imgsz=None,
            device=args.device,
            verbose=False,
        )
        if not res_list:
            continue
        img = cv2.imread(img_path.as_posix())
        for res in res_list:
            boxes = res.boxes
            if boxes is None:
                continue
            for b in boxes:
                cls = int(b.cls[0].item())
                if cls not in class_ids:
                    continue
                xyxy = b.xyxy[0].tolist()
                crop = crop_box(img, xyxy, pad_ratio=args.pad)
                if crop is None or crop.size == 0:
                    continue
                idx += 1
                name = f"{img_path.stem}_c{cls}_{idx:05d}{img_path.suffix}"
                cv2.imwrite((out_dir / name).as_posix(), crop)
    print(f"done, saved crops to {out_dir}")


if __name__ == "__main__":
    main()
