#!/usr/bin/env python3
"""
离线轻量增广：针对 YOLO 分割标签（多边形），对图片+标签同步增广。
支持旋转、平移缩放、亮度/对比度调整、轻微噪声。默认每张生成 N=2 份。
"""
from pathlib import Path
import argparse
import cv2
import json
import random
import albumentations as A


def load_label(path: Path):
    lines = path.read_text().strip().splitlines()
    polys = []
    for ln in lines:
        parts = ln.strip().split()
        if len(parts) < 7:
            continue
        cls = int(parts[0])
        coords = [float(x) for x in parts[1:]]
        poly = list(zip(coords[0::2], coords[1::2]))
        polys.append((cls, poly))
    return polys


def save_label(polys, out_path: Path):
    lines = []
    for cls, poly in polys:
        flat = []
        for x, y in poly:
            flat.append(f"{x:.6f}")
            flat.append(f"{y:.6f}")
        lines.append(str(cls) + " " + " ".join(flat))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="离线轻量增广 YOLO 分割数据")
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--out-images", required=True, type=Path)
    ap.add_argument("--out-labels", required=True, type=Path)
    ap.add_argument("--num", type=int, default=2, help="每张生成份数")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    img_dir = args.images
    lbl_dir = args.labels
    out_i = args.out_images
    out_l = args.out_labels
    out_i.mkdir(parents=True, exist_ok=True)
    out_l.mkdir(parents=True, exist_ok=True)

    tfm = A.Compose(
        [
            A.Affine(scale=(0.9, 1.1), translate_percent=(0.0, 0.02), rotate=(-2, 2), shear=(-1, 1), p=0.8),
            A.RandomBrightnessContrast(brightness_limit=0.08, contrast_limit=0.08, p=0.6),
            A.GaussNoise(var_limit=(5.0, 20.0), p=0.3),
        ],
        bbox_params=None,
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )

    imgs = sorted(p for p in img_dir.glob("*.png")) + sorted(p for p in img_dir.glob("*.jpg"))
    if not imgs:
        print(f"No images in {img_dir}")
        return

    for img_path in imgs:
        label_path = lbl_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            continue
        polys = load_label(label_path)
        img = cv2.imread(img_path.as_posix())
        h, w = img.shape[:2]

        keypoints = []
        kpt_meta = []
        for cls, poly in polys:
            kpt_meta.append(cls)
            for (x, y) in poly:
                keypoints.append((x * w, y * h))

        for idx in range(args.num):
            aug = tfm(image=img, keypoints=keypoints)
            aug_img = aug["image"]
            aug_kpts = aug["keypoints"]

            # 还原到多边形
            rebuilt = []
            ptr = 0
            for cls, poly in polys:
                count = len(poly)
                pts = aug_kpts[ptr : ptr + count]
                ptr += count
                pts_norm = []
                for (x, y) in pts:
                    x = min(max(x / aug_img.shape[1], 0.0), 1.0)
                    y = min(max(y / aug_img.shape[0], 0.0), 1.0)
                    pts_norm.append((x, y))
                rebuilt.append((cls, pts_norm))

            suffix = f"_aug{idx+1}"
            cv2.imwrite((out_i / f"{img_path.stem}{suffix}{img_path.suffix}").as_posix(), aug_img)
            save_label(rebuilt, out_l / f"{img_path.stem}{suffix}.txt")

    print(f"Augmented {len(imgs)} images -> {out_i}")


if __name__ == "__main__":
    main()
