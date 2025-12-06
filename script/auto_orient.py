#!/usr/bin/env python3
"""
简单自动纠偏：用 Canny+Hough 检测长直线角度，旋转到最近的 0/90/180/270。
适合 PDF 渲染后的工程图纸，输出到指定目录。
"""
from pathlib import Path
import argparse
import cv2
import numpy as np
import math


def dominant_angle(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 180)
    if lines is None:
        return 0
    angles = []
    for rho, theta in lines[:, 0]:
        ang = theta * 180 / np.pi
        ang = (ang + 360) % 180  # 0-180
        angles.append(ang)
    if not angles:
        return 0
    median = np.median(angles)
    # 将角度映射到 -90~90，再对齐 0/90
    if median > 90:
        median -= 180
    return median


def rotate_image(img, angle):
    h, w = img.shape[:2]
    center = (w / 2, h / 2)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(m[0, 0])
    sin = abs(m[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    m[0, 2] += (new_w / 2) - center[0]
    m[1, 2] += (new_h / 2) - center[1]
    return cv2.warpAffine(img, m, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def main():
    ap = argparse.ArgumentParser(description="自动纠偏旋转到最近的 0/90/180/270")
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = [p for p in sorted(args.input_dir.glob("*")) if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if not imgs:
        print(f"No images in {args.input_dir}")
        return

    for p in imgs:
        out_path = out_dir / p.name
        if args.skip_existing and out_path.exists():
            continue
        img = cv2.imread(p.as_posix())
        if img is None:
            continue
        ang = dominant_angle(img)
        # 对齐到最近的 0/90/180/270
        snap = min([0, 90, -90, 180], key=lambda x: abs(ang - x))
        rotated = rotate_image(img, snap)
        cv2.imwrite(out_path.as_posix(), rotated)
    print(f"Oriented {len(imgs)} images -> {out_dir}")


if __name__ == "__main__":
    main()
