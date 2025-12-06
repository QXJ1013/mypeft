#!/usr/bin/env python3
from pathlib import Path
import argparse
import cv2
import numpy as np


def parse_crop(box: str, pixel: bool):
    parts = box.split(",")
    if len(parts) != 4:
        raise ValueError("crop 参数需为 x0,y0,x1,y1")
    vals = [float(p) for p in parts]
    if pixel:
        return vals
    if not all(0.0 <= v <= 1.0 for v in vals):
        raise ValueError("比例模式下 x/y 需在 0~1 之间")
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError("x1,y1 必须大于 x0,y0")
    return vals


def detect_content_box(img, min_area_ratio=0.01, margin=0.02):
    """
    自动找非空白区域的外接框，弱化最外层边框的干扰，并偏向右下内容。
    返回像素坐标 (x0,y0,x1,y1) 或 None。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # 提取红章：红通道显著高于其他通道的区域
    b, g, r = cv2.split(img)
    red_dom = (r.astype(np.int16) - np.maximum(b, g).astype(np.int16)) > 20
    red_dom &= r > 120
    mask_red = np.zeros_like(gray)
    mask_red[red_dom] = 255

    high_thr = max(160, int(np.percentile(blur, 85)))
    _, mask_high = cv2.threshold(blur, high_thr, 255, cv2.THRESH_BINARY_INV)
    mask_adapt = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 7
    )
    mask = cv2.bitwise_or(mask_high, mask_adapt)
    mask = cv2.bitwise_or(mask, mask_red)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    H, W = img.shape[:2]
    border = max(4, int(0.003 * max(W, H)))
    mask[:border, :] = 0
    mask[-border:, :] = 0
    mask[:, :border] = 0
    mask[:, -border:] = 0

    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    best_score = -1
    area_floor = max(1, int(min_area_ratio * W * H))
    for i in range(1, num):
        x, y, w, h, area = (
            stats[i, cv2.CC_STAT_LEFT],
            stats[i, cv2.CC_STAT_TOP],
            stats[i, cv2.CC_STAT_WIDTH],
            stats[i, cv2.CC_STAT_HEIGHT],
            stats[i, cv2.CC_STAT_AREA],
        )
        if area < area_floor:
            continue

        if w > 0.98 * W and h > 0.98 * H:
            continue  # 整页边框

        edge_touch = (
            x <= border or y <= border or (x + w) >= (W - border) or (y + h) >= (H - border)
        )
        if edge_touch and (w * h) > 0.85 * W * H:
            continue  # 贴边且过大，判定为边框

        # 计算红章/标题栏信号占比，作为强加权线索
        red_area = int(cv2.countNonZero(mask_red[y:y+h, x:x+w]))
        red_ratio = red_area / max(1, w * h)

        # 偏向右下内容：右下角越靠近，分数越高；红章越多加权越高
        score = area * (1.0 + 0.4 * ((x + w) / W) + 0.4 * ((y + h) / H)) + red_area * (5.0 + 10.0 * red_ratio)
        if score > best_score:
            best_score = score
            best = (x, y, w, h)

    if best is None:
        coords = cv2.findNonZero(mask)
        if coords is None:
            return None
        x, y, w, h = cv2.boundingRect(coords)
    else:
        x, y, w, h = best

    pad = int(margin * max(W, H))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(W, x + w + pad)
    y1 = min(H, y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def crop_image(img, box, pixel: bool):
    h, w = img.shape[:2]
    if pixel:
        x0, y0, x1, y1 = [int(v) for v in box]
    else:
        x0 = int(box[0] * w)
        y0 = int(box[1] * h)
        x1 = int(box[2] * w)
        y1 = int(box[3] * h)
    x0 = max(0, min(w - 1, x0))
    x1 = max(1, min(w, x1))
    y0 = max(0, min(h - 1, y0))
    y1 = max(1, min(h, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return img[y0:y1, x0:x1]


def apply_keep_full(img, box, pixel: bool):
    """保留整图，仅保留框内内容，框外置白。"""
    h, w = img.shape[:2]
    if pixel:
        x0, y0, x1, y1 = [int(v) for v in box]
    else:
        x0 = int(box[0] * w)
        y0 = int(box[1] * h)
        x1 = int(box[2] * w)
        y1 = int(box[3] * h)
    x0 = max(0, min(w, x0))
    x1 = max(0, min(w, x1))
    y0 = max(0, min(h, y0))
    y1 = max(0, min(h, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    out = np.ones_like(img) * 255
    out[y0:y1, x0:x1] = img[y0:y1, x0:x1]
    return out


def main(input_dir: Path, output_dir: Path, auto: bool, crop_box, pixel: bool, min_area_ratio: float, margin: float, skip_existing: bool, exts: set[str], keep_full: bool):
    output_dir.mkdir(parents=True, exist_ok=True)

    def resolve_box(img):
        if auto:
            box_px = detect_content_box(img, min_area_ratio, margin)
            if box_px is not None:
                return box_px, True
        if crop_box is not None:
            return crop_box, pixel
        return None, False

    images = [p for p in sorted(input_dir.rglob("*")) if p.suffix.lower().lstrip(".") in exts]
    if not images:
        print(f"No images found under {input_dir}")
        return

    for p in images:
        rel = p.relative_to(input_dir)
        out_path = output_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if skip_existing and out_path.exists():
            continue

        img = cv2.imread(p.as_posix())
        if img is None:
            print(f"skip (unreadable): {p}")
            continue

        box, is_pixel = resolve_box(img)
        if box is None:
            print(f"skip (no crop box): {p}")
            continue

        if keep_full:
            processed = apply_keep_full(img, box, is_pixel)
        else:
            processed = crop_image(img, box, is_pixel)
        if processed is None:
            print(f"skip (invalid crop): {p}")
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out_path.as_posix(), processed)

    print(f"Cropped {len(images)} images -> {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="对目录下图片进行统一裁剪，支持比例或像素坐标。")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--crop", help="裁剪框 x0,y0,x1,y1；默认比例 0~1")
    parser.add_argument("--pixel", action="store_true", help="使用像素坐标而非比例")
    parser.add_argument("--auto", action="store_true", help="自动检测内容区域裁剪，若失败可回退到 --crop")
    parser.add_argument("--min-area-ratio", type=float, default=0.01, help="自动裁剪最小内容面积占比，避免误裁空白")
    parser.add_argument("--margin", type=float, default=0.02, help="自动裁剪外扩比例")
    parser.add_argument("--keep-full", action="store_true", help="保留整图，仅框内内容；框外置白")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--exts", default="png,jpg,jpeg", help="逗号分隔扩展名")
    args = parser.parse_args()

    if not args.auto and args.crop is None:
        parser.error("需指定 --auto 或 --crop")

    fallback_box = parse_crop(args.crop, args.pixel) if args.crop else None
    exts = {e.lower() for e in args.exts.split(",")}
    main(Path(args.input_dir), Path(args.output_dir), args.auto, fallback_box, args.pixel, args.min_area_ratio, args.margin, args.skip_existing, exts, args.keep_full)
