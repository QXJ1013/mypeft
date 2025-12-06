from pathlib import Path
import argparse
import cv2
import numpy as np


def clean_mask(mask: np.ndarray, min_area_ratio: float, blur_ksize: int) -> np.ndarray:
    # 过滤掉小噪点并轻微平滑，保证伪掩码轮廓更稳
    h, w = mask.shape[:2]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    min_area = max(1, int(min_area_ratio * h * w))
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = 255

    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    if blur_ksize:
        k = blur_ksize if blur_ksize % 2 else blur_ksize + 1
        if k > 1:
            cleaned = cv2.medianBlur(cleaned, k)
    return cleaned


def mask_to_polygon(mask: np.ndarray, epsilon_ratio: float = 0.002):
    # 找最大轮廓
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)

    peri = cv2.arcLength(c, True)
    eps = epsilon_ratio * peri
    approx = cv2.approxPolyDP(c, eps, True)  # 多边形近似
    pts = approx.reshape(-1, 2)

    # 保证点数至少 4（太少就回退到原轮廓稀疏采样）
    if len(pts) < 4:
        pts = c.reshape(-1, 2)[::max(1, len(c) // 50)]
    return pts


def main(mask_dir: Path, img_dir: Path, out_label_dir: Path, class_id: int, epsilon_ratio: float, min_area_ratio: float, blur_ksize: int):
    mask_dir = Path(mask_dir)
    img_dir = Path(img_dir)
    out_label_dir = Path(out_label_dir)
    out_label_dir.mkdir(parents=True, exist_ok=True)

    for m in sorted(mask_dir.glob("*.png")):
        img_path = img_dir / (m.stem + ".png")
        if not img_path.exists():
            continue

        img = cv2.imread(img_path.as_posix())
        h, w = img.shape[:2]

        mask = cv2.imread(m.as_posix(), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8) * 255
        mask = clean_mask(mask, min_area_ratio, blur_ksize)

        pts = mask_to_polygon(mask, epsilon_ratio)
        if pts is None:
            continue

        # 归一化
        pts_norm = []
        for (x, y) in pts:
            pts_norm.append(x / w)
            pts_norm.append(y / h)

        # YOLO seg: class + polygon coords
        label_line = str(class_id) + " " + " ".join(f"{v:.6f}" for v in pts_norm)
        (out_label_dir / (m.stem + ".txt")).write_text(label_line + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将伪掩码转成 YOLO 分割标签，并轻度清洗噪声。")
    parser.add_argument("mask_dir", type=Path)
    parser.add_argument("img_dir", type=Path)
    parser.add_argument("out_label_dir", type=Path)
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--epsilon-ratio", type=float, default=0.002, help="多边形近似松弛系数，越大越平滑")
    parser.add_argument("--min-area-ratio", type=float, default=0.0005, help="过滤噪点的最小面积占比")
    parser.add_argument("--blur-ksize", type=int, default=3, help="中值滤波核尺寸，偶数会自动+1")
    args = parser.parse_args()

    main(
        args.mask_dir,
        args.img_dir,
        args.out_label_dir,
        class_id=args.class_id,
        epsilon_ratio=args.epsilon_ratio,
        min_area_ratio=args.min_area_ratio,
        blur_ksize=args.blur_ksize,
    )
