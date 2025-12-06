from pathlib import Path
import cv2
import numpy as np
import sys

def auto_table_mask(img_bgr):
    # 1) 灰度+二值化（表格线更突出）
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)

    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
        31, 5
    )

    h, w = bw.shape[:2]

    # 2) 提取水平线/垂直线（核大小跟图像尺寸挂钩）
    hor_k = max(20, w // 60)
    ver_k = max(20, h // 60)

    horizontal = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hor_k, 1)))
    vertical   = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, ver_k)))

    grid = cv2.bitwise_or(horizontal, vertical)

    # 3) 膨胀让网格连成块
    grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (9,9)), iterations=2)

    # 4) 找候选区域
    cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    # 选择“面积大 + 形状像表格”的候选
    best = None
    best_score = -1
    for c in cnts:
        x,y,ww,hh = cv2.boundingRect(c)
        area = ww*hh
        if area < 0.001*w*h:  # 太小的不要
            continue
        aspect = ww / max(1,hh)
        # 表格一般不是极端细长；你也可以按你们标题栏形状调这个
        aspect_penalty = 0 if (0.2 < aspect < 5.0) else 0.5
        score = area * (1.0 - aspect_penalty)
        if score > best_score:
            best_score = score
            best = (x,y,ww,hh)

    if best is None:
        return None

    x,y,ww,hh = best

    # 5) 输出 mask：先用矩形区域作为初始mask，再用 grid 做细化（可选）
    mask = np.zeros((h,w), dtype=np.uint8)
    pad = int(0.01 * max(w,h))  # 边缘留一点余量更稳
    x0 = max(0, x-pad); y0 = max(0, y-pad)
    x1 = min(w, x+ww+pad); y1 = min(h, y+hh+pad)
    mask[y0:y1, x0:x1] = 255
    return mask

def main(img_dir, out_mask_dir, preview_dir=None):
    img_dir = Path(img_dir)
    out_mask_dir = Path(out_mask_dir)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    if preview_dir:
        preview_dir = Path(preview_dir)
        preview_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(img_dir.glob("*.png")):
        img = cv2.imread(p.as_posix())
        mask = auto_table_mask(img)
        if mask is None:
            continue

        out = out_mask_dir / (p.stem + ".png")
        cv2.imwrite(out.as_posix(), mask)

        if preview_dir:
            overlay = img.copy()
            overlay[mask>0] = (overlay[mask>0]*0.5).astype(np.uint8)
            cv2.imwrite((preview_dir/(p.stem+"_overlay.png")).as_posix(), overlay)

if __name__ == "__main__":
    img_dir = sys.argv[1]
    out_mask_dir = sys.argv[2]
    preview_dir = sys.argv[3] if len(sys.argv) > 3 else None
    main(img_dir, out_mask_dir, preview_dir)
