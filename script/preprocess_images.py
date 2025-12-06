#!/usr/bin/env python3
from pathlib import Path
import argparse
import cv2


def mild_enhance(img_bgr: "cv2.Mat") -> "cv2.Mat":
    """
    提升噪声较多图片的可读性：轻量去噪 + LAB 亮度自适应 + 轻微锐化。
    参数刻意设置得保守，避免过度拉伸导致伪掩码失真。
    """
    denoised = cv2.fastNlMeansDenoisingColored(img_bgr, None, 3, 3, 7, 21)

    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(l)
    lab = cv2.merge((l, a, b))
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    blur = cv2.GaussianBlur(enhanced, (0, 0), 0.8)
    sharpened = cv2.addWeighted(enhanced, 1.1, blur, -0.1, 0)
    return sharpened


def strong_enhance(img_bgr: "cv2.Mat") -> "cv2.Mat":
    """
    更强的线条增强，保持颜色：LAB 亮度 CLAHE + 顶帽提线 + 轻锐化。
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    tophat = cv2.morphologyEx(l_eq, cv2.MORPH_TOPHAT, kernel)
    l_enh = cv2.add(l_eq, tophat)

    l_enh = cv2.bilateralFilter(l_enh, d=5, sigmaColor=40, sigmaSpace=40)
    lab_enh = cv2.merge((l_enh, a, b))
    bgr = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2BGR)

    blur = cv2.GaussianBlur(bgr, (0, 0), 1.0)
    sharp = cv2.addWeighted(bgr, 1.15, blur, -0.15, 0)
    return sharp


def main(in_dir: Path, out_dir: Path, skip_existing: bool, exts: set[str], mode: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    images = [p for p in sorted(in_dir.rglob("*")) if p.suffix.lower().lstrip(".") in exts]
    if not images:
        print(f"No images found under {in_dir}")
        return

    for p in images:
        rel = p.relative_to(in_dir)
        out_path = out_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if skip_existing and out_path.exists():
            continue

        img = cv2.imread(p.as_posix())
        if img is None:
            print(f"skip (unreadable): {p}")
            continue

        if mode == "strong":
            enhanced = strong_enhance(img)
        else:
            enhanced = mild_enhance(img)
        cv2.imwrite(out_path.as_posix(), enhanced)

    print(f"Enhanced {len(images)} images -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="轻度增强模糊/低对比度图片，适配 YOLO 分割伪掩码生成。")
    parser.add_argument("input_dir", type=Path, help="原始图片目录")
    parser.add_argument("output_dir", type=Path, help="增强后输出目录")
    parser.add_argument("--skip-existing", action="store_true", help="已存在的输出文件跳过")
    parser.add_argument(
        "--exts",
        default="png,jpg,jpeg",
        help="逗号分隔的扩展名，默认 png,jpg,jpeg",
    )
    parser.add_argument("--mode", choices=["mild", "strong"], default="mild", help="增强强度：mild(默认) 或 strong")
    args = parser.parse_args()
    main(args.input_dir, args.output_dir, args.skip_existing, {e.lower() for e in args.exts.split(",")}, args.mode)
