#!/usr/bin/env python3
"""
将 LabelMe 多边形标注转换为 YOLO 分割标签。
假设每个 JSON 中 shapes 里的 label 字段对应类别名称。
用 --classes 提供逗号分隔的类别列表（顺序为 class_id），默认为单类 0。
"""
from pathlib import Path
import json
import argparse


def load_class_map(class_str: str | None):
    if class_str is None:
        return {None: 0}
    names = [c.strip() for c in class_str.split(",") if c.strip()]
    return {name: idx for idx, name in enumerate(names)}


def convert_one(json_path: Path, out_dir: Path, class_map: dict, default_id: int = 0):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    img_w = data.get("imageWidth")
    img_h = data.get("imageHeight")
    if not img_w or not img_h:
        raise ValueError(f"imageWidth/Height missing in {json_path}")

    lines = []
    for shape in data.get("shapes", []):
        if shape.get("shape_type") not in ("polygon", "linestrip", "rectangle"):
            continue
        label = shape.get("label")
        class_id = class_map.get(label, class_map.get(None, default_id))
        pts = shape.get("points", [])
        if len(pts) < 3:
            continue
        coords = []
        for x, y in pts:
            coords.append(x / img_w)
            coords.append(y / img_h)
        lines.append(str(class_id) + " " + " ".join(f"{v:.6f}" for v in coords))

    if not lines:
        return

    out_path = out_dir / (json_path.stem + ".txt")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Convert LabelMe JSON polygons to YOLO segmentation labels.")
    ap.add_argument("labelme_dir", type=Path, help="LabelMe JSON 目录")
    ap.add_argument("out_dir", type=Path, help="输出 YOLO 标签目录")
    ap.add_argument("--classes", help="逗号分隔的类别名列表，顺序决定 class_id；缺省为单类 0")
    args = ap.parse_args()

    class_map = load_class_map(args.classes)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    jsons = sorted(p for p in args.labelme_dir.glob("*.json"))
    if not jsons:
        print(f"No json found in {args.labelme_dir}")
        return
    for j in jsons:
        convert_one(j, out_dir, class_map)
    print(f"Converted {len(jsons)} json files -> {out_dir}")


if __name__ == "__main__":
    main()
