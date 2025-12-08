#!/usr/bin/env python3
"""
调用多模态接口提取结构化 JSON。
默认 POST 文件到 10.211.1.43，需设置 MMV_TOKEN 环境变量或使用 --token。
"""
from pathlib import Path
import argparse
import os
import json
import requests


def main():
    ap = argparse.ArgumentParser(description="多模态接口批量提取 JSON")
    ap.add_argument("--images", required=True, type=Path, help="输入图片目录（裁剪后）")
    ap.add_argument("--out", required=True, type=Path, help="JSON 输出目录")
    ap.add_argument("--url", default="http://10.211.1.43/api/mmv/extract", help="多模态接口地址")
    ap.add_argument("--prompt", default="请解析表格并输出结构化JSON", help="发送给模型的提示")
    ap.add_argument("--token", help="鉴权 token，若不指定则读取环境变量 MMV_TOKEN")
    args = ap.parse_args()

    token = args.token or os.getenv("MMV_TOKEN")
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted([p for p in args.images.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if not imgs:
        print(f"No images in {args.images}")
        return

    for img in imgs:
        files = {"file": open(img, "rb")}
        data = {"prompt": args.prompt}
        try:
            resp = requests.post(args.url, headers=headers, files=files, data=data, timeout=120)
            resp.raise_for_status()
            content = resp.json()
        except Exception as e:
            content = {"error": str(e)}
        out_path = out_dir / f"{img.stem}.json"
        out_path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
        files["file"].close()
    print(f"saved JSON to {out_dir}")


if __name__ == "__main__":
    main()
