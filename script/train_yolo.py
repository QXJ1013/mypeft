#!/usr/bin/env python3
"""
简化版训练脚本，使用 ultralytics YOLO 分割。
假设 data/datatrain.yaml 指向 train/val 图像/标签目录。
"""
from ultralytics import YOLO
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/datatrain.yaml")
    ap.add_argument("--model", default="yolo11m-seg.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        patience=50,
        optimizer="AdamW",
        lr0=0.003,
        lrf=0.012,
        weight_decay=0.0005,
        cos_lr=True,
        mixup=0.0,
        mosaic=0.4,
        degrees=3,
        translate=0.05,
        scale=0.12,
        shear=1.0,
        perspective=0.0,
        hsv_h=0.012,
        hsv_s=0.35,
        hsv_v=0.35,
        close_mosaic=10,
        save_period=5,
        name="seg-final",
    )


if __name__ == "__main__":
    main()
