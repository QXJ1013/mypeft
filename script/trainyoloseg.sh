#!/usr/bin/env bash
set -euo pipefail

# 批量运行多个模型/种子，轻量增强，避免过度预处理导致伪掩码失真
DATA_CONFIG=${DATA_CONFIG:-data/datatrain.yaml}
IMGSZ=${IMGSZ:-1280}
EPOCHS=${EPOCHS:-80}
BATCH=${BATCH:-8}
DEVICE=${DEVICE:-0}
PATIENCE=${PATIENCE:-20}
FREEZE=${FREEZE:-0}
RUN_PREFIX=${RUN_PREFIX:-seg}
MODELS=${MODELS:-"yolo11s-seg.pt yolo11m-seg.pt"}
SEEDS=${SEEDS:-"0 11"}

for model in $MODELS; do
  for seed in $SEEDS; do
    run_name="${RUN_PREFIX}-$(basename "${model%.*}")-s${seed}"
    echo ">>> training ${run_name} ..."
    yolo task=segment mode=train \
      model="$model" \
      data="$DATA_CONFIG" \
      imgsz="$IMGSZ" \
      epochs="$EPOCHS" \
      batch="$BATCH" \
      workers=8 \
      device="$DEVICE" \
      seed="$seed" \
      patience="$PATIENCE" \
      freeze="$FREEZE" \
      cache=ram \
      optimizer=AdamW \
      lr0=0.003 \
      lrf=0.012 \
      weight_decay=0.0005 \
      cos_lr=True \
      mixup=0.0 \
      mosaic=0.5 \
      degrees=3 translate=0.05 scale=0.12 shear=1.0 perspective=0.0 \
      hsv_h=0.012 hsv_s=0.35 hsv_v=0.35 \
      close_mosaic=10 \
      save_period=5 \
      name="$run_name"
  done
done
