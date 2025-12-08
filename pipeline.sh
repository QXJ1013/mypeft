#!/usr/bin/env bash
set -euo pipefail

# 简易端到端：已渲染好的图片 -> YOLO 裁剪 -> 调多模态提取 JSON

IMAGES=${IMAGES:-output_pics_flat}
CROPS=${CROPS:-data/crops}
JSON_OUT=${JSON_OUT:-data/json}
YOLO_MODEL=${YOLO_MODEL:-best.pt}  # 请替换为已拷贝的模型文件名

if [[ ! -f "$YOLO_MODEL" ]]; then
  echo "未找到模型: $YOLO_MODEL，请设置 YOLO_MODEL 路径"
  exit 1
fi

echo ">>> YOLO 裁剪"
python script/yolo_crop.py --model "$YOLO_MODEL" --images "$IMAGES" --out "$CROPS" --class-ids 0 --conf 0.25 --iou 0.5 --pad 0.02 --device 0

echo ">>> 多模态提取 JSON (10.211.1.43)"
python script/mmv_extract.py --images "$CROPS" --out "$JSON_OUT"

echo "完成。裁剪在 $CROPS，JSON 在 $JSON_OUT"
