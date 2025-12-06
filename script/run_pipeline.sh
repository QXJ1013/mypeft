#!/usr/bin/env bash
set -euo pipefail

# 一键批处理：输入原始图片或 PDF 根目录，输出到 data/ 下的 images/masks/labels 以及划分好的 train/val
# 可选再调用 trainyoloseg.sh 开跑。
RAW_DIR=${1:-}
if [[ -z "$RAW_DIR" ]]; then
  echo "用法: bash script/run_pipeline.sh <原始图片或PDF目录> [mask_dir]"
  echo "mask_dir 可选：如果已有掩码目录则跳过自动生成"
  echo "可选环境变量: RAW_IS_PDF=1 启用 PDF 转图；PDF_DPI=300；PDF_FLATTEN=1 平铺输出"
  echo "              COARSE_BOX=... （比例或 COARSE_PIXEL=1 的像素）先做硬裁；"
  echo "              AUTO_CROP=1 自适应裁剪，AUTO_MIN_AREA=0.005，AUTO_MARGIN=0.03；CROP_BOX='0.4,0.5,1,1' 回退/固定裁剪；CROP_PIXEL=1 像素坐标"
  echo "              KEEP_FULL_STAGE2=1 自适应裁剪后保留全图、框外置白"
  echo "              PREPROCESS_MODE=mild|strong（默认 mild）"
  echo "              CLEAN=1 跑前清空输出；阶段目录: stage1_pdf -> stage1_coarse -> stage2_crop -> stage3_preproc"
  echo "              输出直接用于手工标注/训练（无伪掩码流程）"
  exit 1
fi

RAW_DIR=$(cd "$RAW_DIR" && pwd)
CUSTOM_MASK_DIR=${2:-}

OUT_ROOT=${OUT_ROOT:-data}
STAGE1_PDF=${STAGE1_PDF:-$OUT_ROOT/stage1_pdf}
STAGE1_COARSE=${STAGE1_COARSE:-$OUT_ROOT/stage1_coarse}
STAGE2_CROP=${STAGE2_CROP:-$OUT_ROOT/stage2_crop}
STAGE3_PREP=${STAGE3_PREP:-$OUT_ROOT/stage3_preproc}

if [[ "${CLEAN:-0}" == "1" ]]; then
  echo ">>> 清理历史输出目录"
  rm -rf "$STAGE1_PDF" "$STAGE1_COARSE" "$STAGE2_CROP" "$STAGE3_PREP" \
    "$OUT_ROOT/images_train" "$OUT_ROOT/images_val" "$OUT_ROOT/labels_train" "$OUT_ROOT/labels_val"
fi

mkdir -p "$STAGE3_PREP"

SRC_DIR="$RAW_DIR"
if [[ "${RAW_IS_PDF:-0}" == "1" ]]; then
  echo ">>> Step0: PDF 转图片 (dpi=${PDF_DPI:-300}, flatten=${PDF_FLATTEN:-0}) $RAW_DIR -> $STAGE1_PDF"
  python pdf.py "$RAW_DIR" "$STAGE1_PDF" --dpi "${PDF_DPI:-300}" ${PDF_FLATTEN:+--flatten}
  SRC_DIR="$STAGE1_PDF"
fi

if [[ -n "${COARSE_BOX:-}" ]]; then
  echo ">>> Step1: 硬性粗裁剪 (COARSE_BOX=${COARSE_BOX}, pixel=${COARSE_PIXEL:-0}) $SRC_DIR -> $STAGE1_COARSE"
  python script/crop_images.py "$SRC_DIR" "$STAGE1_COARSE" \
    --crop "$COARSE_BOX" ${COARSE_PIXEL:+--pixel} --skip-existing
  SRC_DIR="$STAGE1_COARSE"
fi

if [[ "${AUTO_CROP:-0}" == "1" || -n "${CROP_BOX:-}" ]]; then
  echo ">>> Step2: 自适应/回退裁剪 (auto=${AUTO_CROP:-0}, CROP_BOX=${CROP_BOX:-none}, pixel=${CROP_PIXEL:-0}) $SRC_DIR -> $STAGE2_CROP"
  python script/crop_images.py "$SRC_DIR" "$STAGE2_CROP" \
    ${AUTO_CROP:+--auto} \
    --min-area-ratio "${AUTO_MIN_AREA:-0.005}" \
    --margin "${AUTO_MARGIN:-0.03}" \
    ${CROP_BOX:+--crop "$CROP_BOX"} \
    ${CROP_PIXEL:+--pixel} \
    ${KEEP_FULL_STAGE2:+--keep-full} \
    --skip-existing
  SRC_DIR="$STAGE2_CROP"
fi

echo ">>> Step3: 预处理 (mode=${PREPROCESS_MODE:-mild}) $SRC_DIR -> $STAGE3_PREP"
python script/preprocess_images.py "$SRC_DIR" "$STAGE3_PREP" --skip-existing --mode "${PREPROCESS_MODE:-mild}"

FINAL_IMG="$STAGE3_PREP"
echo ">>> 完成预处理输出: $FINAL_IMG （用于手工标注/训练）"
