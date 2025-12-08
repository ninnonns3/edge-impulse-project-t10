#!/bin/bash
# run_inference.sh - 執行單張圖片推論
set -e

# 顏色設定
RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

log_info() {
  echo -e "${GREEN}[INFO]${NC} $1"
}

log_error() {
  echo -e "${RED}[ERROR]${NC} $1" >&2
}

# ────────────────────────────────────────
# 主程式
main() {

  local MODEL_PATH="models/pd_v1.eim"
  local SCRIPT_PATH="scripts/run_2.py"

  if [ $# -eq 0 ]; then
    log_error "使用方式: $0 <圖片檔案路徑>"
    exit 1
  fi

  local IMAGE_PATH="$1"

  # 模型是否存在？
  if [ ! -f "$MODEL_PATH" ]; then
    log_error "找不到模型：$MODEL_PATH"
    exit 1
  fi

  # 圖片是否存在？
  if [ ! -f "$IMAGE_PATH" ]; then
    log_error "找不到圖片：$IMAGE_PATH"
    exit 1
  fi

  # 建立 results/時間戳記 資料夾
  TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
  OUTPUT_DIR="results/${TIMESTAMP}"
  mkdir -p "$OUTPUT_DIR"

  log_info "執行推論中..."

  # 執行 python 並紀錄 log
  if python3 "$SCRIPT_PATH" "$MODEL_PATH" "$IMAGE_PATH" | tee "$OUTPUT_DIR/inference_log.txt"
  then
    log_info "推論成功"
  else
    log_error "推論失敗"
    exit 1
  fi

  # 複製原圖到輸出目錄
  cp "$IMAGE_PATH" "$OUTPUT_DIR/"

  log_info "所有結果已保存至：$OUTPUT_DIR"

}

main "$@"

