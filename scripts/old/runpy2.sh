#!/bin/bash
# run_inference.sh - 批次處理資料夾的推論
set -e  # 遇到錯誤立即停止

# 顏色設定
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() {
  echo -e "${GREEN}[INFO]${NC} $1"
}

log_error() {
  echo -e "${RED}[ERROR]${NC} $1" >&2
}

# -----------------------------
# 主程式
main() {
  local MODEL_PATH="models/pd_v1.eim"
  local SCRIPT_PATH="scripts/runmodel1.py"

  if [ $# -eq 0 ]; then
    log_error "使用方式: $0 <圖片資料夾路徑>"
    exit 1
  fi

  local IMAGE_FOLDER="$1"

  # 檢查模型是否存在
  if [ ! -f "$MODEL_PATH" ]; then
    log_error "找不到模型: $MODEL_PATH"
    exit 1
  fi

  # 檢查資料夾是否存在
  if [ ! -d "$IMAGE_FOLDER" ]; then
    log_error "找不到資料夾: $IMAGE_FOLDER"
    exit 1
  fi

  # 建立 results/時間戳記 資料夾
  TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
  OUTPUT_DIR="results/${TIMESTAMP}"
  mkdir -p "$OUTPUT_DIR"
  log_info "開始批次推論: $IMAGE_FOLDER"
  log_info "輸出結果儲存至: $OUTPUT_DIR"

  # 取得資料夾中的所有圖片
  IMAGE_FILES=("$IMAGE_FOLDER"/*.jpeg "$IMAGE_FOLDER"/*.jpg)

  for IMG in "${IMAGE_FILES[@]}"; do
    # 檢查檔案是否存在（避免找不到圖片）
    if [ ! -f "$IMG" ]; then
      log_info "跳過: $IMG (不存在)"
      continue
    fi

    log_info "推論中: $(basename "$IMG")"

    # 執行 Python 推論程式，並將結果輸出到 LOG
    if python3 "$SCRIPT_PATH" "$MODEL_PATH" "$IMG" | tee "$OUTPUT_DIR/$(basename "$IMG")_log.txt"; then
      log_info "完成: $(basename "$IMG")"
    else
      log_error "失敗: $(basename "$IMG")"
    fi

    # 複製原圖到輸出目錄
    cp "$IMG" "$OUTPUT_DIR/"
  done

  log_info "全部完成！結果已儲存於: $OUTPUT_DIR"
}

main "$@"

