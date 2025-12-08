#!/usr/bin/env python3
import os
import sys
import glob
import cv2
import numpy as np
from edge_impulse_linux.runner import ImpulseRunner
from datetime import datetime

# 讀取圖片並前處理給 Edge Impulse
def preprocess(img_path, target_width, target_height):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"無法讀取圖片 {img_path}")

    # BGR -> RGB -> 灰階
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 調整尺寸
    img_resized = cv2.resize(img_gray, (target_width, target_height))
    img_float = img_resized.astype('float32')
    return img_float.flatten()

# 在圖片上畫 bounding boxes 並儲存到結果資料夾
def draw_boxes(img_path, boxes, results_folder):
    img = cv2.imread(img_path)
    for box in boxes:
        x, y = box['x'], box['y']
        w, h = box['width'], box['height']
        label = box['label']
        # 畫綠色框
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # 標籤文字
        cv2.putText(img, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    os.makedirs(results_folder, exist_ok=True)
    result_name = os.path.join(results_folder, "result_" + os.path.basename(img_path))
    cv2.imwrite(result_name, img)
    print(f"已輸出偵測結果：{result_name}")

def main():
    if len(sys.argv) != 3:
        print("使用方式: python3 run.py <model.eim路徑> <圖片資料夾>")
        sys.exit(1)

    model_path = sys.argv[1]
    image_folder = sys.argv[2]

    if not os.path.isfile(model_path):
        print(f"[ERROR] 找不到模型: {model_path}")
        sys.exit(1)
    if not os.path.isdir(image_folder):
        print(f"[ERROR] 找不到圖片資料夾: {image_folder}")
        sys.exit(1)

    # 建立 results/時間戳記 資料夾
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_folder = os.path.join("results", timestamp)
    os.makedirs(results_folder, exist_ok=True)
    print(f"[INFO] 輸出結果資料夾: {results_folder}")

    runner = ImpulseRunner(model_path)
    try:
        model_info = runner.init()
        target_width = model_info['model_parameters']['image_input_width']
        target_height = model_info['model_parameters']['image_input_height']
        labels = model_info['model_parameters']['labels']
        print(f"[INFO] 模型資訊: ({target_width}x{target_height}), labels={labels}")

        # 取得資料夾中的 jpeg/jpg
        image_files = glob.glob(os.path.join(image_folder, "*.jpeg")) + \
                      glob.glob(os.path.join(image_folder, "*.jpg"))
        if not image_files:
            print("[WARNING] 資料夾中沒有 JPEG 圖片")
            return

        for img_path in image_files:
            print(f"\n[INFO] 處理圖片: {img_path}")
            try:
                img_processed = preprocess(img_path, target_width, target_height)
                result = runner.classify(img_processed)

                # 判斷是否有物件偵測結果
                if 'bounding_boxes' in result['result']:
                    boxes = result['result']['bounding_boxes']
                    print(f"[INFO] 偵測到 {len(boxes)} 個物件")
                    for i, box in enumerate(boxes):
                        print(f"[{i+1}] {box['label']}({box['value']:.2f}) "
                              f"x={box['x']} y={box['y']} w={box['width']} h={box['height']}")
                    draw_boxes(img_path, boxes, results_folder)
                else:
                    print("[INFO] 沒有偵測到物件")

                total_time = result['timing']['dsp'] + result['timing']['classification']
                print(f"[INFO] 推論時間: {total_time} ms")

            except ValueError as e:
                print(f"[ERROR] {e}")

    finally:
        runner.stop()
    print(f"[INFO] 全部完成！結果已儲存於: {results_folder}")

if __name__ == "__main__":
    main()

