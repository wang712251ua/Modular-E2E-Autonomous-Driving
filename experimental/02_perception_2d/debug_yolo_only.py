import cv2
from ultralytics import YOLO
import os

# --- 配置 ---
MODEL_PATH = "./runs/detect/all_data_final/weights/last.pt"
IMAGE_PATH = "./trajectories_runs/run_4/sync/image_02/data/000030.png" # 用第30帧（中间帧）
OUTPUT_PATH = "./debug_yolo_result.jpg"

def check_yolo():
    print(f"正在加载模型: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print("❌ 模型文件不存在！")
        return

    model = YOLO(MODEL_PATH)
    
    print(f"正在推理图片: {IMAGE_PATH}")
    if not os.path.exists(IMAGE_PATH):
        print("❌ 图片文件不存在！")
        return

    # 1. 执行推理 (不限制 classes，看看它到底觉得这是什么)
    # remove classes=[0] filtering to see what else it detects
    results = model(IMAGE_PATH, conf=0.25) 
    
    # 2. 绘制结果
    img = cv2.imread(IMAGE_PATH)
    
    result = results[0]
    print(f"检测到 {len(result.boxes)} 个物体:")
    
    for box in result.boxes:
        coords = box.xyxy[0].cpu().numpy().astype(int)
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        label_name = result.names[cls_id]
        
        print(f" - 类别: {label_name} (ID:{cls_id}), 置信度: {conf:.2f}, 坐标: {coords}")
        
        # 画框
        cv2.rectangle(img, (coords[0], coords[1]), (coords[2], coords[3]), (0, 0, 255), 2)
        # 写字
        text = f"{label_name} {conf:.2f}"
        cv2.putText(img, text, (coords[0], coords[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    cv2.imwrite(OUTPUT_PATH, img)
    print(f"✅ 结果已保存至: {OUTPUT_PATH}")
    print("请打开图片查看，那个底部的扁框到底是什么？")

if __name__ == "__main__":
    check_yolo()