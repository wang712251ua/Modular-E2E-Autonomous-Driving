import cv2
import os
import glob
import matplotlib.pyplot as plt

# --- 配置 ---
# 指向你刚刚生成的一个 Run 的数据目录
IMAGE_DIR = "../data/dataset_final/train/images"
LABEL_DIR = "../data/dataset_final/train/labels"
# IMAGE_DIR = "../trajectories_runs/run_1/sync/image_02/data"
# LABEL_DIR = "../trajectories_runs/run_1/sync/label_2/data"
# 你的 class_id 映射 (参考 generate_traffic.py)
CLASS_NAMES = {
    0: "Car", 1: "Van", 2: "Truck", 3: "Pedestrian", 
    4: "Cyclist", 5: "Motorcyclist", 6: "TrafficLight", 7: "TrafficSign"
}

def inspect_data():
    # 获取图片列表
    img_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))
    
    # 随机抽查或者查看前 20 张
    for img_path in img_paths[:20]:
        filename = os.path.basename(img_path)
        label_path = os.path.join(LABEL_DIR, filename.replace(".jpg", ".txt"))
        
        if not os.path.exists(label_path):
            print(f"No label for {filename}")
            continue
            
        # 读取图片
        img = cv2.imread(img_path)
        h, w, _ = img.shape
        
        # 读取标签
        with open(label_path, 'r') as f:
            lines = f.readlines()
            
        for line in lines:
            parts = line.strip().split()
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            
            # --- 核心检查点：反归一化 ---
            # 如果这里画出来的框是对的，说明生成逻辑没问题
            x_min = int((cx - bw / 2) * w)
            y_min = int((cy - bh / 2) * h)
            x_max = int((cx + bw / 2) * w)
            y_max = int((cy + bh / 2) * h)
            
            # --- 边界检查（新增） ---
            if x_min < 0 or y_min < 0 or x_max > w or y_max > h:
                print(f"⚠️  Bounding box out of bounds: {filename}")
            
            # 画框
            color = (0, 255, 0) # 绿色
            if cls_id == 6: color = (0, 0, 255) # 红绿灯用红色
            cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color, 2)
            cv2.putText(img, CLASS_NAMES.get(cls_id, str(cls_id)), (x_min, y_min - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 显示 (如果你在服务器无界面，改用保存图片)
        # cv2.imshow("Inspection", img)
        # cv2.waitKey(0) 
        
        # 保存检查结果到当前目录 check_output 文件夹
        os.makedirs("check_output", exist_ok=True)
        cv2.imwrite(f"check_output/check_{filename}", img)
        print(f"Saved check_{filename}")

if __name__ == "__main__":
    inspect_data()
