import cv2
import os
import glob
import random

# ================= 配置 =================
# 指向刚才 git clone 下来的数据集
DATA_ROOT = "./dataset_yolo_clean"
IMAGE_DIR = os.path.join(DATA_ROOT, "images")
LABEL_DIR = os.path.join(DATA_ROOT, "labels")
OUTPUT_DIR = "./check_output"

# 这个数据集通常包含 5 类
CLASS_NAMES = {
    0: "Vehicle", 
    1: "Bike", 
    2: "Motorbike", 
    3: "TrafficLight", 
    4: "TrafficSign"
}
# =======================================

def main():
    print(f"🔍 正在从 {IMAGE_DIR} 抽样检查...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 获取所有图片 (GitHub 那个源通常是 .png)
    img_paths = glob.glob(os.path.join(IMAGE_DIR, "*.png"))
    if not img_paths:
        # 兼容 jpg
        img_paths = glob.glob(os.path.join(IMAGE_DIR, "*.jpg"))
    
    if not img_paths:
        print("❌ 未找到图片！请检查 dataset_yolo_clean 目录是否正确整理。")
        return

    # 随机抽取 5 张
    samples = random.sample(img_paths, min(5, len(img_paths)))

    for img_path in samples:
        filename = os.path.basename(img_path)
        # 对应的 label 文件名
        label_name = os.path.splitext(filename)[0] + ".txt"
        label_path = os.path.join(LABEL_DIR, label_name)
        
        img = cv2.imread(img_path)
        h, w, _ = img.shape
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5: continue
                
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                
                # 反归一化 (YOLO -> Pixel)
                x_min = int((cx - bw / 2) * w)
                y_min = int((cy - bh / 2) * h)
                x_max = int((cx + bw / 2) * w)
                y_max = int((cy + bh / 2) * h)
                
                # 画框 (绿色)
                cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                # 写类别
                name = CLASS_NAMES.get(cls_id, str(cls_id))
                cv2.putText(img, name, (x_min, y_min - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # 保存结果
        save_path = os.path.join(OUTPUT_DIR, f"check_{filename}")
        cv2.imwrite(save_path, img)
        print(f"✅ 已生成检查图: {save_path}")

    print(f"\n🎉 检查完成！请查看 {OUTPUT_DIR} 文件夹里的图片。")
    print("如果框紧贴车辆且没有出现在墙里，就可以开始训练了。")

if __name__ == "__main__":
    main()