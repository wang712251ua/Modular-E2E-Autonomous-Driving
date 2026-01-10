import os
import cv2
import numpy as np
import glob
from tqdm import tqdm

# --- 配置 ---
DATASET_DIR = "/home/ubuntu/Autonomous/CARLA2Real/dataset_output/CarlaDataset"
SEMANTIC_DIR = os.path.join(DATASET_DIR, "SemanticSegmentation")
IMAGE_DIR = os.path.join(DATASET_DIR, "Frames")
OUTPUT_LABEL_DIR = os.path.join(DATASET_DIR, "labels")

# --- CARLA 到 YOLO 的映射 ---
# CARLA Semantic Tag (R channel) -> YOLO Class ID
# 参考: CARLA 0.9.14 CityScapes Palette
# 4: Pedestrian -> YOLO 3
# 10: Vehicles -> YOLO 0 (Car) - 这里我们将所有车合并为Car，因为语义图不区分车型
# 12: TrafficSign -> YOLO 7
# 18: TrafficLight -> YOLO 6
MAPPING = {
    4: 3,   # Pedestrian
    10: 0,  # Vehicle (Car/Truck/Van/Bike etc. merged)
    12: 7,  # TrafficSign
    18: 6   # TrafficLight
}

def main():
    if not os.path.exists(SEMANTIC_DIR):
        print(f"Error: Semantic directory not found: {SEMANTIC_DIR}")
        return

    os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)
    
    # 获取所有语义图片
    sem_files = sorted(glob.glob(os.path.join(SEMANTIC_DIR, "*.png")))
    print(f"Found {len(sem_files)} frames to process...")

    for sem_file in tqdm(sem_files):
        # 1. 读取语义图
        # CARLA saves semantic segmentation as RGB, but the Tag ID is in the Red channel (index 2 in BGR)
        sem_img = cv2.imread(sem_file) 
        if sem_img is None: continue
        
        # 提取 Tag ID (OpenCV is BGR, so Red is index 2)
        tags = sem_img[:, :, 2]
        
        h, w = tags.shape
        labels = []

        # 2. 遍历我们感兴趣的类别
        for carla_id, yolo_id in MAPPING.items():
            # 创建二值掩码 (只保留当前类别的像素)
            mask = (tags == carla_id).astype(np.uint8) * 255
            
            # 如果图里没有这个类别，跳过
            if np.sum(mask) == 0:
                continue

            # 3. 提取轮廓 (Contours) 来找到独立的物体
            # 注意：语义分割会将重叠的同类物体合并（比如两辆车挨着），这是一个已知局限，
            # 但对于 YOLO 训练来说，只要能框出大部分车，依然非常有效。
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                # 过滤太小的噪点
                if cv2.contourArea(cnt) < 50: 
                    continue

                # 获取边界框
                x, y, bw, bh = cv2.boundingRect(cnt)
                
                # 归一化 (YOLO 格式: center_x, center_y, w, h)
                cx = (x + bw / 2.0) / w
                cy = (y + bh / 2.0) / h
                nw = bw / w
                nh = bh / h
                
                # 写入列表
                labels.append(f"{yolo_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        # 4. 保存为 .txt
        # 文件名对应: SemanticSegmentation-0000123.png -> FinalColor-0000123.txt
        # 注意：我们要匹配 Frames 里的文件名。
        # 假设 Frames 里是 FinalColor-xxxx.png，这里语义是 SemanticSegmentation-xxxx.png
        # 提取数字 ID
        base_name = os.path.basename(sem_file) # SemanticSegmentation-0000123.png
        frame_id = base_name.split('-')[-1].replace('.png', '') # 0000123
        
        txt_name = f"FinalColor-{frame_id}.txt"
        txt_path = os.path.join(OUTPUT_LABEL_DIR, txt_name)
        
        with open(txt_path, 'w') as f:
            f.write('\n'.join(labels))

    print(f"\nSuccess! Generated labels in: {OUTPUT_LABEL_DIR}")
    print("Example label content:")
    os.system(f"head -n 5 {os.path.join(OUTPUT_LABEL_DIR, txt_name)}")

if __name__ == "__main__":
    main()