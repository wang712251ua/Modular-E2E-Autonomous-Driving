import os
import shutil
import random
import glob

# ================= 配置 =================
DATA_ROOT = "./dataset_yolo_clean"
IMAGES_DIR = os.path.join(DATA_ROOT, "images")
LABELS_DIR = os.path.join(DATA_ROOT, "labels")
# =======================================

def main():
    print("🚀 开始物理划分 Train/Val 数据集...")
    
    # 1. 获取所有图片
    # 兼容 png 和 jpg
    all_images = glob.glob(os.path.join(IMAGES_DIR, "*.png")) + \
                 glob.glob(os.path.join(IMAGES_DIR, "*.jpg"))
    all_images.sort() # 先排序，确保输入顺序一致
    
    # 2. 打乱 (设置随机种子，保证每次结果一样！)
    random.seed(42)
    random.shuffle(all_images)
    
    total = len(all_images)
    val_count = int(total * 0.2) # 20% 验证集
    train_count = total - val_count
    
    print(f"总数: {total} | 训练集: {train_count} | 验证集: {val_count}")

    # 3. 创建目录结构
    for split in ['train', 'val']:
        os.makedirs(os.path.join(DATA_ROOT, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(DATA_ROOT, split, "labels"), exist_ok=True)

    # 4. 移动文件
    for i, img_path in enumerate(all_images):
        split = 'val' if i < val_count else 'train'
        
        filename = os.path.basename(img_path)
        label_name = os.path.splitext(filename)[0] + ".txt"
        label_src = os.path.join(LABELS_DIR, label_name)
        
        # 目标路径
        img_dst = os.path.join(DATA_ROOT, split, "images", filename)
        label_dst = os.path.join(DATA_ROOT, split, "labels", label_name)
        
        # 移动图片
        shutil.move(img_path, img_dst)
        
        # 移动标签 (如果有的话)
        if os.path.exists(label_src):
            shutil.move(label_src, label_dst)

    # 5. 生成新的 yaml 文件
    yaml_content = f"""path: {os.path.abspath(DATA_ROOT)}
train: train/images
val: val/images
nc: 5
names: ['Vehicle', 'Bike', 'Motorbike', 'TrafficLight', 'TrafficSign']
"""
    with open(os.path.join(DATA_ROOT, "dataset_split.yaml"), "w") as f:
        f.write(yaml_content)

    print("✅ 划分完成！请使用 dataset_split.yaml 进行训练。")

if __name__ == "__main__":
    main()