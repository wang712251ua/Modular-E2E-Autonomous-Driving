import os
import glob
import shutil

# --- Configuration ---
# KITTI 数据集图像的常见尺寸（用于归一化，请确保与你的数据一致）
IMG_W, IMG_H = 1242, 375 

# KITTI 类别名称到 YOLO 类别索引的映射
# 我们只关注 Project 1 中需要的核心类别
CLASSES = {
    'Car': 0, 'Van': 1, 'Truck': 2, 
    'Pedestrian': 3, 'Bicyclist': 4, 'Motorcyclist': 5,
    'Traffic_Light': 6, 'Traffic_Sign': 7
}

# 根目录 (~/Autonomous/data)
KITTI_ROOT = os.path.expanduser('~/Autonomous/data/')

# 原始数据目录 (针对你提供的结构)
RAW_DIRS = {
    'train': os.path.join(KITTI_ROOT, 'train/2011_09_26'),
    'val': os.path.join(KITTI_ROOT, 'val/2011_09_26')
}

# 目标输出目录 (YOLOv8 要求的images/labels结构)
YOLO_DATA_ROOT = os.path.join(KITTI_ROOT, 'yolo_data')
YOLO_TRAIN_LABELS = os.path.join(YOLO_DATA_ROOT, 'labels/train')
YOLO_VAL_LABELS = os.path.join(YOLO_DATA_ROOT, 'labels/val')
YOLO_TRAIN_IMG = os.path.join(YOLO_DATA_ROOT, 'images/train')
YOLO_VAL_IMG = os.path.join(YOLO_DATA_ROOT, 'images/val')


def convert_kitti_to_yolo(kitti_label_path, yolo_label_path, kitti_image_path, yolo_image_path):
    """转换单个KITTI标签文件并创建图像链接。"""
    
    try:
        with open(kitti_label_path, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        return False # 标签文件不存在

    yolo_lines = []
    
    for line in lines:
        parts = line.strip().split()
        class_name = parts[0]
        
        # 检查是否是目标类别
        if class_name not in CLASSES:
            continue
            
        class_id = CLASSES[class_name]
        
        # 提取边界框 (KITTI格式: [bbox_left] [bbox_top] [bbox_right] [bbox_bottom])
        try:
            x_min = float(parts[4])
            y_min = float(parts[5])
            x_max = float(parts[6])
            y_max = float(parts[7])
        except (IndexError, ValueError):
            continue
            
        # --- 转换为 YOLO 格式 ---
        box_w = x_max - x_min
        box_h = y_max - y_min
        
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        
        # 归一化
        x_center_norm = x_center / IMG_W
        y_center_norm = y_center / IMG_H
        width_norm = box_w / IMG_W
        height_norm = box_h / IMG_H
        
        # 确保值在 0 到 1 之间
        x_center_norm = max(0, min(1, x_center_norm))
        y_center_norm = max(0, min(1, y_center_norm))
        width_norm = max(0, min(1, width_norm))
        height_norm = max(0, min(1, height_norm))
        
        # 格式化 YOLO 行: [class_id] [x_center_norm] [y_center_norm] [width_norm] [height_norm]
        yolo_line = f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n"
        yolo_lines.append(yolo_line)

    # 写入 YOLO 标签文件
    if yolo_lines:
        with open(yolo_label_path, 'w') as f:
            f.writelines(yolo_lines)
        
        # 创建图像软链接 (symlink) 以节省空间
        if os.path.exists(kitti_image_path) and not os.path.exists(yolo_image_path):
             os.symlink(kitti_image_path, yolo_image_path)
        
        return True
    return False


def process_kitti_data():
    """遍历所有原始KITTI同步文件夹，进行转换和链接。"""
    
    # 创建所有输出目录
    for d in [YOLO_TRAIN_LABELS, YOLO_VAL_LABELS, YOLO_TRAIN_IMG, YOLO_VAL_IMG]:
        os.makedirs(d, exist_ok=True)
    
    total_converted = 0
    
    # 遍历训练和验证集
    for split_name, input_base_dir in RAW_DIRS.items():
        output_label_dir = YOLO_TRAIN_LABELS if split_name == 'train' else YOLO_VAL_LABELS
        output_image_dir = YOLO_TRAIN_IMG if split_name == 'train' else YOLO_VAL_IMG
        
        # 查找所有同步文件夹 (e.g., 2011_09_26_drive_0009_sync)
        sync_folders = glob.glob(os.path.join(input_base_dir, '*_sync'))
        
        for sync_folder in sync_folders:
            # 标准KITTI RAW结构: 标签通常在 /label_02/data，图像在 /image_02/data
            # 警告：用户需要确保这个路径是正确的
            label_dir = os.path.join(sync_folder, 'label_02/data') 
            image_dir = os.path.join(sync_folder, 'image_02/data') 
            
            # 查找所有KITTI原始标签文件 (e.g., 0000000000.txt)
            kitti_label_files = glob.glob(os.path.join(label_dir, '*.txt'))
            
            for kitti_label_path in kitti_label_files:
                base_name = os.path.basename(kitti_label_path).replace('.txt', '')
                
                # 定义 YOLO 输出路径
                yolo_label_path = os.path.join(output_label_dir, f'{base_name}.txt')
                kitti_image_path = os.path.join(image_dir, f'{base_name}.png') # 假设图像是.png
                yolo_image_path = os.path.join(output_image_dir, f'{base_name}.png')
                
                if convert_kitti_to_yolo(kitti_label_path, yolo_label_path, kitti_image_path, yolo_image_path):
                    total_converted += 1

    print(f"\n--- 转换完成 ---")
    print(f"总共转换了 {total_converted} 个标签文件并创建了软链接。")
    print(f"YOLOv8数据结构已创建在: {YOLO_DATA_ROOT}")


if __name__ == '__main__':
    # 警告：此脚本假设 KITTI 数据的内部结构是标准的 RAW 数据集结构。
    # 如果你的标签文件不在 /label_02/data/ 中，脚本将无法运行。
    process_kitti_data()