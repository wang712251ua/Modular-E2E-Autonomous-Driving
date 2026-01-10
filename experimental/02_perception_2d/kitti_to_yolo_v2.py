import os
import glob
import shutil

# --- Configuration ---
# KITTI 图像的常见尺寸（用于归一化）
IMG_W, IMG_H = 1242, 375 

# KITTI 类别名称到 YOLO 类别索引的映射
# 与我们之前讨论的 YAML 文件保持一致 (8 类别)
CLASSES = {
    'Car': 0, 'Van': 1, 'Truck': 2, 
    'Pedestrian': 3, 'Bicyclist': 4, 'Motorcyclist': 5,
    'Traffic_Light': 6, 'Traffic_Sign': 7
    # 'DontCare' 和其他不训练的类别会被忽略
}

# ⚠️ 请修改为您的新下载的 KITTI 评估基准数据的根目录！
# 假设您解压到了 ~/Autonomous/data/kitti_object_detection/
KITTI_OBJECT_ROOT = os.path.expanduser('~/Autonomous/data/kitti_object_detection/')

# 目标输出目录 (YOLOv8 要求的images/labels结构)
YOLO_DATA_ROOT = os.path.join(os.path.expanduser('~/Autonomous/data/'), 'yolo_data_eval')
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
        return False

    yolo_lines = []
    
    for line in lines:
        parts = line.strip().split()
        class_name = parts[0]
        
        # 仅转换目标类别
        if class_name not in CLASSES:
            continue
            
        class_id = CLASSES[class_name]
        
        # 提取边界框 (KITTI格式: [bbox_left] [bbox_top] [bbox_right] [bbox_bottom])
        try:
            # 索引 4 到 7 是 2D 边界框的像素坐标
            x_min, y_min, x_max, y_max = map(float, parts[4:8])
        except (IndexError, ValueError):
            continue
            
        # --- 转换为 YOLO 格式 (归一化) ---
        box_w = x_max - x_min
        box_h = y_max - y_min
        
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        
        x_center_norm = x_center / IMG_W
        y_center_norm = y_center / IMG_H
        width_norm = box_w / IMG_W
        height_norm = box_h / IMG_H
        
        # 边界检查
        x_center_norm = max(0, min(1, x_center_norm))
        y_center_norm = max(0, min(1, y_center_norm))
        width_norm = max(0, min(1, width_norm))
        height_norm = max(0, min(1, height_norm))
        
        yolo_line = f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n"
        yolo_lines.append(yolo_line)

    # 写入 YOLO 标签文件并创建图像软链接
    if yolo_lines:
        with open(yolo_label_path, 'w') as f:
            f.writelines(yolo_lines)
        
        # 创建图像软链接 (symlink)
        if os.path.exists(kitti_image_path) and not os.path.exists(yolo_image_path):
             os.symlink(kitti_image_path, yolo_image_path)
        
        return True
    return False


def process_kitti_evaluation_data():
    """处理 KITTI 评估基准数据中的 training 文件夹。"""
    
    # 创建所有输出目录
    for d in [YOLO_TRAIN_LABELS, YOLO_TRAIN_IMG]:
        os.makedirs(d, exist_ok=True)
    
    # ⚠️ 我们将所有评估基准的训练数据视为 YOLO 的训练数据。
    # 如果需要划分验证集，可以在这一步手动划分文件名。
    
    kitti_label_dir = os.path.join(KITTI_OBJECT_ROOT, 'training/label_2') 
    kitti_image_dir = os.path.join(KITTI_OBJECT_ROOT, 'training/image_2') 
    
    total_converted = 0
    
    # 查找所有 KITTI 原始标签文件 (e.g., 000000.txt)
    kitti_label_files = sorted(glob.glob(os.path.join(kitti_label_dir, '*.txt')))
    
    # 简易划分：使用 KITTI 训练集中的最后 500 张作为 YOLO 的验证集
    # 7481 张训练图，取前 6981 张为 train，后 500 张为 val
    train_files = kitti_label_files[:-500]
    val_files = kitti_label_files[-500:]

    # 1. 处理训练集
    for kitti_label_path in train_files:
        base_name = os.path.basename(kitti_label_path).replace('.txt', '')
        
        yolo_label_path = os.path.join(YOLO_TRAIN_LABELS, f'{base_name}.txt')
        kitti_image_path = os.path.join(kitti_image_dir, f'{base_name}.png') 
        yolo_image_path = os.path.join(YOLO_TRAIN_IMG, f'{base_name}.png')
        
        if convert_kitti_to_yolo(kitti_label_path, yolo_label_path, kitti_image_path, yolo_image_path):
            total_converted += 1

    # 2. 处理验证集 (创建验证集的目录)
    os.makedirs(YOLO_VAL_LABELS, exist_ok=True)
    os.makedirs(YOLO_VAL_IMG, exist_ok=True)
    
    for kitti_label_path in val_files:
        base_name = os.path.basename(kitti_label_path).replace('.txt', '')
        
        yolo_label_path = os.path.join(YOLO_VAL_LABELS, f'{base_name}.txt')
        kitti_image_path = os.path.join(kitti_image_dir, f'{base_name}.png') 
        yolo_image_path = os.path.join(YOLO_VAL_IMG, f'{base_name}.png')
        
        if convert_kitti_to_yolo(kitti_label_path, yolo_label_path, kitti_image_path, yolo_image_path):
            pass # 已计入 total_converted

    print(f"\n--- 转换完成 ---")
    print(f"原始 KITTI 评估训练集 ({len(kitti_label_files)} 个样本) 已转换为 YOLO 格式。")
    print(f"YOLO 训练集: {len(train_files)} 个样本")
    print(f"YOLO 验证集: {len(val_files)} 个样本")
    print(f"YOLOv8数据结构已创建在: {YOLO_DATA_ROOT}")


if __name__ == '__main__':
    # ⚠️ 再次提醒：请确保 KITTI_OBJECT_ROOT 路径正确
    if not os.path.exists(KITTI_OBJECT_ROOT):
        print(f"错误：未找到 KITTI 评估基准根目录：{KITTI_OBJECT_ROOT}")
        print("请检查并修改脚本中的 KITTI_OBJECT_ROOT 变量。")
    else:
        process_kitti_evaluation_data()