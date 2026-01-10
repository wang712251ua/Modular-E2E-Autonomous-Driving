import os
import glob
import random
import shutil

# --- 1. 配置 ---

# (输入) 包含所有 CARLA 运行的目录 (e.g., run_1, run_2...)
CARLA_RUNS_DIR = os.path.expanduser('~/Autonomous/trajectories_runs')

# (输出) 最终的 YOLOv8 训练目录
YOLO_ROOT = os.path.expanduser('~/Autonomous/data/yolo_data_eval')
YOLO_TRAIN_LABELS = os.path.join(YOLO_ROOT, 'labels/train')
YOLO_TRAIN_IMG = os.path.join(YOLO_ROOT, 'images/train')

# --- 2. 采样策略 (关键) ---

# 我们要找的高价值类别 (行人和交通设施)
# (Class 3=Pedestrian, 6=TrafficLight, 7=TrafficSign)
HIGH_VALUE_CLASSES = {'3', '6', '7'}

# 采样率
SAMPLE_RATES = {
    'pedestrian_or_sign_frame': 1.00,  # 100% (行人 或 路标)
    'traffic_light_frame': 0.10, # 10% (只有交通灯, 且没有行人/路标)
    'vehicle_only_frame': 0.02, # 2% (只有车)
    'empty': 0.01       # 1% (空白)
}

def get_frame_type(label_path):
    """检查标签文件内容，返回 V4 优先级类别"""
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        if not lines:
            return 'empty'
        
        contains_pedestrian_or_sign = False
        contains_traffic_light = False
        
        for line in lines:
            class_id = line.split()[0]
            if class_id == '3' or class_id == '7': # Pedestrian (3) 或 Sign (7)
                contains_pedestrian_or_sign = True
                break # 找到了最高优先级 (P1)，停止搜索
            if class_id == '6': # Traffic Light (6)
                contains_traffic_light = True
        
        # 🌟 V4 优先级逻辑
        if contains_pedestrian_or_sign:
            return 'pedestrian_or_sign_frame' # (P1) 100% 采样
        elif contains_traffic_light:
            return 'traffic_light_frame'      # (P2) 10% 采样
        else:
            # 文件非空，但不含 P1 或 P2 (即只含车辆)
            return 'vehicle_only_frame'       # (P3) 2% 采样
            
    except FileNotFoundError:
        return None

def main():
    print("开始执行 CARLA 数据策展...")
    print(f"扫描源目录: {CARLA_RUNS_DIR}")
    print(f"输出目标目录: {YOLO_ROOT}/(images/train, labels/train)")
    print(f"采样策略: {SAMPLE_RATES}")
    
    # 确保输出目录存在
    os.makedirs(YOLO_TRAIN_LABELS, exist_ok=True)
    os.makedirs(YOLO_TRAIN_IMG, exist_ok=True)

    # 查找所有 run 目录
    run_folders = sorted(glob.glob(os.path.join(CARLA_RUNS_DIR, 'run_*')))
    if not run_folders:
        print("错误：在 trajectories_runs 中未找到 'run_...' 文件夹。")
        return

    total_scanned = 0
    total_added = 0

    for run_folder in run_folders:
        run_name = os.path.basename(run_folder) # e.g., "run_5"
        label_dir = os.path.join(run_folder, 'sync/label_2/data')
        image_dir = os.path.join(run_folder, 'sync/image_02/data') # 对应 .png
        
        if not os.path.isdir(label_dir):
            print(f"跳过 {run_name}: 未找到 label_2 目录")
            continue
            
        print(f"\n--- 正在处理 {run_name} ---")
        
        label_files = sorted(glob.glob(os.path.join(label_dir, '*.txt')))
        
        for label_path in label_files:
            total_scanned += 1
            frame_name = os.path.basename(label_path).replace('.txt', '') # e.g., "000100"
            
            frame_type = get_frame_type(label_path)
            if frame_type is None:
                continue
                
            # 检查是否应该采样
            if random.random() > SAMPLE_RATES[frame_type]:
                continue
                
            # --- 选中该帧 ---
            
            # 1. 定义源路径 (CARLA 数据)
            image_path = os.path.join(image_dir, f"{frame_name}.png") # 检查：CARLA 保存的是 .png 还是 .jpg?
            # 🌟 检查：确保 generate_traffic.py (第 748 行) 保存的是 .png
            
            # 2. 定义目标路径 (YOLO 训练集)，使用唯一名称
            # (避免 run_1/000000.txt 和 run_2/000000.txt 冲突)
            new_name = f"carla_{run_name}_{frame_name}" # e.g., "carla_run_5_000100"
            
            dest_label_path = os.path.join(YOLO_TRAIN_LABELS, f"{new_name}.txt")
            dest_image_path = os.path.join(YOLO_TRAIN_IMG, f"{new_name}.png") # 确保后缀匹配

            # 3. 创建软链接 (symlink)
            if os.path.exists(image_path) and not os.path.exists(dest_image_path):
                try:
                    os.symlink(label_path, dest_label_path)
                    os.symlink(image_path, dest_image_path)
                    total_added += 1
                except OSError as e:
                    print(f"创建软链接失败: {e}")
            
    print("\n--- 策展完成 ---")
    print(f"总共扫描了 {total_scanned} 帧 CARLA 数据。")
    print(f"根据采样策略，总共添加了 {total_added} 帧高价值数据到训练集。")

if __name__ == '__main__':
    main()