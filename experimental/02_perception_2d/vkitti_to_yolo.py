import os
import glob
import pandas as pd
import shutil

# --- Configuration ---
IMG_W, IMG_H = 1242, 375 
VKITTI_ROOT = os.path.expanduser('~/Autonomous/data/supplement/vkitti/')

# YOLOv8 数据输出目录 (继续添加到已有的训练集中)
YOLO_ROOT = os.path.join(os.path.expanduser('~/Autonomous/data/'), 'yolo_data_eval') 
YOLO_TRAIN_LABELS = os.path.join(YOLO_ROOT, 'labels/train')
YOLO_TRAIN_IMG = os.path.join(YOLO_ROOT, 'images/train')

# vKITTI 类别名称到 YOLO 类别索引的映射
CLASSES = {
    'Car': 0, 'Van': 1, 'Truck': 2, 
    'Pedestrian': 3, 'Cyclist': 4,
    'TrafficSign': 7, 'TrafficLight': 6,
}

def convert_vkitti_to_yolo():
    """遍历所有 vKITTI 场景和变化，使用 info.txt 和 bbox.txt 进行转换。"""
    
    os.makedirs(YOLO_TRAIN_LABELS, exist_ok=True)
    os.makedirs(YOLO_TRAIN_IMG, exist_ok=True)

    total_images_converted = 0
    
    scene_folders = glob.glob(os.path.join(VKITTI_ROOT, 'Scene*'))
    print(f"找到的 vKITTI 场景文件夹数量: {len(scene_folders)}") 
    
    for scene_folder in scene_folders:
        variation_folders = glob.glob(os.path.join(scene_folder, '*'))
        print(f"在 {os.path.basename(scene_folder)} 中找到的变化文件夹数量: {len(variation_folders)}")
        
        for var_folder in variation_folders:
            bbox_path = os.path.join(var_folder, 'bbox.txt')
            info_path = os.path.join(var_folder, 'info.txt') 
            image_path_root = os.path.join(var_folder, 'frames/rgb/Camera_0') 
            
            if not os.path.exists(bbox_path) or not os.path.exists(info_path):
                print(f"❌ 缺少 bbox.txt 或 info.txt: {var_folder}") 
                continue
            
            # --- 1. 读取 info.txt 获取 trackID -> label 映射 ---
            info_df = pd.read_csv(info_path, sep=' ', header=0)
            label_map = info_df.set_index('trackID')['label'].to_dict()
            
            # --- 2. 读取 bbox.txt 获取边界框 ---
            bbox_df = pd.read_csv(bbox_path, sep=' ', header=0)
            df_left = bbox_df[bbox_df['cameraID'] == 0].copy()
            
            # --- 3. 合并类别信息到边界框数据 (通过 trackID 关联) ---
            df_left['label'] = df_left['trackID'].map(label_map)
            df_left.dropna(subset=['label'], inplace=True) 

            # 🌟 DEBUG: 检查 trackID 映射后是否还有数据
            print(f"DEBUG: {var_folder} - 左相机和类别映射后总行数: {len(df_left)}") 
            
            unknown_labels = df_left[~df_left['label'].isin(CLASSES.keys())]['label'].unique()
            if len(unknown_labels) > 0:
                print(f"DEBUG: {var_folder} 中发现未处理的类别: {unknown_labels}")

            # 按帧分组
            for frame_id, frame_data in df_left.groupby('frame'):
                
                scene_name = os.path.basename(scene_folder)
                var_name = os.path.basename(var_folder)
                base_name = f"{scene_name}_{var_name}_frame{frame_id:06d}"
                yolo_label_path = os.path.join(YOLO_TRAIN_LABELS, f'{base_name}.txt')
                
                # 图像路径 - 🌟 修正：将 .png 改为 .jpg
                kitti_image_name = f'rgb_{frame_id:05d}.jpg' 
                kitti_image_path = os.path.join(image_path_root, kitti_image_name)
                # 🌟 修正：将 .png 改为 .jpg
                yolo_image_path = os.path.join(YOLO_TRAIN_IMG, f'{base_name}.jpg')

                yolo_lines = []
                
                for index, row in frame_data.iterrows():
                    class_name = row['label']
                    
                    if class_name not in CLASSES:
                        continue
                        
                    class_id = CLASSES[class_name]
                    
                    x_min, y_min, x_max, y_max = row['left'], row['top'], row['right'], row['bottom']
                    
                    box_w, box_h = x_max - x_min, y_max - y_min
                    x_center, y_center = (x_min + x_max) / 2, (y_min + y_max) / 2
                    
                    x_center_norm = max(0, min(1, x_center / IMG_W))
                    y_center_norm = max(0, min(1, y_center / IMG_H))
                    width_norm = max(0, min(1, box_w / IMG_W))
                    height_norm = max(0, min(1, box_h / IMG_H))
                    
                    yolo_line = f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n"
                    yolo_lines.append(yolo_line)

                if yolo_lines:
                    with open(yolo_label_path, 'w') as f:
                        f.writelines(yolo_lines)
                    
                    if os.path.exists(kitti_image_path) and not os.path.exists(yolo_image_path):
                         os.symlink(kitti_image_path, yolo_image_path)
                         total_images_converted += 1
                    else:
                         print(f"❌ 图像文件或软链接创建失败: {kitti_image_path} 或 {yolo_image_path} 已存在") 

    print(f"\n--- vKITTI 转换完成 ---")
    print(f"总共从 vKITTI 中添加了 {total_images_converted} 个样本到 YOLO 训练集。")
    print(f"合并后的 YOLO 数据集位于: {YOLO_ROOT}")


if __name__ == '__main__':
    try:
        import pandas as pd
    except ImportError:
        print("错误: 缺少 'pandas' 库。请运行 'pip install pandas' 安装。")
        exit()
        
    convert_vkitti_to_yolo()