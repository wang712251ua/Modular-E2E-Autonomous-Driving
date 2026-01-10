import os
import json
import numpy as np
import math
import open3d as o3d
from tqdm import tqdm

# ================= 配置区域 =================
DATA_ROOT = "dataset_town10_skyscraper"  # 数据集根目录
OUTPUT_JSON = "transforms.json"      # 输出给 NeRF/GS 的配置
OUTPUT_PLY = "init_point_cloud.ply"  # 输出的融合点云

# 筛选范围 (您采集了 2500 帧)
START_FRAME = 0
END_FRAME = 950
IMG_STEP = 1         # 图片降采样：每隔 2 帧取一张用于训练 (共约 1250 张)
LIDAR_STEP = 5      # 雷达降采样：每隔 10 帧融合一次点云 (防止点云过密爆内存)

# 相机内参 (必须与采集脚本一致)
W, H = 800, 600
FOV = 90
FOCAL = W / (2 * math.tan(math.radians(FOV)/2))
# ===========================================

def get_camera_matrix(pose_matrix_list):
    """
    将 CARLA 的位姿矩阵转换为 NeRF/GSplat 标准。
    策略：
    1. 保持世界坐标系为 Z-Up (CARLA 原生)，不旋转整个世界。
    2. 只旋转相机坐标轴，使其符合 OpenGL 标准 (Right, Up, Back)。
    """
    # 1. 获取 CARLA 原始位姿 (Vehicle/Sensor Pose)
    c2w_carla = np.array(pose_matrix_list)
    
    # 2. 坐标轴转换矩阵
    # CARLA Camera: X=Forward, Y=Right, Z=Up
    # NeRF/OpenGL:  X=Right,   Y=Up,    Z=Back (Camera looks at -Z)
    # 变换逻辑: 
    # NeRF X (Right) <- CARLA Y (Right)
    # NeRF Y (Up)    <- CARLA Z (Up)
    # NeRF Z (Back)  <- CARLA -X (Back)
    
    conversion_matrix = np.array([
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [-1, 0, 0, 0],
        [0, 0, 0, 1]
    ])
    
    # 3. 应用转换 (右乘，只改变相机自身的朝向定义，不改变位置)
    c2w_nerf = c2w_carla @ conversion_matrix
    return c2w_nerf

def process_data():
    print(f"🚀 开始预处理: {DATA_ROOT}")
    print(f"   Open3D Version: {o3d.__version__}")
    
    frames_data = []
    global_pcd = o3d.geometry.PointCloud()
    
    # 检查目录
    img_dir = os.path.join(DATA_ROOT, "images")
    lidar_dir = os.path.join(DATA_ROOT, "lidars")
    pose_dir = os.path.join(DATA_ROOT, "poses")
    
    if not os.path.exists(img_dir) or not os.path.exists(pose_dir):
        print("❌ 错误: 找不到 images 或 poses 目录，请检查路径。")
        return

    # 遍历帧
    # 使用 tqdm 显示进度
    process_range = range(START_FRAME, END_FRAME)
    for idx in tqdm(process_range, desc="Processing Frames"):
        
        # 文件路径
        fname_base = f"frame_{idx:06d}"
        pose_path = os.path.join(pose_dir, f"{fname_base}.json")
        img_path_rel = f"images/{fname_base}.jpg"
        lidar_path = os.path.join(lidar_dir, f"{fname_base}.ply")
        
        if not os.path.exists(pose_path):
            continue
            
        # --- 1. 处理位姿 ---
        with open(pose_path, 'r') as f:
            pose_dict = json.load(f)
        
        # 获取 4x4 矩阵
        matrix_list = pose_dict['matrix']
        c2w_matrix = np.array(matrix_list)
        
        # 转换相机矩阵给 JSON (用于训练)
        if idx % IMG_STEP == 0:
            c2w_nerf = get_camera_matrix(matrix_list)
            frames_data.append({
                "file_path": img_path_rel,
                "transform_matrix": c2w_nerf.tolist()
            })
            
        # --- 2. 处理雷达 (用于初始化点云) ---
        # 策略：每隔 LIDAR_STEP 帧读取一次，拼接到全局地图
        if idx % LIDAR_STEP == 0 and os.path.exists(lidar_path):
            try:
                # Open3D 自动处理 Binary/ASCII
                pcd = o3d.io.read_point_cloud(lidar_path)
                
                # 关键：CARLA 保存的 PLY 是局部坐标 (Local Frame)
                # 我们需要用车辆的原始位姿 (c2w_matrix) 把它转到世界坐标 (World Frame)
                # 注意：这里用 c2w_matrix (CARLA原生)，而不是 c2w_nerf
                # 因为点云是在 CARLA 的 Z-Up 世界里定义的
                pcd.transform(c2w_matrix)
                
                # 移除 Ego 车身 (可选，通过距离滤除原点附近的点)
                # 假设雷达在车顶，车身在下方，或者直接保留也行，GS 会自己优化
                
                # 添加到全局
                global_pcd += pcd
                
                # 内存优化：每融合 10 次就降采样一次，防止内存爆炸
                if idx % (LIDAR_STEP * 10) == 0:
                    global_pcd = global_pcd.voxel_down_sample(voxel_size=0.1) # 10cm 精度
                    
            except Exception as e:
                print(f"\nWarning processing LiDAR frame {idx}: {e}")

    # --- 3. 保存 transforms.json ---
    print(f"\n💾 保存 transforms.json (包含 {len(frames_data)} 帧)...")
    json_data = {
        "camera_model": "OPENCV",
        "fl_x": FOCAL, "fl_y": FOCAL,
        "cx": W/2, "cy": H/2,
        "w": W, "h": H,
        "frames": frames_data
    }
    with open(os.path.join(DATA_ROOT, OUTPUT_JSON), 'w') as f:
        json.dump(json_data, f, indent=4)
        
    # --- 4. 保存融合后的点云 ---
    print(f"☁️ 处理全局点云...")
    # 最终降采样 (0.05 = 5cm 精度，适合作为 GS 初始化)
    if not global_pcd.is_empty():
        print(f"   原始点数: {len(global_pcd.points)}")
        global_pcd = global_pcd.voxel_down_sample(voxel_size=0.05)
        print(f"   降采样后: {len(global_pcd.points)}")
        
        # 统计移除离群点 (去除空中的噪声)
        cl, ind = global_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        global_pcd = global_pcd.select_by_index(ind)
        print(f"   去噪后:   {len(global_pcd.points)}")
        
        save_path = os.path.join(DATA_ROOT, OUTPUT_PLY)
        o3d.io.write_point_cloud(save_path, global_pcd)
        print(f"✅ 已保存初始化点云: {save_path}")
    else:
        print("⚠️ 警告: 点云为空！请检查 lidars 文件夹。")

    print("\n🎉 预处理完成！您可以开始训练了。")

if __name__ == "__main__":
    process_data()