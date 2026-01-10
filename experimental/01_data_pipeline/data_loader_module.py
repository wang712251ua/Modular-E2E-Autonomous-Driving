import numpy as np
import json
import os

# --- 1. 核心配置 (保持不变) ---
VELO_TO_CAM_TRANSLATION = np.array([0.0, 0.266, -0.08], dtype=np.float32)

def get_velo_to_cam_matrix():
    """
    修正后的 Velo -> Cam0 外参。
    我们需要将 LiDAR 的 Forward(X) 映射为 相机的 Forward(Z)。
    同时处理 Y(Left)-> -X(Right), Z(Up) -> -Y(Down)。
    这是标准的 KITTI/CARLA 传感器对齐方式。
    """
    mat = np.zeros((4, 4), dtype=np.float32)
    
    # 旋转部分: 
    # Velo X(前) -> Cam Z(前)
    mat[2, 0] = 1
    # Velo Y(左) -> Cam X(右)的负方向 -> -X
    mat[0, 1] = -1
    # Velo Z(上) -> Cam Y(下)的负方向 -> -Y
    mat[1, 2] = -1
    
    # 齐次坐标
    mat[3, 3] = 1.0
    
    # 平移部分 (保持你之前的 Plan C 修正值)
    # [0.0, 0.266, -0.08]
    mat[:3, 3] = VELO_TO_CAM_TRANSLATION
    
    return mat

def get_cv_to_gl_matrix():
    mat = np.eye(4, dtype=np.float32)
    mat[1, 1] = -1
    mat[2, 2] = -1
    return mat

def load_lidar_bin(file_path):
    if not os.path.exists(file_path):
        return np.empty((0, 3), dtype=np.float32)
    points_raw = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
    return points_raw[:, :3]

# --- 2. 辅助功能：保存 (用于验证模式) ---
def save_ply(points, filename):
    header = f"""ply
format ascii 1.0
element vertex {len(points)}
property float x
property float y
property float z
end_header
"""
    with open(filename, 'w') as f:
        f.write(header)
        np.savetxt(f, points, fmt="%.4f %.4f %.4f")

# --- 3. 核心处理器 (增加了 mode 开关) ---
def load_and_process_data(data_dir, mode='memory', output_dir=None, max_frames=None):
    """
    参数:
      mode: 
        'memory' -> 仅返回列表，不保存文件 (Stage 2 专用，速度最快)
        'debug'  -> 保存 .ply 文件用于 MeshLab 验证 (开发专用)
    """
    json_path = os.path.join(data_dir, "transforms.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"transforms.json not found in {data_dir}")
        
    with open(json_path, 'r') as f:
        data = json.load(f)
    frames = data.get('frames', [])
    
    # 准备矩阵
    T_velo_to_cam = get_velo_to_cam_matrix()
    T_cv_to_gl = get_cv_to_gl_matrix()
    # 预计算组合矩阵，减少循环内的乘法
    T_lidar_to_cam_gl = T_cv_to_gl @ T_velo_to_cam
    
    # 内存容器
    all_world_points = []
    camera_poses = []

    # 修改为: 永远跳过第 0 帧 (frames[0])
    # 比如如果你想要 5 帧，就取 index 1 到 6
    start_idx = 1
    end_idx = start_idx + (max_frames if max_frames else len(frames))
    target_frames = frames[start_idx:end_idx]
    print(f"Processing {len(target_frames)} frames in [{mode}] mode...")

    for i, frame in enumerate(target_frames):
        # A. 读取数据
        lidar_path = os.path.join(data_dir, frame['point_cloud_file_path'])
        xyz = load_lidar_bin(lidar_path)
        if xyz.shape[0] == 0: continue

        # ==========================================
        # 🛑 新增：Ego Vehicle 过滤器 (去除车身点)
        # ==========================================
        # 设定裁剪范围 (单位: 米)
        # 根据你的截图，车身在雷达下方，且就在中心
        # 这里定义一个以雷达为中心的矩形盒子：
        # X方向 (前后): -1.5m 到 +1.5m
        # 修改这里：扩大裁剪范围
        # X方向: -2.5 到 +2.5 (总长 5米，覆盖绝大多数轿车)
        # Y方向: -1.2 到 +1.2 (总宽 2.4米，防止后视镜漏网)
        mask = ~((xyz[:, 0] > -2.5) & (xyz[:, 0] < 2.5) & 
                (xyz[:, 1] > -1.2) & (xyz[:, 1] < 1.2))
        
        # 应用过滤，只保留 mask 为 True 的点
        xyz = xyz[mask]
        # ==========================================        
            
        # B. 坐标转换 (GPU训练必须的步骤)
        ones = np.ones((xyz.shape[0], 1), dtype=np.float32)
        P_velo = np.hstack([xyz, ones]).T
        
        T_cam_gl_to_world = np.array(frame['transform_matrix'], dtype=np.float32)
        
        # Chain: Velo -> CamGL -> World
        P_world = T_cam_gl_to_world @ (T_lidar_to_cam_gl @ P_velo)
        P_world_xyz = P_world[:3, :].T.astype(np.float32) # 保持 float32
        
        # C. 分支处理
        if mode == 'debug':
            # 验证模式：写入硬盘，不占用内存积累
            if output_dir:
                fname = os.path.join(output_dir, f"frame_{i:03d}.ply")
                save_ply(P_world_xyz, fname)
        elif mode == 'memory':
            # 高性能模式：存入内存列表，直接返回给 Stage 2
            all_world_points.append(P_world_xyz)
            # 同时收集相机位姿供训练使用
            camera_poses.append(T_cam_gl_to_world)

    # 返回结果
    if mode == 'memory':
        # 将列表合并为一个巨大的 Numpy 数组，方便转 Tensor
        if all_world_points:
            return np.concatenate(all_world_points, axis=0), camera_poses
        else:
            return None, None
    else:
        print("Debug files saved.")
        return None, None

# --- 4. 脚本入口 (默认行为) ---
if __name__ == "__main__":
    # 当你直接运行此脚本时，默认进入 'debug' 模式用于检查
    data_dir = os.path.expanduser('~/Autonomous/trajectories_runs/run_4')
    out_dir = os.path.expanduser('~/Autonomous/stage1_outputs_verify')
    
    if not os.path.exists(out_dir): os.makedirs(out_dir)
    
    # 验证前5帧
    load_and_process_data(data_dir, mode='debug', output_dir=out_dir, max_frames=5)