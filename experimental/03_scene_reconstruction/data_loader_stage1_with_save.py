import numpy as np
import json
import os

# --- 1. 配置与硬编码参数 (保持不变) ---
VELO_TO_CAM_TRANSLATION = np.array([0.0, 0.266, -0.08], dtype=np.float32)

def get_velo_to_cam_matrix():
    mat = np.eye(4, dtype=np.float32)
    mat[:3, 3] = VELO_TO_CAM_TRANSLATION
    return mat

def get_cv_to_gl_matrix():
    mat = np.eye(4, dtype=np.float32)
    mat[1, 1] = -1
    mat[2, 2] = -1
    return mat

# --- 2. 数据加载逻辑 (保持不变) ---
def load_transforms_json(data_path, transforms_file="transforms.json"):
    json_path = os.path.join(data_path, transforms_file)
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"错误: 找不到文件 {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data.get('frames', [])

def load_lidar_bin(file_path):
    if not os.path.exists(file_path):
        print(f"警告: 找不到 LiDAR 文件 {file_path}")
        return np.empty((0, 3), dtype=np.float32)
    # 读取 KITTI float32 x,y,z,i
    points_raw = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
    return points_raw[:, :3]

# --- 3. 新增：PLY 保存功能 ---
def save_ply(points, filename):
    """
    将点云保存为 ASCII PLY 格式，方便 MeshLab 查看。
    使用 np.savetxt 加速写入。
    """
    # 简单的表头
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
        # 快速写入数据
        np.savetxt(f, points, fmt="%.4f %.4f %.4f")
    print(f"  -> 已保存验证文件: {filename}")

# --- 4. 主处理流程 ---
def process_stage1(data_dir, output_dir):
    frames = load_transforms_json(data_dir)
    
    # 准备输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    # 准备变换矩阵
    T_velo_to_cam_cv = get_velo_to_cam_matrix()
    T_cv_to_gl = get_cv_to_gl_matrix()
    T_velo_to_cam_gl = T_cv_to_gl @ T_velo_to_cam_cv
    
    print(f"已加载配置。开始处理前 5 帧...\n")

    for i, frame in enumerate(frames[:5]):
        lidar_rel = frame['point_cloud_file_path']
        lidar_abs = os.path.join(data_dir, lidar_rel)
        
        T_cam_gl_to_world = np.array(frame['transform_matrix'], dtype=np.float32)
        
        # 1. 读取
        xyz = load_lidar_bin(lidar_abs)
        if xyz.shape[0] == 0:
            continue
            
        # 2. 转换
        ones = np.ones((xyz.shape[0], 1), dtype=np.float32)
        P_velo = np.hstack([xyz, ones]).T
        
        # 3. 链式变换: Velo -> Cam_GL -> World
        P_cam_gl = T_velo_to_cam_gl @ P_velo
        P_world = T_cam_gl_to_world @ P_cam_gl
        
        # 4. 转回 (N, 3)
        P_world_xyz = P_world[:3, :].T
        
        # 5. 保存 PLY (修复点：这里是您需要的功能)
        output_filename = os.path.join(output_dir, f"frame_{i:03d}_world.ply")
        save_ply(P_world_xyz, output_filename)
        
        # 打印简单信息
        print(f"Frame {i}: 点数 {xyz.shape[0]} -> {output_filename}")

if __name__ == "__main__":
    # 路径配置
    # 建议使用 os.path.expanduser 确保路径绝对正确
    # 数据源目录 (run_4)
    data_source_dir = os.path.expanduser('~/Autonomous/trajectories_runs/run_4')
    
    # 输出验证结果的目录 (会自动创建)
    verify_output_dir = os.path.expanduser('~/Autonomous/stage1_outputs')
    
    print(f"数据源: {data_source_dir}")
    print(f"验证输出至: {verify_output_dir}")
    
    if os.path.exists(data_source_dir):
        process_stage1(data_source_dir, verify_output_dir)
        print("\n✅ 处理完成！")
        print("请现在打开 MeshLab，拖入生成的 .ply 文件。")
        print("检查标准：车辆应该平稳地停在地面上，而不是竖着或倒着。")
    else:
        print(f"❌ 错误: 找不到数据目录 {data_source_dir}")
