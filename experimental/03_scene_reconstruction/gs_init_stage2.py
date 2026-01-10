import torch
import numpy as np
import os
import math
from scipy.spatial import cKDTree
import data_loader_module as loader

# --- 修复 1: 定义 SH 常数 ---
SH_C0 = 0.28209479177387814

def inverse_sigmoid(x):
    return np.log(x / (1 - x))

def init_gaussians_from_lidar(data_dir, output_path, sh_degree=0):
    print(f"[Stage 2] 正在从内存加载数据: {data_dir}")
    
    # 调用 Loader
    xyz_np, poses = loader.load_and_process_data(data_dir, mode='memory')
    
    if xyz_np is None or len(xyz_np) == 0:
        raise ValueError("未加载到点云数据，请检查裁剪逻辑。")

    num_points = xyz_np.shape[0]
    print(f"[Stage 2] 加载成功! 点云数量: {num_points}")

    # --- 计算 Scale (KNN) ---
    print("[Stage 2] 计算 KNN...")
    tree = cKDTree(xyz_np)
    dist, _ = tree.query(xyz_np, k=4)
    mean_dist = dist[:, 1:].mean(axis=1)
    
    # --- 修复 2: 增加上限 Clamp (0.2m) ---
    # 防止稀疏区域产生巨大的高斯球
    mean_dist = np.clip(mean_dist, a_min=0.01, a_max=0.2)
    
    scales = np.log(mean_dist)
    scales = np.repeat(scales[:, np.newaxis], 3, axis=1)

    # --- 初始化属性 ---
    print("[Stage 2] 初始化属性...")
    xyz = xyz_np
    opacity_val = inverse_sigmoid(0.9)
    opacities = np.full((num_points, 1), opacity_val)
    
    rotations = np.zeros((num_points, 4))
    rotations[:, 0] = 1.0

    # --- 修复 3: 颜色 RGB -> SH ---
    # 我们希望初始颜色是中性灰 (RGB 0.5)
    # SH_0 = RGB / 0.282
    initial_rgb = 0.5
    initial_sh = initial_rgb / SH_C0
    
    features_dc = np.zeros((num_points, 3))
    features_dc[:] = initial_sh  # 这里存的是 SH 系数
    
    features_extra = None # 0阶 SH 不需要 extra

    # 保存
    save_ply_custom(output_path, xyz, features_dc, features_extra, opacities, scales, rotations)
    print(f"[Stage 2] 初始化完成! 模型已保存至: {output_path}")

# PLY 保存函数 (保持之前逻辑，略微精简)
def save_ply_custom(path, xyz, f_dc, f_rest, opacities, scale, rotation):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    # 类型转换
    xyz = xyz.astype(np.float32)
    f_dc = f_dc.astype(np.float32)
    opacities = opacities.astype(np.float32)
    scale = scale.astype(np.float32)
    rotation = rotation.astype(np.float32)

    # 构建结构
    dtype_list = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                  ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4')]
    
    for i in range(3): dtype_list.append((f'f_dc_{i}', 'f4'))
    if f_rest is not None:
        for i in range(f_rest.shape[1]): dtype_list.append((f'f_rest_{i}', 'f4'))
    
    dtype_list.append(('opacity', 'f4'))
    for i in range(3): dtype_list.append((f'scale_{i}', 'f4'))
    for i in range(4): dtype_list.append((f'rot_{i}', 'f4'))

    elements = np.empty(xyz.shape[0], dtype=dtype_list)
    elements['x'] = xyz[:, 0]
    elements['y'] = xyz[:, 1]
    elements['z'] = xyz[:, 2]
    # 法线初始化为 0 (非必须)
    elements['nx'] = np.zeros_like(xyz[:, 0])
    elements['ny'] = np.zeros_like(xyz[:, 0])
    elements['nz'] = np.zeros_like(xyz[:, 0])

    for i in range(3): elements[f'f_dc_{i}'] = f_dc[:, i]
    if f_rest is not None:
        for i in range(f_rest.shape[1]): elements[f'f_rest_{i}'] = f_rest[:, i]
        
    elements['opacity'] = opacities[:, 0]
    for i in range(3): elements[f'scale_{i}'] = scale[:, i]
    for i in range(4): elements[f'rot_{i}'] = rotation[:, i]

    with open(path, 'wb') as f:
        f.write(b"ply\n")
        f.write(b"format binary_little_endian 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n".encode())
        for name, typ in dtype_list:
            f.write(f"property float {name}\n".encode())
        f.write(b"end_header\n")
        elements.tofile(f)

if __name__ == "__main__":
    DATA_DIR = os.path.expanduser('~/Autonomous/trajectories_runs/run_4')
    OUTPUT_DIR = os.path.expanduser('~/Autonomous/output/stage2_init')
    PLY_PATH = os.path.join(OUTPUT_DIR, 'point_cloud.ply')
    init_gaussians_from_lidar(DATA_DIR, PLY_PATH)