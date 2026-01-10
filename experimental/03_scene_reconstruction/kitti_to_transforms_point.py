#!/usr/bin/env python
import json
import os
import numpy as np
import argparse

def kitti_to_nerfstudio(kitti_dir, output_file):
    """
    这是一个特殊的转换脚本，用于处理 'tesla_autonomous_driving' 项目的数据。
    *** 警告：此脚本是为修复特定数据而设计的 ***
    
    本脚本（“阅读者”）将在内存中同时修复两个错误：
    1. 【字典错误】: 'calib' 文件是“撒谎”的。
    2. 【数据错误】: 'oxts' 文件是“撒谎”的。
    
    *** PLAN C 更新：***
    我们现在还添加了【点云路径】，以“满足”那个无法关闭的 'load_3D_points=True' 
    参数，从而绕过“卡死”  的Bug。
    """
    
    print(f"Loading KITTI data from: {kitti_dir}")
    
    calib_dir = os.path.join(kitti_dir, 'calib')
    oxts_dir = os.path.join(kitti_dir, 'sync', 'oxts', 'data')
    image_dir = os.path.join(kitti_dir, 'sync', 'image_00', 'data')
    # --- 🌟 PLAN C: 定义点云目录 ---
    lidar_dir = os.path.join(kitti_dir, 'sync', 'velodyne_points', 'data') # 

    if not os.path.exists(calib_dir):
        print(f"Error: Calibration dir not found at {calib_dir}")
        return
    if not os.path.exists(oxts_dir):
        print(f"Error: Oxts dir not found at {oxts_dir}")
        return
    if not os.path.exists(image_dir):
        print(f"Error: Image dir not found at {image_dir}")
        return
    # --- 🌟 PLAN C: 检查点云目录 ---
    if not os.path.exists(lidar_dir):
        print(f"Error: LiDAR dir 'velodyne_points/data' not found at {lidar_dir}")
        return

    # --- 1. 读取相机内参 (来自 calib/cam2cam.txt) ---
    calib_cam2cam_file = os.path.join(calib_dir, 'cam2cam.txt')
    P = None

    with open(calib_cam2cam_file, 'r') as f:
        for line in f:
            if line.startswith('P_rect_00:'):
                P_values = [float(x) for x in line.split(' ')[1:] if x.strip()]
                P = np.array(P_values).reshape(3, 4)

    if P is None:
         print("Error: Could not find 'P_rect_00:' in calib/cam2cam.txt")
         return
         
    fx = P[0, 0]
    fy = P[1, 1]
    cx = P[0, 2]
    cy = P[1, 2]
    
    # --- 关键修复 (W, H): ---
    # 硬编码“真相” 1242x375
    w = 1242
    h = 375
    # -----------------------------

    print(f"Camera Intrinsics (cam 00): fx={fx}, fy={fy}, cx={cx}, cy={cy}")
    print(f"Using *Corrected* Image Size: w={w}, h={h}")


    # --- 2. 【修复字典错误】: 忽略错误的 calib，硬编码“真相” ---
    T_imu_to_velo = np.eye(4)
    T_imu_to_velo[:3, 3] = [1.50, 0.0, 1.73]

    T_velo_to_cam = np.eye(4)
    T_velo_to_cam[:3, 3] = [0.0, 0.266, -0.08]

    T_imu_to_cam0 = T_velo_to_cam @ T_imu_to_velo
    print("Applied 'Truth' (Hard-coded) sensor calibrations, ignoring 'calib' files.")


    # --- 3. 读取图像列表和位姿 (Oxts) ---
    image_files = sorted(os.listdir(image_dir))
    oxts_files = sorted(os.listdir(oxts_dir))
    # --- 🌟 PLAN C: 读取点云文件 ---
    lidar_files = sorted(os.listdir(lidar_dir))
    
    total_frames = min(len(image_files), len(oxts_files), len(lidar_files))
    START_FRAME = 5   # 跳过前5帧落地期
    FRAME_COUNT = 50  # 训练50帧 (足够重建深度)
    
    if total_frames < START_FRAME + FRAME_COUNT:
        print(f"警告: 数据不足。总共只有 {total_frames} 帧，无法从 {START_FRAME} 取 {FRAME_COUNT} 帧。")
        return

    # 切片：只取 000005 到 000055
    image_files = image_files[START_FRAME : START_FRAME + FRAME_COUNT]
    oxts_files = oxts_files[START_FRAME : START_FRAME + FRAME_COUNT]
    lidar_files = lidar_files[START_FRAME : START_FRAME + FRAME_COUNT]
    
    num_frames = len(image_files)
    print(f"--- 已选择片段: 帧 {START_FRAME} 到 {START_FRAME + num_frames} (共 {num_frames} 帧) ---")
    # ------------------------------------------------

    aabb_scale = 16 
    
    frames = []
    
    # --- 4. 处理每一帧 ---
    for i in range(num_frames):
        image_name = image_files[i]
        oxts_name = oxts_files[i]
        # --- 🌟 PLAN C: 获取点云文件名 ---
        lidar_name = lidar_files[i]
        
        file_path = f"sync/image_00/data/{image_name}"
        # --- 🌟 PLAN C: 定义点云文件路径 ---
        lidar_file_path = f"sync/velodyne_points/data/{lidar_name}"
        
        oxts_data = np.loadtxt(os.path.join(oxts_dir, oxts_name))
        
        # --- 5. 【修复数据错误】: 修正错误的 oxts 坐标系 ---
        lat, lon, alt = oxts_data[:3]
        roll = oxts_data[3]
        pitch = -oxts_data[4] # 修复 Pitch
        yaw = -oxts_data[5]   # 修复 Yaw
        
        scale = np.cos(lat * np.pi / 180.)
        
        mx = scale * lon * (np.pi / 180.) * 6378137
        my = scale * np.log(np.tan((90. + lat) * (np.pi / 360.))) * 6378137
        mz = alt

        Rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        
        t = np.array([mx, my, mz])
        
        T_world_to_imu = np.eye(4)
        T_world_to_imu[:3, :3] = R
        T_world_to_imu[:3, 3] = t
        
        T_world_to_cam0 = T_world_to_imu @ T_imu_to_cam0
        
        T_cam0_to_world = np.linalg.inv(T_world_to_cam0)

        # --- 6. 【NeRF坐标系】: 转换到 Nerfstudio/OpenGL 坐标系 ---
        T_cam0_to_world[0:3, 1:3] *= -1

        transform_matrix = T_cam0_to_world.tolist()
        
        frame_data = {
            "file_path": file_path,
            "transform_matrix": transform_matrix,
            # --- 🌟 PLAN C: 添加点云路径 (我们同时尝试两个键名) ---
            "point_cloud_file_path": lidar_file_path,
            "lidar_filename": lidar_file_path 
        }
        frames.append(frame_data)

    print(f"Processed and *fixed* {len(frames)} frames. (Now including LiDAR paths)")

    # --- 7. 写入 transforms.json ---
    output_data = {
        "fl_x": fx,
        "fl_y": fy,
        "cx": cx,
        "cy": cy,
        "w": w,
        "h": h,
        "aabb_scale": aabb_scale,
        "frames": frames
    }
    
    output_path = os.path.join(kitti_dir, output_file)
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=4)
        
    print(f"Successfully generated (and fixed) '{output_path}'")


if __name__ == "__main__":
    kitti_dir = './trajectories_runs/run_4'
    output_file = 'transforms.json'
    
    if not os.path.exists(kitti_dir):
        print(f"Error: Input directory not found: {kitti_dir}")
    else:
        kitti_to_nerfstudio(kitti_dir, output_file)