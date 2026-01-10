import numpy as np
import json
import os
import cv2

def debug_projection():
    print("--- 🔍 开始几何投影诊断 ---")
    
    # 1. 路径配置
    DATA_DIR = os.path.expanduser('~/Autonomous/trajectories_runs/run_4')
    PLY_PATH = os.path.expanduser('~/Autonomous/output/stage2_init/point_cloud.ply')
    
    # 2. 加载 PLY (只读 XYZ)
    print(f"Loading PLY: {PLY_PATH}")
    if not os.path.exists(PLY_PATH):
        print("❌ PLY file missing!")
        return

    with open(PLY_PATH, 'rb') as f:
        # 跳过 header
        while True:
            line = f.readline().decode().strip()
            if line == "end_header": break
            if line.startswith("element vertex"):
                N = int(line.split()[-1])
        
        # 读取 XYZ (假设前3个float是x,y,z)
        # 这是一个简化的读取，为了速度
        # 完整的 vertex stride 可能是 17个float (x,y,z, nx,ny,nz, f_dc...)
        # 17 * 4 bytes = 68 bytes per vertex
        raw_data = f.read()
        all_floats = np.frombuffer(raw_data, dtype=np.float32)
        
        # 这里的 reshape 需要非常小心，取决于 PLY 结构
        # Stage 2 保存的结构是: x,y,z, nx,ny,nz, f_dc(3), opacity(1), scale(3), rot(4) = 17 floats
        num_floats_per_vertex = 17
        if len(all_floats) != N * num_floats_per_vertex:
            print(f"⚠️ Warning: File size mismatch. Expected {N*num_floats_per_vertex} floats, got {len(all_floats)}")
            # 尝试自动推断 stride
            num_floats_per_vertex = len(all_floats) // N
            print(f"  -> Auto-inferred stride: {num_floats_per_vertex} floats/vertex")

        reshaped = all_floats.reshape(N, num_floats_per_vertex)
        xyz = reshaped[:, 0:3] # 取前3列
        
    print(f"Loaded {N} points. Range: X[{xyz[:,0].min():.1f}, {xyz[:,0].max():.1f}], Y[{xyz[:,1].min():.1f}, {xyz[:,1].max():.1f}], Z[{xyz[:,2].min():.1f}, {xyz[:,2].max():.1f}]")

    # 3. 加载第 1 帧相机
    print("Loading Camera 1...")
    with open(os.path.join(DATA_DIR, 'transforms.json')) as f:
        meta = json.load(f)
    
    frame = meta['frames'][1] # Frame 1
    W, H = meta['w'], meta['h']
    fx, fy = meta['fl_x'], meta['fl_y']
    cx, cy = meta['cx'], meta['cy']
    
    c2w = np.array(frame['transform_matrix'], dtype=np.float32)
    w2c = np.linalg.inv(c2w)
    
    print(f"Camera Pose (c2w translation): {c2w[:3, 3]}")
    print(f"Image Size: {W}x{H}")

    # 4. 执行投影数学
    # Transform to Camera Space
    # P_cam = w2c @ P_world
    # 齐次坐标处理
    xyz_h = np.hstack([xyz, np.ones((N, 1))]) # (N, 4)
    p_cam = (w2c @ xyz_h.T).T # (N, 4)
    p_cam = p_cam[:, :3] # (N, 3) x,y,z
    
    # 统计 Z 值 (OpenGL Convention: Camera looks down -Z)
    # 所以可见点的 Z 应该是负数
    num_neg_z = np.sum(p_cam[:, 2] < 0)
    print(f"Points with Z < 0 (In front of camera plane): {num_neg_z} / {N} ({num_neg_z/N*100:.1f}%)")
    
    if num_neg_z == 0:
        print("❌ CRITICAL FAILURE: All points are BEHIND the camera! (Z > 0)")
        print("Reason: Coordinate System Mismatch.")
        return

    # Project to Screen
    # u = fx * (x / -z) + cx
    # v = fy * (y / -z) + cy
    # 只处理 Z < 0 的点
    valid_mask = p_cam[:, 2] < -0.01 # Near plane 1cm
    p_valid = p_cam[valid_mask]
    
    z_inv = -1.0 / p_valid[:, 2]
    u = fx * (p_valid[:, 0] * z_inv) + cx
    v = fy * (p_valid[:, 1] * z_inv) + cy
    
    # Check Bounds
    in_view_mask = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    num_visible = np.sum(in_view_mask)
    
    print(f"Points projected ON SCREEN (0<=u<{W}, 0<=v<{H}): {num_visible}")
    
    if num_visible > 0:
        print("\n✅ DIAGNOSIS: Geometry is CORRECT.")
        print("Reason for Black Screen is likely inside gsplat call (Color/Opacity/Scale).")
        
        # 绘制一张 Debug 图
        debug_img = np.zeros((H, W, 3), dtype=np.uint8)
        u_vis = u[in_view_mask].astype(int)
        v_vis = v[in_view_mask].astype(int)
        # 画白点
        debug_img[v_vis, u_vis] = [255, 255, 255]
        cv2.imwrite("debug_projection_math.png", debug_img)
        print("Saved 'debug_projection_math.png'. Check this image!")
    else:
        print("\n❌ DIAGNOSIS: Geometry Projection FAILED.")
        print("Points are in front of camera but OFF SCREEN.")
        print("Check: Field of View (fx/fy) or Camera Rotation.")

if __name__ == "__main__":
    debug_projection()