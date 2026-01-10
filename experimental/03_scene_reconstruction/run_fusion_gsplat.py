import torch
import numpy as np
import cv2
import json
import os
import math
from pathlib import Path

# --- 导入 gsplat ---
try:
    from gsplat import rasterization
    GSPLAT_AVAILABLE = True
    print("[System] gsplat v1.4.0 ready for Depth Rendering.")
except ImportError:
    print("❌ 错误: 未找到 gsplat。请确保在 nerf_env 环境中运行。")
    exit()

# ==========================================
# 1. 配置路径 (请根据您的实际情况修改)
# ==========================================
# 3D 模型路径 (Stage 4 的产物)
PLY_PATH = "./output/stage4_dense_train/dense_iteration_4000.ply"
# 2D 检测框 (YOLO 的产物)
BOXES_PATH = "./boxes.json"
# 原始数据目录 (用于读取相机参数)
DATA_DIR = "./trajectories_runs/run_4"
# 输出图片
OUTPUT_PATH = "./fusion_output_final.png"

# 要测试的帧索引 (注意：Stage 4 跳过了第0帧，所以这里建议选 1)
TEST_FRAME_IDX = 1 

# ==========================================
# 2. 辅助函数: 加载 PLY
# ==========================================
def load_ply(path):
    print(f"[Fusion] Loading Model: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到模型文件: {path}")
        
    with open(path, 'rb') as f:
        header = []
        while True:
            line = f.readline().decode().strip()
            header.append(line)
            if line == "end_header": break
        
        # 解析点数
        vertex_count = 0
        for line in header:
             if "element vertex" in line:
                 vertex_count = int(line.split()[-1])
        
        # 定义数据结构 (必须匹配 Stage 4 保存的格式)
        dtype = [('x','f4'),('y','f4'),('z','f4'),('nx','f4'),('ny','f4'),('nz','f4'),
                 ('f_dc_0','f4'),('f_dc_1','f4'),('f_dc_2','f4'),('opacity','f4'),
                 ('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),
                 ('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4')]
        
        data = np.fromfile(f, dtype=dtype, count=vertex_count)

    # 提取为 Tensor
    xyz = np.stack([data['x'], data['y'], data['z']], axis=1)
    opacity = data['opacity'][:, None]
    scaling = np.stack([data['scale_0'], data['scale_1'], data['scale_2']], axis=1)
    rotation = np.stack([data['rot_0'], data['rot_1'], data['rot_2'], data['rot_3']], axis=1)
    
    return {
        'xyz': torch.tensor(xyz, dtype=torch.float32, device="cuda"),
        'opacity': torch.tensor(opacity, dtype=torch.float32, device="cuda"),
        'scaling': torch.tensor(scaling, dtype=torch.float32, device="cuda"),
        'rotation': torch.tensor(rotation, dtype=torch.float32, device="cuda")
    }

# ==========================================
# 3. 核心: 深度图渲染器
# ==========================================
def render_depth_map(model_data, cam_data):
    """
    使用 gsplat 渲染深度图。
    技巧：我们将高斯球的 'Z' 坐标作为 '颜色' 传给光栅化器。
    """
    W, H = int(cam_data['w']), int(cam_data['h'])
    
    # 准备相机矩阵
    c2w = torch.tensor(cam_data['pose'], dtype=torch.float32, device="cuda")
    w2c = torch.inverse(c2w)
    
    # 1. 将所有高斯中心转换到相机坐标系
    # P_cam = w2c @ P_world
    xyz_world = model_data['xyz']
    ones = torch.ones((xyz_world.shape[0], 1), device="cuda")
    xyz_homo = torch.cat([xyz_world, ones], dim=1) # (N, 4)
    xyz_cam = (w2c @ xyz_homo.T).T # (N, 4)
    
    # 2. 提取 Z 深度 (注意：OpenCV/GS定义中，前方为 Z，且通常为正或负取决于系)
    # 在 gsplat 的 viewmatrix 下，相机前方通常是 Z 轴。
    # 我们取 Z 的绝对值作为深度
    depths = xyz_cam[:, 2:3].abs() # (N, 1)
    
    # 3. 构造 "颜色" (把深度复制3份变成 RGB 格式，方便渲染)
    # 深度越近越黑，越远越亮 (0 ~ max_dist)
    # 为了可视化方便，这里传原始深度值
    depth_colors = depths.repeat(1, 3).contiguous() 

    # 4. 准备其他参数
    viewmat = w2c.unsqueeze(0)
    K = torch.tensor([[cam_data['fx'], 0, cam_data['cx']],
                      [0, cam_data['fy'], cam_data['cy']],
                      [0, 0, 1]], dtype=torch.float32, device="cuda").unsqueeze(0)
    
    opacities = torch.sigmoid(model_data['opacity']).squeeze(-1).contiguous()
    scales = torch.exp(model_data['scaling']).contiguous()
    rotations = torch.nn.functional.normalize(model_data['rotation']).contiguous()
    means = model_data['xyz'].contiguous()

    # 5. 执行渲染
    render_colors, render_alphas, _ = rasterization(
        means=means,
        quats=rotations,
        scales=scales,
        opacities=opacities,
        colors=depth_colors, # <--- 关键：传入深度作为颜色
        viewmats=viewmat,
        Ks=K,
        width=W,
        height=H,
        packed=False,
        backgrounds=torch.tensor([100.0, 100.0, 100.0], device="cuda").unsqueeze(0) # 背景设为很远(100米)
    )
    
    # render_colors [1, H, W, 3] 现在的 RGB 通道里存的都是 深度值
    depth_map = render_colors[0, :, :, 0].cpu().numpy() # 取出一个通道即可
    
    return depth_map

# ==========================================
# 4. 主程序
# ==========================================
def run_fusion():
    print(f"--- 步骤 1: 加载 GS 模型 ---")
    model_data = load_ply(PLY_PATH)
    print(f"  点云数量: {model_data['xyz'].shape[0]}")

    print(f"--- 步骤 2: 加载相机参数 (帧 {TEST_FRAME_IDX}) ---")
    json_path = os.path.join(DATA_DIR, 'transforms.json')
    with open(json_path, 'r') as f:
        meta = json.load(f)
    
    frame = meta['frames'][TEST_FRAME_IDX]
    cam_data = {
        'w': meta['w'], 'h': meta['h'],
        'fx': meta['fl_x'], 'fy': meta['fl_y'],
        'cx': meta['cx'], 'cy': meta['cy'],
        'pose': np.array(frame['transform_matrix'], dtype=np.float32)
    }
    
    # 读取原始图片用于背景绘制
    img_path = os.path.join(DATA_DIR, frame['file_path'])
    if os.path.exists(img_path):
        color_image = cv2.imread(img_path)
    else:
        print("  警告: 找不到原始图片，将使用黑背景")
        color_image = np.zeros((int(cam_data['h']), int(cam_data['w']), 3), dtype=np.uint8)

    print(f"--- 步骤 3: 渲染深度图 ---")
    depth_map = render_depth_map(model_data, cam_data)
    
    # 保存深度图可视化 (归一化到 0-255)
    depth_vis = np.clip(depth_map / 50.0 * 255, 0, 255).astype(np.uint8) # 假设50米最远
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    cv2.imwrite("debug_depth_map.jpg", depth_vis)
    print(f"  深度图已生成 (范围: {depth_map.min():.2f}m - {depth_map.max():.2f}m)")

    print(f"--- 步骤 4: 融合 YOLO 边界框 ---")
    if not os.path.exists(BOXES_PATH):
        print(f"!! 错误: 找不到 {BOXES_PATH}。请先运行 run_yolo.py")
        return

    with open(BOXES_PATH, 'r') as f:
        yolo_boxes = json.load(f)
    
    print(f"  加载了 {len(yolo_boxes)} 个检测框。")
    
    for i, box in enumerate(yolo_boxes):
        x1, y1, x2, y2 = [int(c) for c in box]
        
        # 边界检查
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(int(cam_data['w']), x2); y2 = min(int(cam_data['h']), y2)
        
        if x1 >= x2 or y1 >= y2: continue

        # 提取深度区域
        depth_patch = depth_map[y1:y2, x1:x2]
        
        # 过滤无效深度 (比如背景 100米 或 极近 0米)
        valid_mask = (depth_patch > 0.5) & (depth_patch < 99.0)
        valid_depths = depth_patch[valid_mask]
        
        if len(valid_depths) == 0:
            dist = 0.0
            dist_str = "N/A"
        else:
            # 取中位数作为物体距离
            dist = np.median(valid_depths)
            dist_str = f"{dist:.1f}m"
        
        print(f"  Object {i}: Box[{x1}:{x2}, {y1}:{y2}] -> Dist: {dist_str}")

        # 绘制
        cv2.rectangle(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 文字背景条
        cv2.rectangle(color_image, (x1, y1-25), (x1+100, y1), (0, 255, 0), -1)
        cv2.putText(color_image, dist_str, (x1+5, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

    cv2.imwrite(OUTPUT_PATH, color_image)
    print(f"\n✅ 融合完成！结果保存在: {OUTPUT_PATH}")
    print("请检查图片上的绿色框和距离标注。")

if __name__ == "__main__":
    run_fusion()