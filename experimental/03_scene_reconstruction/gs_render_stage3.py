import torch
import numpy as np
import os
import json
import cv2
import data_loader_module as loader
import torch.nn.functional as F

# --- 1. 导入 gsplat ---
try:
    from gsplat import rasterization
    GSPLAT_AVAILABLE = True
    print("[System] gsplat v1.4.0 detected.")
except ImportError as e:
    print(f"❌ gsplat 导入失败: {e}")
    GSPLAT_AVAILABLE = False

# ==========================================
# 2. PLY 加载器 (保持不变)
# ==========================================
def load_ply_custom(path):
    print(f"[Stage 3] Loading PLY {path}...")
    with open(path, 'rb') as f:
        header_lines = []
        while True:
            line = f.readline().decode().strip()
            header_lines.append(line)
            if line == "end_header": break
        
        vertex_count = 0
        for line in header_lines:
            if line.startswith("element vertex"): vertex_count = int(line.split()[-1])
            
        dtype_list = [
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
            ('opacity', 'f4'),
            ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
            ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')
        ]
        data = np.fromfile(f, dtype=dtype_list, count=vertex_count)

    xyz = np.stack([data['x'], data['y'], data['z']], axis=1)
    features_dc = np.stack([data['f_dc_0'], data['f_dc_1'], data['f_dc_2']], axis=1)
    opacity = data['opacity'][:, np.newaxis]
    scaling = np.stack([data['scale_0'], data['scale_1'], data['scale_2']], axis=1)
    rotation = np.stack([data['rot_0'], data['rot_1'], data['rot_2'], data['rot_3']], axis=1)

    return (
        torch.tensor(xyz, dtype=torch.float32).cuda(),
        torch.tensor(features_dc, dtype=torch.float32).cuda(),
        torch.tensor(opacity, dtype=torch.float32).cuda(),
        torch.tensor(scaling, dtype=torch.float32).cuda(),
        torch.tensor(rotation, dtype=torch.float32).cuda()
    )

# ==========================================
# 3. 渲染核心 (Grok + Gemini 融合版)
# ==========================================
def render_cam(gaussians, cam_data, target_H, target_W, device="cuda"):
    (xyz, shs, opacity, scales, rotations) = gaussians
    W, H = int(cam_data['w']), int(cam_data['h'])
    
    c2w = cam_data['pose']
    w2c = np.linalg.inv(c2w)
    viewmat = torch.tensor(w2c, dtype=torch.float32, device=device)
    
    K = torch.tensor([
        [cam_data['fx'], 0, cam_data['cx']],
        [0, cam_data['fy'], cam_data['cy']],
        [0, 0, 1]
    ], dtype=torch.float32, device=device)

    # 增加 batch 维度
    viewmats_batch = viewmat.unsqueeze(0) # (1, 4, 4)
    Ks_batch = K.unsqueeze(0)             # (1, 3, 3)
    
    # --- 修复 1: 维度处理 (Grok 正确) ---
    if shs.dim() == 3:
        shs = shs.squeeze(1) # (N, 1, 3) -> (N, 3)
    
    # --- 修复 2: 颜色处理 (Gemini 修正) ---
    # Stage 2 存的是系数 (~1.77)，gsplat 接收 RGB (0~1)。
    # 必须乘 0.282，否则车是惨白的 (Pixel > 1.0)。
    SH_C0 = 0.28209479177387814
    colors_rgb = shs * SH_C0
    
    # --- 修复 3: 内存连续性 (Grok 正确) ---
    # 这一步至关重要，防止 CUDA 报错
    xyz = xyz.contiguous()
    rotations = rotations.contiguous()
    scales = scales.contiguous()
    opacity = opacity.squeeze().contiguous() # (N,)
    colors_rgb = colors_rgb.contiguous()
    
    # --- 调用 gsplat ---
    render_colors, render_alphas, info = rasterization(
        means=xyz,
        quats=rotations,
        scales=scales,
        opacities=opacity,
        colors=colors_rgb, 
        viewmats=viewmats_batch,
        Ks=Ks_batch,
        width=W,
        height=H,
        packed=False,
        # Grok 建议的背景色，非常好的习惯
        backgrounds=torch.tensor([0.0, 0.0, 0.0], device=device).unsqueeze(0)
    )
    
    out_img = render_colors[0] # (H, W, 3)

    # 尺寸对齐
    if out_img.shape[0] != target_H or out_img.shape[1] != target_W:
        out_img = out_img.permute(2, 0, 1).unsqueeze(0)
        out_img = F.interpolate(
            out_img, size=(target_H, target_W), mode='bilinear', align_corners=False
        )
        out_img = out_img.squeeze(0).permute(1, 2, 0)
        
    return out_img

# ==========================================
# 4. 主流程
# ==========================================
def main():
    if not GSPLAT_AVAILABLE: return
    
    DATA_DIR = os.path.expanduser('~/Autonomous/trajectories_runs/run_4')
    INIT_PLY = os.path.expanduser('~/Autonomous/output/stage2_init/point_cloud.ply')
    OUTPUT_DIR = os.path.expanduser('~/Autonomous/output/stage3_render')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(INIT_PLY):
        print(f"❌ 找不到 PLY: {INIT_PLY}")
        return

    gaussians = load_ply_custom(INIT_PLY)
    print("Gaussian Model Loaded.")

    json_path = os.path.join(DATA_DIR, 'transforms.json')
    with open(json_path, 'r') as f: meta = json.load(f)
    
    # 测试帧
    test_idx = 1
    if test_idx >= len(meta['frames']): test_idx = 0
    frame_data = meta['frames'][test_idx]
    
    cam_data = {
        'w': meta['w'], 'h': meta['h'],
        'fx': meta['fl_x'], 'fy': meta['fl_y'],
        'cx': meta['cx'], 'cy': meta['cy'],
        'pose': np.array(frame_data['transform_matrix'], dtype=np.float32)
    }

    gt_path = os.path.join(DATA_DIR, frame_data['file_path'])
    if not os.path.exists(gt_path):
        print(f"❌ GT 不存在: {gt_path}")
        return
        
    gt_img_cv = cv2.imread(gt_path)
    gt_img_cv = cv2.cvtColor(gt_img_cv, cv2.COLOR_BGR2RGB)
    GT_H, GT_W = gt_img_cv.shape[:2]
    gt_tensor = torch.tensor(gt_img_cv / 255.0, dtype=torch.float32).cuda()

    print(f"Rendering frame {test_idx} (Target Size: {GT_W}x{GT_H})...")
    
    render_img = render_cam(gaussians, cam_data, GT_H, GT_W)
    
    l1_loss = torch.abs(render_img - gt_tensor).mean()
    print(f"✅ L1 Loss: {l1_loss.item():.6f}")
    
    render_np = (render_img.detach().cpu().numpy() * 255).astype(np.uint8)
    gt_np = (gt_tensor.detach().cpu().numpy() * 255).astype(np.uint8)
    
    if render_np.shape != gt_np.shape:
        render_np = cv2.resize(render_np, (gt_np.shape[1], gt_np.shape[0]))

    concat = np.hstack([gt_np, render_np])
    cv2.cvtColor(concat, cv2.COLOR_RGB2BGR, concat)
    cv2.putText(concat, f"L1: {l1_loss.item():.4f}", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    out_path = os.path.join(OUTPUT_DIR, 'render_vs_gt.png')
    cv2.imwrite(out_path, concat)
    print(f"Saved visualization: {out_path}")

if __name__ == "__main__":
    main()