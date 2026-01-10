import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import json
import cv2
import math
from tqdm import tqdm
import data_loader_module as loader

# --- 1. 导入 gsplat v1.4.0 ---
try:
    from gsplat import rasterization
    GSPLAT_AVAILABLE = True
    print("[System] gsplat v1.4.0 ready for training.")
except ImportError as e:
    print(f"❌ gsplat 导入失败: {e}")
    exit()

# ==========================================
# 2. 辅助函数 (SSIM, PLY IO)
# ==========================================
def create_window(window_size, channel):
    def gaussian(window_size, sigma):
        gauss = torch.Tensor([math.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
        return gauss / gauss.sum()
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = torch.autograd.Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window

def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)
    if img1.is_cuda: window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) + (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean() if size_average else ssim_map.mean(1).mean(1).mean(1)

def load_ply_start(path):
    print(f"[Stage 4] Loading Init Model: {path}")
    with open(path, 'rb') as f:
        header_lines = []
        while True:
            line = f.readline().decode().strip()
            header_lines.append(line)
            if line == "end_header": break
        
        # 简单解析
        vertex_count = 0
        for line in header_lines:
             if "element vertex" in line:
                 vertex_count = int(line.split()[-1])
        
        dtype_list = [
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
            ('opacity', 'f4'),
            ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
            ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')
        ]
        data = np.fromfile(f, dtype=dtype_list, count=vertex_count)

    return {
        'xyz': np.stack([data['x'], data['y'], data['z']], axis=1),
        'features_dc': np.stack([data['f_dc_0'], data['f_dc_1'], data['f_dc_2']], axis=1),
        'opacity': data['opacity'][:, np.newaxis],
        'scaling': np.stack([data['scale_0'], data['scale_1'], data['scale_2']], axis=1),
        'rotation': np.stack([data['rot_0'], data['rot_1'], data['rot_2'], data['rot_3']], axis=1)
    }

# 内嵌保存函数 (无需依赖外部脚本或库)
def save_ply_internal(path, xyz, f_dc, opacity, scale, rotation):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    xyz = xyz.astype(np.float32)
    f_dc = f_dc.astype(np.float32)
    opacity = opacity.astype(np.float32)
    scale = scale.astype(np.float32)
    rotation = rotation.astype(np.float32)

    dtype_list = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
                  ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
                  ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
                  ('opacity', 'f4'),
                  ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
                  ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4')]

    elements = np.empty(xyz.shape[0], dtype=dtype_list)
    elements['x'], elements['y'], elements['z'] = xyz[:,0], xyz[:,1], xyz[:,2]
    elements['nx'] = np.zeros_like(xyz[:,0])
    elements['ny'] = np.zeros_like(xyz[:,0])
    elements['nz'] = np.zeros_like(xyz[:,0])
    elements['f_dc_0'], elements['f_dc_1'], elements['f_dc_2'] = f_dc[:,0], f_dc[:,1], f_dc[:,2]
    elements['opacity'] = opacity.squeeze()
    elements['scale_0'], elements['scale_1'], elements['scale_2'] = scale[:,0], scale[:,1], scale[:,2]
    elements['rot_0'], elements['rot_1'], elements['rot_2'], elements['rot_3'] = rotation[:,0], rotation[:,1], rotation[:,2], rotation[:,3]

    with open(path, 'wb') as f:
        f.write(b"ply\n")
        f.write(b"format binary_little_endian 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n".encode())
        for name, _ in dtype_list:
            f.write(f"property float {name}\n".encode())
        f.write(b"end_header\n")
        elements.tofile(f)

# ==========================================
# 3. 高斯模型类
# ==========================================
class GaussianModel(nn.Module):
    def __init__(self, init_data):
        super().__init__()
        self._xyz = nn.Parameter(torch.tensor(init_data['xyz'], dtype=torch.float32).cuda().requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(init_data['features_dc'], dtype=torch.float32).cuda().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(init_data['opacity'], dtype=torch.float32).cuda().requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(init_data['scaling'], dtype=torch.float32).cuda().requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(init_data['rotation'], dtype=torch.float32).cuda().requires_grad_(True))
        
        self.scaling_activation = torch.exp
        self.opacity_activation = torch.sigmoid
        self.rotation_activation = F.normalize

    @property
    def get_scaling(self):
        # 补丁：初始尺度乘 3.0，防止球太小看不见导致梯度为 0
        return self.scaling_activation(self._scaling) * 3.0
    @property
    def get_opacity(self): return self.opacity_activation(self._opacity)
    @property
    def get_rotation(self): return self.rotation_activation(self._rotation)
    @property
    def get_xyz(self): return self._xyz
    @property
    def get_features(self): return self._features_dc

# ==========================================
# 4. 训练主循环
# ==========================================
def train_stage4(iterations=3000):
    DATA_DIR = os.path.expanduser('~/Autonomous/trajectories_runs/run_4')
    INIT_PLY = os.path.expanduser('~/Autonomous/output/stage2_init/point_cloud.ply')
    OUTPUT_DIR = os.path.expanduser('~/Autonomous/output/stage4_train')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 加载数据
    print("Loading Training Data...")
    with open(os.path.join(DATA_DIR, 'transforms.json')) as f: meta = json.load(f)
    train_cameras = []
    # 跳过第0帧
    for frame in meta['frames'][1:]:
        img_path = os.path.join(DATA_DIR, frame['file_path'])
        if not os.path.exists(img_path): continue
        img_cv = cv2.imread(img_path)
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        gt_tensor = torch.tensor(img_cv / 255.0, dtype=torch.float32).permute(2, 0, 1).cuda()
        pose = np.array(frame['transform_matrix'], dtype=np.float32)
        train_cameras.append({
            'gt': gt_tensor, 'pose': pose,
            'fx': meta['fl_x'], 'fy': meta['fl_y'], 'cx': meta['cx'], 'cy': meta['cy'],
            'w': meta['w'], 'h': meta['h']
        })
    print(f"Loaded {len(train_cameras)} training frames.")

    # 2. 初始化
    if not os.path.exists(INIT_PLY):
        print(f"❌ Init PLY not found: {INIT_PLY}")
        return
    gaussians = GaussianModel(load_ply_start(INIT_PLY))
    
    # 3. 优化器
    lrs = {'xyz': 0.00016, 'features_dc': 0.0025, 'opacity': 0.05, 'scaling': 0.005, 'rotation': 0.001}
    optimizer = optim.Adam([
        {'params': [gaussians._xyz], 'lr': lrs['xyz'], "name": "xyz"},
        {'params': [gaussians._features_dc], 'lr': lrs['features_dc'], "name": "f_dc"},
        {'params': [gaussians._opacity], 'lr': lrs['opacity'], "name": "opacity"},
        {'params': [gaussians._scaling], 'lr': lrs['scaling'], "name": "scaling"},
        {'params': [gaussians._rotation], 'lr': lrs['rotation'], "name": "rotation"}
    ], lr=0.0, eps=1e-15)

    print(f"Starting Training for {iterations} iterations...")
    SH_C0 = 0.28209479177387814

    pbar = tqdm(range(1, iterations + 1))
    for step in pbar:
        # A. 选相机
        cam_idx = np.random.randint(len(train_cameras))
        view = train_cameras[cam_idx]
        gt_image = view['gt']
        
        c2w = view['pose']
        w2c = np.linalg.inv(c2w)
        viewmat = torch.tensor(w2c, dtype=torch.float32, device="cuda").unsqueeze(0)
        K = torch.tensor([[view['fx'], 0, view['cx']], [0, view['fy'], view['cy']], [0, 0, 1]], dtype=torch.float32, device="cuda").unsqueeze(0)
        
        # B. 前向 (保留乘法，确保颜色正确！)
        colors_rgb = gaussians.get_features * SH_C0
        
        # --- 关键修复：强制内存连续 (Contiguous) ---
        # gsplat v1.4 对非连续内存非常敏感，经过 View/Permute/Normalize 后必须重整
        means = gaussians.get_xyz.contiguous()
        quats = gaussians.get_rotation.contiguous()
        scales = gaussians.get_scaling.contiguous()
        opacities = gaussians.get_opacity.squeeze(-1).contiguous()
        colors = colors_rgb.contiguous()
        viewmat = viewmat.contiguous()
        K = K.contiguous()
        
        render_colors, _, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=view['w'],
            height=view['h'],
            packed=False,
            backgrounds=torch.tensor([0., 0., 0.], device="cuda").unsqueeze(0)
        )
        
        render_img = render_colors[0].permute(2, 0, 1)
        if render_img.shape[1] != gt_image.shape[1] or render_img.shape[2] != gt_image.shape[2]:
            render_img = F.interpolate(render_img.unsqueeze(0), size=(gt_image.shape[1], gt_image.shape[2]), mode='bilinear', align_corners=False).squeeze(0)

        # === 🛑 诊断探针 (Start) ===
        if step == 1: # 只在第一步检查
            print(f"\n[DIAGNOSIS] Step {step}")
            print(f"  GT Range: {gt_image.min():.4f} - {gt_image.max():.4f}")
            print(f"  Render Range: {render_img.min():.4f} - {render_img.max():.4f}")
            print(f"  Render Mean: {render_img.mean():.4f}")
            print(f"  Scale Mean: {gaussians.get_scaling.mean().item():.4f}")
            if render_img.max() == 0:
                print("  ❌ ALERT: Render is PURE BLACK!")
        # === 诊断探针 (End) ===
        
        # C. Loss
        Ll1 = torch.abs(render_img - gt_image).mean()
        Lssim = 1.0 - ssim(render_img.unsqueeze(0), gt_image.unsqueeze(0))
        loss = (1.0 - 0.2) * Ll1 + 0.2 * Lssim
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        if step % 10 == 0:
            pbar.set_postfix({'L1': f"{Ll1.item():.4f}", 'SSIM': f"{1.0-Lssim.item():.4f}"})
        if step % 500 == 0:
            save_debug_image(render_img, gt_image, step, OUTPUT_DIR)
        if step % 1000 == 0:
            save_checkpoint(gaussians, step, OUTPUT_DIR)

    print("\n✅ 训练完成！")

def save_debug_image(render, gt, step, out_dir):
    rend_np = render.detach().cpu().permute(1, 2, 0).numpy()
    gt_np = gt.detach().cpu().permute(1, 2, 0).numpy()
    rend_np = np.clip(rend_np * 255, 0, 255).astype(np.uint8)
    gt_np = np.clip(gt_np * 255, 0, 255).astype(np.uint8)
    if rend_np.shape != gt_np.shape: rend_np = cv2.resize(rend_np, (gt_np.shape[1], gt_np.shape[0]))
    concat = np.hstack([gt_np, rend_np])
    cv2.cvtColor(concat, cv2.COLOR_RGB2BGR, concat)
    cv2.imwrite(os.path.join(out_dir, f"train_step_{step:05d}.jpg"), concat)

def save_checkpoint(model, step, out_dir):
    xyz = model._xyz.detach().cpu().numpy()
    f_dc = model._features_dc.detach().cpu().numpy()
    opacity = model.get_opacity.detach().cpu().numpy()
    scale = model.get_scaling.detach().cpu().numpy()
    rotation = model.get_rotation.detach().cpu().numpy()
    
    save_path = os.path.join(out_dir, f"iteration_{step}.ply")
    save_ply_internal(save_path, xyz, f_dc, opacity, scale, rotation)
    print(f"Saved checkpoint: {save_path}")

if __name__ == "__main__":
    train_stage4(iterations=3000)