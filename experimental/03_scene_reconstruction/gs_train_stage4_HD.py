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

# --- 导入 gsplat ---
try:
    from gsplat import rasterization
    GSPLAT_AVAILABLE = True
    print("[System] gsplat v1.4.0 ready for HD training.")
except ImportError:
    print("❌ gsplat not found")
    exit()

# ==========================================
# 辅助函数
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
    mu1_sq = mu1.pow(2); mu2_sq = mu2.pow(2); mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
    C1 = 0.01 ** 2; C2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) + (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def load_ply_start(path):
    print(f"[Stage 4] Loading Init Model: {path}")
    with open(path, 'rb') as f:
        header = []
        while True:
            line = f.readline().decode().strip()
            header.append(line)
            if line == "end_header": break
        N = int([l for l in header if "element vertex" in l][0].split()[-1])
        dtype = [('x','f4'),('y','f4'),('z','f4'),('nx','f4'),('ny','f4'),('nz','f4'),
                 ('f_dc_0','f4'),('f_dc_1','f4'),('f_dc_2','f4'),('opacity','f4'),
                 ('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),
                 ('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4')]
        data = np.fromfile(f, dtype=dtype, count=N)
    return {
        'xyz': np.stack([data['x'], data['y'], data['z']], axis=1),
        'features_dc': np.stack([data['f_dc_0'], data['f_dc_1'], data['f_dc_2']], axis=1),
        'opacity': data['opacity'][:, None],
        'scaling': np.stack([data['scale_0'], data['scale_1'], data['scale_2']], axis=1),
        'rotation': np.stack([data['rot_0'], data['rot_1'], data['rot_2'], data['rot_3']], axis=1)
    }

def save_ply_internal(path, xyz, f_dc, opacity, scale, rotation):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    xyz = xyz.astype(np.float32); f_dc = f_dc.astype(np.float32)
    opacity = opacity.astype(np.float32); scale = scale.astype(np.float32); rotation = rotation.astype(np.float32)
    dtype = [('x','f4'),('y','f4'),('z','f4'),('nx','f4'),('ny','f4'),('nz','f4'),
             ('f_dc_0','f4'),('f_dc_1','f4'),('f_dc_2','f4'),('opacity','f4'),
             ('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),
             ('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4')]
    el = np.empty(xyz.shape[0], dtype=dtype)
    el['x'] = xyz[:,0]; el['y'] = xyz[:,1]; el['z'] = xyz[:,2]
    el['nx']=0; el['ny']=0; el['nz']=0
    el['f_dc_0']=f_dc[:,0]; el['f_dc_1']=f_dc[:,1]; el['f_dc_2']=f_dc[:,2]
    el['opacity'] = opacity.squeeze()
    el['scale_0']=scale[:,0]; el['scale_1']=scale[:,1]; el['scale_2']=scale[:,2]
    el['rot_0']=rotation[:,0]; el['rot_1']=rotation[:,1]; el['rot_2']=rotation[:,2]; el['rot_3']=rotation[:,3]
    with open(path, 'wb') as f:
        f.write(b"ply\n"); f.write(b"format binary_little_endian 1.0\n")
        f.write(f"element vertex {xyz.shape[0]}\n".encode())
        for n, _ in dtype: f.write(f"property float {n}\n".encode())
        f.write(b"end_header\n")
        el.tofile(f)

# ==========================================
# 3. 高斯模型类 (含修复后的致密化逻辑)
# ==========================================
class GaussianModel:
    def __init__(self, init_data):
        self._xyz = torch.tensor(init_data['xyz'], dtype=torch.float32, device="cuda")
        self._features_dc = torch.tensor(init_data['features_dc'], dtype=torch.float32, device="cuda")
        self._opacity = torch.tensor(init_data['opacity'], dtype=torch.float32, device="cuda")
        self._scaling = torch.tensor(init_data['scaling'], dtype=torch.float32, device="cuda")
        self._rotation = torch.tensor(init_data['rotation'], dtype=torch.float32, device="cuda")
        
        self.optimizer = None
        self.percent_dense = 0.01
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")

    @property
    def get_num_points(self): return self._xyz.shape[0]
    @property
    def get_scaling(self): return torch.exp(self._scaling)
    @property
    def get_opacity(self): return torch.sigmoid(self._opacity)
    @property
    def get_rotation(self): return F.normalize(self._rotation)
    @property
    def get_xyz(self): return self._xyz
    @property
    def get_features(self): return self._features_dc

    def training_setup(self, lr_scale=1.0):
        lrs = {'xyz': 0.00016 * lr_scale, 'f_dc': 0.0025, 'opacity': 0.05, 'scaling': 0.005, 'rotation': 0.001}
        self._xyz.requires_grad_(True); self._features_dc.requires_grad_(True)
        self._opacity.requires_grad_(True); self._scaling.requires_grad_(True); self._rotation.requires_grad_(True)
        self.optimizer = optim.Adam([
            {'params': [self._xyz], 'lr': lrs['xyz'], "name": "xyz"},
            {'params': [self._features_dc], 'lr': lrs['f_dc'], "name": "f_dc"},
            {'params': [self._opacity], 'lr': lrs['opacity'], "name": "opacity"},
            {'params': [self._scaling], 'lr': lrs['scaling'], "name": "scaling"},
            {'params': [self._rotation], 'lr': lrs['rotation'], "name": "rotation"}
        ], lr=0.0, eps=1e-15)

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        grad = viewspace_point_tensor.grad
        if grad.dim() == 3: grad = grad[0]
        self.xyz_gradient_accum[update_filter] += torch.norm(grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        
        # 记录初始点数
        n_init = grads.shape[0]

        # --- Clone ---
        # 使用 n_init 范围内的 scaling 来判断
        scaling_init = self.get_scaling[:n_init]
        
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= max_grad, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask, torch.max(scaling_init, dim=1).values <= self.percent_dense * extent)
        
        # 索引必须切片
        new_xyz = self._xyz[:n_init][selected_pts_mask]
        new_f_dc = self._features_dc[:n_init][selected_pts_mask]
        new_opac = self._opacity[:n_init][selected_pts_mask]
        new_scal = self._scaling[:n_init][selected_pts_mask]
        new_rot = self._rotation[:n_init][selected_pts_mask]
        
        self.densification_postfix(new_xyz, new_f_dc, new_opac, new_scal, new_rot)

        # --- Split ---
        # 重新获取(虽然 Clone 了但 n_init 范围内的 scaling 值没变，只是索引需要对齐)
        # 注意：Clone 后，self.get_scaling 变长了，但 grads 还是 n_init 长度
        scaling_init = self.get_scaling[:n_init]

        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= max_grad, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask, torch.max(scaling_init, dim=1).values > self.percent_dense * extent)
        
        # 修复：所有参数访问必须加 [:n_init]
        stds = scaling_init[selected_pts_mask].repeat(2,1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        
        new_xyz = self._xyz[:n_init][selected_pts_mask].repeat(2, 1) + samples * 0.2
        new_f_dc = self._features_dc[:n_init][selected_pts_mask].repeat(2, 1)
        new_opac = self._opacity[:n_init][selected_pts_mask].repeat(2, 1)
        new_scal = self._scaling[:n_init][selected_pts_mask].repeat(2, 1) - np.log(1.6)
        new_rot = self._rotation[:n_init][selected_pts_mask].repeat(2, 1)
        
        self.densification_postfix(new_xyz, new_f_dc, new_opac, new_scal, new_rot)
        
        # Prune (Split Parent)
        # Mask 是针对 n_init 的，需要补全长度
        n_current = self.get_num_points
        n_extras = n_current - n_init
        prune_filter = torch.cat((selected_pts_mask, torch.zeros(n_extras, device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

        # Prune (Opacity)
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def densification_postfix(self, new_xyz, new_f_dc, new_opac, new_scal, new_rot):
        d = {"xyz": new_xyz, "f_dc": new_f_dc, "opacity": new_opac, "scaling": new_scal, "rotation": new_rot}
        
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(d[group["name"]])), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(d[group["name"]])), dim=0)
                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], d[group["name"]].requires_grad_(True)), dim=0))
                self.optimizer.state[group["params"][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], d[group["name"]].requires_grad_(True)), dim=0))
        
        self._xyz = self.optimizer.param_groups[0]["params"][0]
        self._features_dc = self.optimizer.param_groups[1]["params"][0]
        self._opacity = self.optimizer.param_groups[2]["params"][0]
        self._scaling = self.optimizer.param_groups[3]["params"][0]
        self._rotation = self.optimizer.param_groups[4]["params"][0]
        
        self.xyz_gradient_accum = torch.zeros((self.get_num_points, 1), device="cuda")
        self.denom = torch.zeros((self.get_num_points, 1), device="cuda")

    def prune_points(self, mask):
        valid_mask = ~mask
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][valid_mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][valid_mask]
                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][valid_mask].requires_grad_(True)))
                self.optimizer.state[group["params"][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter((group["params"][0][valid_mask].requires_grad_(True)))
            optimizable_tensors[group["name"]] = group["params"][0]

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self.xyz_gradient_accum = torch.zeros((self.get_num_points, 1), device="cuda")
        self.denom = torch.zeros((self.get_num_points, 1), device="cuda")

# ==========================================
# 4. 训练主循环 (HD)
# ==========================================
def train_stage4_HD(iterations=4000):
    DATA_DIR = os.path.expanduser('~/Autonomous/trajectories_runs/run_4')
    INIT_PLY = os.path.expanduser('~/Autonomous/output/stage2_init/point_cloud.ply')
    OUTPUT_DIR = os.path.expanduser('~/Autonomous/output/stage4_dense_train')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading Training Data...")
    with open(os.path.join(DATA_DIR, 'transforms.json')) as f: meta = json.load(f)
    train_cameras = []
    for frame in meta['frames'][1:]:
        img_path = os.path.join(DATA_DIR, frame['file_path'])
        if not os.path.exists(img_path): continue
        img_cv = cv2.imread(img_path); img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        gt_tensor = torch.tensor(img_cv / 255.0, dtype=torch.float32).permute(2, 0, 1).cuda()
        pose = np.array(frame['transform_matrix'], dtype=np.float32)
        train_cameras.append({'gt': gt_tensor, 'pose': pose,
            'fx': meta['fl_x'], 'fy': meta['fl_y'], 'cx': meta['cx'], 'cy': meta['cy'], 'w': meta['w'], 'h': meta['h']})
    print(f"Loaded {len(train_cameras)} frames.")

    gaussians = GaussianModel(load_ply_start(INIT_PLY))
    gaussians.training_setup()

    print(f"Starting HD Training (Init: {gaussians.get_num_points} pts)...")
    SH_C0 = 0.28209479177387814

    pbar = tqdm(range(1, iterations + 1))
    for step in pbar:
        cam_idx = np.random.randint(len(train_cameras)); view = train_cameras[cam_idx]
        
        c2w = view['pose']; w2c = np.linalg.inv(c2w)
        viewmat = torch.tensor(w2c, dtype=torch.float32, device="cuda").unsqueeze(0)
        K = torch.tensor([[view['fx'], 0, view['cx']], [0, view['fy'], view['cy']], [0, 0, 1]], dtype=torch.float32, device="cuda").unsqueeze(0)
        
        means = gaussians.get_xyz.contiguous()
        quats = gaussians.get_rotation.contiguous()
        scales = gaussians.get_scaling.contiguous()
        opacities = gaussians.get_opacity.squeeze(-1).contiguous()
        colors = (gaussians.get_features * SH_C0).contiguous()
        viewmat = viewmat.contiguous(); K = K.contiguous()

        # Render
        render_colors, _, info = rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
            viewmats=viewmat, Ks=K, width=view['w'], height=view['h'], packed=False,
            backgrounds=torch.tensor([0.,0.,0.], device="cuda").unsqueeze(0),
        )
        
        means2d = info['means2d']
        means2d.retain_grad()

        render_img = render_colors[0].permute(2, 0, 1)
        gt_image = view['gt']
        if render_img.shape[1] != gt_image.shape[1] or render_img.shape[2] != gt_image.shape[2]:
            render_img = F.interpolate(render_img.unsqueeze(0), size=(gt_image.shape[1], gt_image.shape[2]), mode='bilinear', align_corners=False).squeeze(0)

        loss = (1.0 - 0.2) * torch.abs(render_img - gt_image).mean() + 0.2 * (1.0 - ssim(render_img.unsqueeze(0), gt_image.unsqueeze(0)))
        loss.backward()

        with torch.no_grad():
            radii = info['radii']; 
            if radii.dim() == 2: radii = radii[0]
            gaussians.add_densification_stats(means2d, radii > 0)

            # Densify (Low Threshold: 0.000002)
            if step % 500 == 0 and step < iterations - 500:
                gaussians.densify_and_prune(max_grad=0.000002, min_opacity=0.01, extent=100.0, max_screen_size=20)
                gaussians.xyz_gradient_accum.zero_(); gaussians.denom.zero_()

        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad()
        
        if step % 10 == 0: pbar.set_postfix({'L1': f"{loss.item():.4f}", 'Pts': f"{gaussians.get_num_points}"})
        if step % 500 == 0: save_debug_image(render_img, gt_image, step, OUTPUT_DIR)
        if step % 2000 == 0 or step == iterations: save_checkpoint(gaussians, step, OUTPUT_DIR)

    print(f"✅ HD训练完成！最终点云: {gaussians.get_num_points}")

def save_debug_image(render, gt, step, out_dir):
    rend_np = render.detach().cpu().permute(1, 2, 0).numpy(); gt_np = gt.detach().cpu().permute(1, 2, 0).numpy()
    rend_np = np.clip(rend_np*255,0,255).astype(np.uint8); gt_np = np.clip(gt_np*255,0,255).astype(np.uint8)
    if rend_np.shape != gt_np.shape: rend_np = cv2.resize(rend_np, (gt_np.shape[1], gt_np.shape[0]))
    cv2.imwrite(os.path.join(out_dir, f"dense_step_{step:05d}.jpg"), cv2.cvtColor(np.hstack([gt_np, rend_np]), cv2.COLOR_RGB2BGR))

def save_checkpoint(model, step, out_dir):
    save_path = os.path.join(out_dir, f"dense_iteration_{step}.ply")
    save_ply_internal(save_path, model._xyz.detach().cpu().numpy(), model._features_dc.detach().cpu().numpy(),
                      model.get_opacity.detach().cpu().numpy(), model.get_scaling.detach().cpu().numpy(), model.get_rotation.detach().cpu().numpy())
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    train_stage4_HD(iterations=4000)