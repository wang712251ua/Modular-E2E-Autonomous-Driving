import json
import numpy as np
import open3d as o3d

# 1. 读取点云中心
pcd = o3d.io.read_point_cloud("dataset_town10_skyscraper/sparse_pc.ply")
pts = np.asarray(pcd.points)
pcd_center = np.mean(pts, axis=0)
pcd_range = np.max(pts, axis=0) - np.min(pts, axis=0)

# 2. 读取相机中心
with open("dataset_town10_skyscraper/transforms.json", "r") as f:
    data = json.load(f)
cam_positions = []
for f in data["frames"]:
    mat = np.array(f["transform_matrix"])
    cam_positions.append(mat[:3, 3]) # 提取平移向量
cam_center = np.mean(cam_positions, axis=0)

print(f"📊 --- 诊断报告 ---")
print(f"点云中心坐标: {pcd_center}")
print(f"相机中心坐标: {cam_center}")
print(f"坐标偏移距离: {np.linalg.norm(pcd_center - cam_center):.2f} 米")
print(f"点云尺寸范围: {pcd_range}")
if np.linalg.norm(pcd_center - cam_center) > 100:
    print("❌ 严重警告：点云和相机距离太远！GS 无法初始化。")
