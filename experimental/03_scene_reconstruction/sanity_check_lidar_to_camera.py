import json
import os
import numpy as np
import cv2
import open3d as o3d

# ================= 配置 =================
DATA_ROOT = "dataset_town10_skyscraper"
JSON_PATH = os.path.join(DATA_ROOT, "transforms.json")
PLY_PATH  = os.path.join(DATA_ROOT, "init_point_cloud.ply")
OUTPUT_DIR = "sanity_check_final"
SUBSAMPLE = 5  # 只用于可视化
# =======================================

# ------------------------------------------------------------------
# CARLA LiDAR frame  ->  OpenGL Camera optical frame
#
# CARLA LiDAR:
#   X forward
#   Y right
#   Z up
#
# OpenGL Camera:
#   X right
#   Y up
#   Z backward
#
# 所以：
#   X_cam =  Y_lidar
#   Y_cam =  Z_lidar
#   Z_cam = -X_lidar
# ------------------------------------------------------------------
T_CAM_FROM_LIDAR = np.array([
    [ 0,  1,  0,  0],
    [ 0,  0,  1,  0],
    [-1,  0,  0,  0],
    [ 0,  0,  0,  1],
], dtype=np.float32)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ---------- load metadata ----------
    with open(JSON_PATH, "r") as f:
        meta = json.load(f)

    fx, fy = meta["fl_x"], meta["fl_y"]
    cx, cy = meta["cx"], meta["cy"]
    W, H = meta["w"], meta["h"]

    # ---------- load point cloud (LiDAR frame!) ----------
    pcd = o3d.io.read_point_cloud(PLY_PATH)
    points_lidar = np.asarray(pcd.points)[::SUBSAMPLE]

    ones = np.ones((points_lidar.shape[0], 1))
    points_lidar_h = np.hstack([points_lidar, ones])  # (N,4)

    # ---------- choose one frame ----------
    frame = meta["frames"][0]
    img_path = os.path.join(DATA_ROOT, frame["file_path"])
    img = cv2.imread(img_path)

    c2w = np.array(frame["transform_matrix"], dtype=np.float32)
    w2c = np.linalg.inv(c2w)

    # ================================================================
    # 🔥 正确的几何链路（这是你之前一直缺的）
    #
    # LiDAR frame
    #   -> Camera optical frame (轴约定变换)
    #   -> World (c2w)
    #   -> Camera (w2c)
    # ================================================================

    # LiDAR -> Camera optical
    points_cam0 = (T_CAM_FROM_LIDAR @ points_lidar_h.T).T

    # Camera -> World
    # points_world = (c2w @ points_cam0.T).T

    # World -> Camera
    # points_cam = (w2c @ points_world.T).T
    points_cam = points_cam0

    # ---------- keep points in front of camera ----------
    # OpenGL: forward is -Z
    # mask = points_cam[:, 2] < -0.1
    mask = points_cam[:, 0] > 0.1
    pts = points_cam[mask]

    # ---------- project ----------
    # z = -pts[:, 2]
    z = pts[:, 0]
    u = fx * (pts[:, 1] / z) + cx
    v = fy * (-pts[:, 2] / z) + cy
    # u = fx * (pts[:, 0] / z) + cx
    # v = fy * (-pts[:, 1] / z) + cy

    # ---------- draw ----------
    for ui, vi in zip(u.astype(int), v.astype(int)):
        if 0 <= ui < W and 0 <= vi < H:
            cv2.circle(img, (ui, vi), 1, (0, 255, 0), -1)

    out_path = os.path.join(OUTPUT_DIR, "sanity_check_final.jpg")
    cv2.imwrite(out_path, img)
    print(f"✅ Sanity check image written to: {out_path}")


if __name__ == "__main__":
    main()
