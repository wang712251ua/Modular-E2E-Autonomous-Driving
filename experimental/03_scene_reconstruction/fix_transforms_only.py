import json
import numpy as np
import copy
from pathlib import Path

# ===================== 配置 =====================
DATA_DIR = Path("dataset_town10_skyscraper")
INPUT_JSON  = DATA_DIR / "transforms.json"
OUTPUT_JSON = DATA_DIR / "transforms_cam.json"
# ==============================================


# ------------------------------------------------
# CARLA Actor frame  ->  Camera Optical frame
#
# CARLA Actor:
#   X forward
#   Y right
#   Z up
#
# Camera Optical (OpenCV / NeRF):
#   X right
#   Y down
#   Z forward
#
# 这个矩阵【只做轴变换，不做平移】
# ------------------------------------------------
T_OPTICAL_FROM_ACTOR = np.array([
    [ 0,  1,  0,  0],   # X_cam = Y_actor
    [ 0,  0, -1,  0],   # Y_cam = -Z_actor
    [ 1,  0,  0,  0],   # Z_cam = X_actor
    [ 0,  0,  0,  1],
], dtype=np.float32)


def main():
    print(f"📂 Reading: {INPUT_JSON}")
    with open(INPUT_JSON, "r") as f:
        data = json.load(f)

    data_out = copy.deepcopy(data)

    frames = data_out.get("frames", [])
    assert len(frames) > 0, "❌ transforms.json 中没有 frames"

    for i, frame in enumerate(frames):
        T_world_from_actor = np.array(frame["transform_matrix"], dtype=np.float32)

        # -------- 核心修正（右乘）--------
        # world_from_camera = world_from_actor @ optical_from_actor
        T_world_from_camera = T_world_from_actor @ T_OPTICAL_FROM_ACTOR

        frame["transform_matrix"] = T_world_from_camera.tolist()

        if i == 0:
            print("🔍 Example transform (frame 0):")
            print("Before:\n", T_world_from_actor)
            print("After:\n", T_world_from_camera)

    with open(OUTPUT_JSON, "w") as f:
        json.dump(data_out, f, indent=2)

    print(f"✅ Written fixed transforms to: {OUTPUT_JSON}")
    print("👉 接下来你可以：")
    print("   1) 备份原 transforms.json")
    print("   2) 将 transforms_cam.json 重命名为 transforms.json")
    print("   3) 重新运行 sanity_check_lidar_to_camera.py")


if __name__ == "__main__":
    main()
