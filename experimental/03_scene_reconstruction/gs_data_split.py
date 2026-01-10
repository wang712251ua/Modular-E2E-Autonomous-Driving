import json
import os

# --- 配置 ---
data_dir = "dataset_town10_skyscraper"
json_path = os.path.join(data_dir, "transforms.json")
limit_frames = 950
split_idx = 850

with open(json_path, "r") as f:
    data = json.load(f)

# 1. 截断数据：只取前 950 帧
original_frames = data["frames"][:limit_frames]
new_frames = []

print(f"🚀 [GS 阶段] 开始图像重命名。目标: {limit_frames} 帧")

for i, frame in enumerate(original_frames):
    # 后缀逻辑：文件名必须含 train 或 eval
    target_suffix = "_train" if i < split_idx else "_eval"
    target_split = "train" if i < split_idx else "test"
    
    old_rel_img = frame["file_path"]
    ext = os.path.splitext(old_rel_img)[1]
    
    # 剥离可能已存在的后缀，防止重复累加
    base_name = old_rel_img.replace("_train", "").replace("_eval", "").replace(ext, "")
    new_rel_img = f"{base_name}{target_suffix}{ext}"
    
    old_abs_img = os.path.join(data_dir, old_rel_img)
    new_abs_img = os.path.join(data_dir, new_rel_img)
    
    # 物理重命名 (仅当新名不存在且旧名存在时)
    if not os.path.exists(new_abs_img) and os.path.exists(old_abs_img):
        os.rename(old_abs_img, new_abs_img)
    
    # 更新 JSON 路径和标签
    frame["file_path"] = new_rel_img
    frame["split"] = target_split
    new_frames.append(frame)

# 2. 写回 JSON
data["frames"] = new_frames
with open(json_path, "w") as f:
    json.dump(data, f, indent=4)

print(f"✅ GS 数据准备完成。")
print(f"训练帧: {split_idx} | 验证帧: {len(new_frames) - split_idx}")