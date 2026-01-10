import os
import json
import shutil
import glob
import numpy as np
from tqdm import tqdm

# ================= 配置区域 =================
INPUT_DIR = "dataset_e2e_aggressive"   # 原始数据
OUTPUT_DIR = "dataset_e2e_smart_v2"    # 输出的新数据包

# 阈值设置
MIN_SPEED = 2.0         # 速度小于 2 km/h 视为静止
STEER_THRESH = 0.1      # 转向超过 0.1 视为有效动作 (必须保留)
MAX_STOP_FRAMES = 10    # 允许连续静止的最大帧数 (超过这个长度的静止片段会被剪掉)
# ===========================================

def main():
    if not os.path.exists(INPUT_DIR):
        print(f"❌ 找不到输入目录: {INPUT_DIR}")
        return

    # 1. 准备输出目录
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR) # 清空旧的清洗数据，防止编号冲突
    
    for subdir in ['images', 'controls', 'depths', 'radars']:
        os.makedirs(os.path.join(OUTPUT_DIR, subdir), exist_ok=True)
    
    print(f"🧹 启动智能序列清洗: {INPUT_DIR} -> {OUTPUT_DIR}")
    
    # 2. 读取所有数据并按文件名排序 (保证时序)
    print("📂 读取文件列表...")
    control_files = sorted(glob.glob(os.path.join(INPUT_DIR, "controls", "*.json")))
    
    if len(control_files) == 0:
        print("❌ 没有找到数据文件！")
        return

    # 3. 核心逻辑：标记需要保留的帧
    # 我们不直接删除，而是先在一个列表里标记 True/False
    keep_mask = []
    
    consecutive_stop_count = 0
    
    print("🧠 正在分析序列逻辑...")
    for c_path in tqdm(control_files):
        with open(c_path, 'r') as f:
            data = json.load(f)
        
        speed = data.get('speed', 0)
        steer = data.get('steer', 0)
        brake = data.get('brake', 0)
        
        # 判断当前帧是否属于"静止状态"
        # 逻辑：速度低 且 没有大幅度转向
        is_static = (speed < MIN_SPEED) and (abs(steer) < STEER_THRESH)
        
        if is_static:
            consecutive_stop_count += 1
        else:
            consecutive_stop_count = 0 # 一旦动了，计数器重置
            
        # 决策逻辑：
        # 1. 如果车在动 (count=0) -> 保留
        # 2. 如果车刚停下 (count <= 10) -> 保留 (为了让模型学习刹车过程)
        # 3. 如果车停了很久 (count > 10) -> 丢弃 (剪掉垃圾时间)
        if consecutive_stop_count <= MAX_STOP_FRAMES:
            keep_mask.append(True)
        else:
            keep_mask.append(False)

    # 4. 执行复制并重命名
    # 这一点至关重要：LSTM 需要连续的文件名 (frame_001, frame_002...)
    # 如果直接删中间的文件，文件名就不连续了。所以我们要"重写文件名"。
    
    new_frame_idx = 0
    kept_count = 0
    
    print(f"🚀 开始迁移数据 (预计保留率: {sum(keep_mask)/len(keep_mask)*100:.1f}%) ...")
    
    for i, should_keep in enumerate(tqdm(keep_mask)):
        if not should_keep:
            continue
            
        # 获取原始文件名
        original_ctrl_path = control_files[i]
        file_id = os.path.basename(original_ctrl_path).split('.')[0] # e.g., "000123"
        
        # 构建新的文件名 (连续编号)
        new_id = f"{new_frame_idx:06d}"
        
        # 定义所有可能的后缀
        extensions = {
            'images': '.jpg',
            'controls': '.json',
            'depths': '.png',
            'radars': '.json' # 假设雷达也是 json
        }
        
        # 复制所有相关文件
        for folder, ext in extensions.items():
            src = os.path.join(INPUT_DIR, folder, f"{file_id}{ext}")
            dst = os.path.join(OUTPUT_DIR, folder, f"{new_id}{ext}")
            
            if os.path.exists(src):
                shutil.copy(src, dst)
        
        new_frame_idx += 1
        kept_count += 1

    print("\n✅ 清洗完成！")
    print(f"📥 原始帧数: {len(control_files)}")
    print(f"📤 剩余帧数: {kept_count}")
    print(f"✂️ 剪掉了: {len(control_files) - kept_count} 帧垃圾静止数据")
    print(f"📂 新数据集路径: {OUTPUT_DIR}")
    
    # 自动生成 metadata
    with open(os.path.join(OUTPUT_DIR, "clean_info.txt"), "w") as f:
        f.write(f"Source: {INPUT_DIR}\n")
        f.write(f"Original: {len(control_files)}\n")
        f.write(f"Kept: {kept_count}\n")
        f.write("Logic: Seq Keep <= 10 static frames\n")

if __name__ == "__main__":
    main()