import os
import json
import time
from datasets import load_dataset
from tqdm import tqdm

# ================= 最终配置 =================
OUTPUT_DIR = "./dataset_final"
TOTAL_TARGET = 30000      # 3万帧 (足够包含 Town01-Town05)
CHUNK_SIZE = 1000         # 1000帧连续 (50秒)，满足 E2E/NeRF
SKIP_SIZE_NORMAL = 5000   # 跳跃采样保证多样性
SKIP_SIZE_TOWN03 = 0      # Town03 不跳过
# ===========================================

def main():
    print(f"🚀 启动全栈数据采集 (YOLO + NeRF + E2E)...")
    
    # 强制清除可能存在的代理或镜像设置，确保 AWS 直连
    os.environ.pop("HF_ENDPOINT", None)
    os.environ.pop("http_proxy", None)
    os.environ.pop("https_proxy", None)
    print("🌍 网络模式: AWS 直连 HuggingFace (无代理/无镜像)")

    # 创建目录
    for split in ['train', 'val']:
        os.makedirs(f"{OUTPUT_DIR}/{split}/images", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/{split}/labels", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/{split}/controls", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/{split}/poses", exist_ok=True)

    print("⏳ 正在解析数据集索引... (这一步可能需要 1-2 分钟，请耐心等待，不是卡死！)")
    
    try:
        # 增加 trust_remote_code=True 以防万一
        ds = load_dataset("immanuelpeter/carla-autopilot-multimodal-dataset", split="train", streaming=True)
    except Exception as e:
        print(f"\n❌ 连接失败: {e}")
        print("提示: 可能是 HuggingFace 瞬时波动，建议等 1 分钟后重试。")
        return

    count = 0
    skipped_counter = 0
    is_skipping = False
    current_chunk_count = 0
    chunk_index = 0
    stats = {"Town03": 0, "Others": 0}

    print("📦 索引解析完成，开始下载数据流...")
    
    # 进度条
    pbar = tqdm(total=TOTAL_TARGET, unit="img", desc="下载进度")

    for i, sample in enumerate(ds):
        if count >= TOTAL_TARGET: break

        # 地图判断
        map_name = sample.get("map", sample.get("town", "Unknown"))
        is_town03 = "Town03" in map_name

        # --- 跳跃逻辑 ---
        if is_skipping:
            # 遇到 Town03 立即停止跳跃，贪婪抓取
            if is_town03 and stats["Town03"] < 10000:
                is_skipping = False
                skipped_counter = 0
                current_chunk_count = 0
                pbar.set_description(f"🔥 正在捕获 Town03")
            else:
                skipped_counter += 1
                if skipped_counter >= SKIP_SIZE_NORMAL:
                    is_skipping = False
                    skipped_counter = 0
                    current_chunk_count = 0
                    pbar.set_description(f"下载中")
                continue 

        # --- 保存逻辑 ---
        # 每 5 个 chunk，第 5 个进验证集
        split = 'val' if (chunk_index % 5 == 4) else 'train'
        save_root = f"{OUTPUT_DIR}/{split}"
        file_id = f"{i:06d}"

        try:
            # 1. 保存图片
            img = sample["image_front"]
            img.save(f"{save_root}/images/{file_id}.jpg")
            
            # 2. 保存 YOLO 标签
            width, height = img.size
            boxes = sample.get("boxes", [])
            classes = sample.get("classes", [])
            with open(f"{save_root}/labels/{file_id}.txt", "w") as f:
                for idx, box in enumerate(boxes):
                    if len(box) != 4: continue
                    # 保留原始类别 ID (通常 0=Car, 4=Pedestrian, 18=Light)
                    cls_id = classes[idx] if idx < len(classes) else 0
                    
                    xmin, ymin, xmax, ymax = box
                    w, h = xmax - xmin, ymax - ymin
                    cx, cy = xmin + w/2, ymin + h/2
                    f.write(f"{cls_id} {cx/width:.6f} {cy/height:.6f} {w/width:.6f} {h/height:.6f}\n")

            # 3. E2E 控制信号 (含时间戳和地图名)
            control_data = {
                "throttle": sample.get("throttle", 0.0), 
                "steer": sample.get("steer", 0.0), 
                "brake": sample.get("brake", 0.0), 
                "speed": sample.get("speed", 0.0),
                "map": map_name,
                "timestamp": sample.get("timestamp", float(count)*0.05)
            }
            with open(f"{save_root}/controls/{file_id}.json", "w") as f: json.dump(control_data, f)
            
            # 4. NeRF Pose (含位置和旋转)
            pose_data = {
                "x": sample.get("location_x", 0.0), 
                "y": sample.get("location_y", 0.0), 
                "z": sample.get("location_z", 0.0), 
                "yaw": sample.get("rotation_yaw", 0.0),
                "pitch": sample.get("rotation_pitch", 0.0),
                "roll": sample.get("rotation_roll", 0.0)
            }
            with open(f"{save_root}/poses/{file_id}.json", "w") as f: json.dump(pose_data, f)

            # 更新计数
            count += 1
            current_chunk_count += 1
            if is_town03: stats["Town03"] += 1
            else: stats["Others"] += 1
            
            pbar.update(1)

            # Chunk 结束
            if current_chunk_count >= CHUNK_SIZE:
                is_skipping = True
                chunk_index += 1

        except Exception as e:
            continue
            
    pbar.close()
    print(f"\n🎉 任务完成！")
    print(f"📊 统计: Town03: {stats['Town03']} 帧 | 其他地图: {stats['Others']} 帧")
    print(f"📂 数据位置: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()