import os
import json
import pandas as pd
import io
from PIL import Image
from tqdm import tqdm
import glob

# ================= 配置 =================
RAW_DIR = "./raw_parquet"       
OUTPUT_DIR = "./dataset_final"  
MAX_FILES_TO_PROCESS = 20       # 处理 20 个文件
# =======================================

def main():
    print("🚀 开始解压 (RGBA -> RGB 修复版)...")
    
    parquet_files = glob.glob(f"{RAW_DIR}/**/*.parquet", recursive=True)
    parquet_files.sort()
    
    if not parquet_files:
        print(f"❌ 错误：在 {RAW_DIR} 下没找到 .parquet 文件！")
        return

    print(f"📄 找到 {len(parquet_files)} 个数据包，将处理前 {MAX_FILES_TO_PROCESS} 个...")

    for split in ['train', 'val']:
        os.makedirs(f"{OUTPUT_DIR}/{split}/images", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/{split}/labels", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/{split}/controls", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/{split}/poses", exist_ok=True)

    global_count = 0
    file_processed = 0

    for p_file in parquet_files:
        if file_processed >= MAX_FILES_TO_PROCESS: break
        
        print(f"[{file_processed+1}] 正在解压: {os.path.basename(p_file)} ...")
        df = pd.read_parquet(p_file)
        
        for idx, row in tqdm(df.iterrows(), total=len(df), unit="img"):
            
            split = 'train' if (global_count % 10 < 8) else 'val'
            save_root = f"{OUTPUT_DIR}/{split}"
            file_id = f"{global_count:07d}"

            try:
                # === 1. 读取图片数据 ===
                img_data = row['image_front']
                if isinstance(img_data, bytes):
                    image_bytes = img_data
                elif isinstance(img_data, dict) and 'bytes' in img_data:
                    image_bytes = img_data['bytes']
                elif hasattr(img_data, 'get'):
                    image_bytes = img_data.get('bytes')
                else:
                    image_bytes = dict(img_data)['bytes']

                # === 2. 打开图片并转换格式 ===
                image = Image.open(io.BytesIO(image_bytes))
                
                # ★★★ 关键修复：强制转换为 RGB 模式 ★★★
                # 这解决了 "cannot write mode RGBA as JPEG" 错误
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                
                image.save(f"{save_root}/images/{file_id}.jpg")
                
                # === 3. YOLO 标签 ===
                width, height = image.size
                boxes = row.get('boxes', [])
                classes = row.get('classes', [])
                
                if hasattr(boxes, 'tolist'): boxes = boxes.tolist()
                if hasattr(classes, 'tolist'): classes = classes.tolist()

                with open(f"{save_root}/labels/{file_id}.txt", "w") as f:
                    for i, box in enumerate(boxes):
                        if len(box) != 4: continue
                        cls_id = classes[i] if i < len(classes) else 0
                        
                        xmin, ymin, xmax, ymax = box
                        w, h = xmax - xmin, ymax - ymin
                        cx, cy = xmin + w/2, ymin + h/2
                        f.write(f"{cls_id} {cx/width:.6f} {cy/height:.6f} {w/width:.6f} {h/height:.6f}\n")

                # === 4. E2E 控制 ===
                map_name = row.get('map', row.get('town', 'Unknown'))
                control_data = {
                    "throttle": float(row.get('throttle', 0.0)),
                    "steer": float(row.get('steer', 0.0)),
                    "brake": float(row.get('brake', 0.0)),
                    "speed": float(row.get('speed', 0.0)),
                    "map": map_name
                }
                with open(f"{save_root}/controls/{file_id}.json", "w") as f:
                    json.dump(control_data, f)

                # === 5. Pose (NeRF) ===
                pose_data = {
                    "x": float(row.get('location_x', 0.0)),
                    "y": float(row.get('location_y', 0.0)),
                    "z": float(row.get('location_z', 0.0)),
                    "yaw": float(row.get('rotation_yaw', 0.0)),
                    "pitch": float(row.get('rotation_pitch', 0.0)),
                    "roll": float(row.get('rotation_roll', 0.0))
                }
                with open(f"{save_root}/poses/{file_id}.json", "w") as f:
                    json.dump(pose_data, f)

                global_count += 1

            except Exception as e:
                if global_count == 0:
                    print(f"⚠️ [警告] 首帧异常: {e}")
                continue
        
        file_processed += 1
        print(f"✅ 累计解压: {global_count} 帧")

    print(f"\n🎉 完美完成！共解压 {global_count} 帧。")
    print(f"数据存放于: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()