import os
import json
import glob

# ================= 配置 =================
DATA_DIR = "dataset_my_e2e"
CONTROL_DIR = os.path.join(DATA_DIR, "controls")
POSE_DIR = os.path.join(DATA_DIR, "poses")
# =======================================

def main():
    print("🚀 开始提取 Pose 数据...")
    os.makedirs(POSE_DIR, exist_ok=True)
    
    json_files = glob.glob(os.path.join(CONTROL_DIR, "*.json"))
    
    count = 0
    for json_file in json_files:
        filename = os.path.basename(json_file)
        
        with open(json_file, 'r') as f:
            data = json.load(f)
            
        # 提取 Pose 相关字段
        # 注意：collect_e2e_nerf.py 里把它们存为了 x, y, z, pitch...
        if 'x' not in data:
            continue
            
        pose_data = {
            "x": data['x'],
            "y": data['y'],
            "z": data['z'],
            "pitch": data['pitch'],
            "yaw": data['yaw'],
            "roll": data['roll']
        }
        
        # 写入 poses 文件夹
        with open(os.path.join(POSE_DIR, filename), 'w') as f:
            json.dump(pose_data, f)
            
        count += 1
        
    print(f"✅ 提取完成！共生成 {count} 个 Pose 文件。")

if __name__ == "__main__":
    main()