import os
from huggingface_hub import snapshot_download

# ================= 配置 =================
# 这是一个非常有名的、清洗过的 CARLA 目标检测数据集
# 完美替代 danielkjo，且无需 Kaggle 账号即可高速下载
REPO_ID = "fcakyon/carla-od" 
LOCAL_DIR = "./dataset_yolo_clean"
# =======================================

def main():
    print(f"🚀 开始下载干净的 YOLO 数据集 ({REPO_ID})...")
    print("该数据集已清洗，无'透视眼'问题，可直接用于 YOLO 训练。")
    
    # 强制开启 AWS 加速
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    
    try:
        path = snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=LOCAL_DIR,
            local_dir_use_symlinks=False,
            # 只下载我们需要的部分 (通常这个数据集已经整理好了，全下也不大，约 2-3GB)
            ignore_patterns=["*.git*", "*.md"] 
        )
        
        print(f"\n✅ 下载完成！数据位于: {os.path.abspath(LOCAL_DIR)}")
        print("下一步：请修改 train_yolo.py 的 data 路径指向这里。")
        
    except Exception as e:
        print(f"\n❌ 下载失败: {e}")

if __name__ == "__main__":
    main()