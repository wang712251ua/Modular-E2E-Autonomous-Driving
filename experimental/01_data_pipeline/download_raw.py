import os
from huggingface_hub import snapshot_download

# ================= 配置 =================
REPO_ID = "immanuelpeter/carla-autopilot-multimodal-dataset"
LOCAL_DIR = "raw_parquet"
# 只下载前 3 个数据块 (约 15GB)，包含 train-0000 到 train-0002 开头的文件
ALLOW_PATTERNS = [
    "data/train-0000*-of-*.parquet", 
    "data/train-0001*-of-*.parquet", 
    "data/train-0002*-of-*.parquet"
]
# =======================================

def main():
    print("🚀 启动 AWS 极速下载 (Python API 版)...")
    
    # 1. 强制开启加速开关 (这就不用你在终端 export 了)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    
    try:
        print(f"📥 正在下载 {REPO_ID} 的部分切片...")
        print("这可能需要几分钟，利用 AWS 带宽速度极快...")
        
        # 相当于 CLI 的 download 命令
        path = snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            allow_patterns=ALLOW_PATTERNS,
            local_dir=LOCAL_DIR,
            local_dir_use_symlinks=False, # 关键：直接下载文件，不要软链接
            # resume_download=True # 断点续传默认开启
        )
        
        print(f"\n✅ 下载成功！文件保存在: {path}")
        print("下一步：请运行 python unpack_data.py 进行解压。")
        
    except Exception as e:
        print(f"\n❌ 下载出错: {e}")
        print("提示：请检查 pip install hf_transfer 是否成功安装。")

if __name__ == "__main__":
    main()