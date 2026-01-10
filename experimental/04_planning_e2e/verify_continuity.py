import cv2
import os
import glob
import sys

# ================= ✂️ 裁剪配置 ✂️ =================
IMAGE_DIR = "dataset_e2e_aggressive/images"  # 你的数据目录
OUTPUT_VIDEO = "check_episode.mp4"         # 输出视频名
FPS = 20

# ★ 在这里设置你想检查的片段 (设为 None 则表示"最开始"或"最末尾")
# 例如: 检查第 1 回合 (0~1999) -> START="000000.jpg", END="001999.jpg"
# 例如: 检查第 2 回合 (2000~3999) -> START="002000.jpg", END="003999.jpg"
START_FILE = "000000.jpg" 
END_FILE   = "001999.jpg"
# =================================================

def main():
    print(f"🚀 开始制作片段视频: {OUTPUT_VIDEO} ...")
    
    # 1. 获取所有图片并排序
    # 注意：glob 返回的路径包含文件夹前缀，排序是关键
    all_images = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))
    
    if not all_images:
        print(f"❌ 错误：在 {IMAGE_DIR} 没有找到图片！")
        return

    print(f"📂 文件夹内总共有 {len(all_images)} 帧图片。")

    # 2. 寻找截取点
    start_idx = 0
    end_idx = len(all_images)

    # 查找开始位置
    if START_FILE:
        search_path = os.path.join(IMAGE_DIR, START_FILE)
        if search_path in all_images:
            start_idx = all_images.index(search_path)
        else:
            print(f"⚠️ 警告: 找不到起始文件 {START_FILE}，将从头开始。")

    # 查找结束位置
    if END_FILE:
        search_path = os.path.join(IMAGE_DIR, END_FILE)
        if search_path in all_images:
            # +1 是为了包含结束那一帧
            end_idx = all_images.index(search_path) + 1
        else:
            print(f"⚠️ 警告: 找不到结束文件 {END_FILE}，将一直处理到最后。")

    # 3. 截取列表
    target_images = all_images[start_idx:end_idx]
    
    if not target_images:
        print("❌ 错误：截取范围为空！请检查文件名是否正确。")
        return

    print(f"✂️  截取范围: {start_idx} -> {end_idx}")
    print(f"🎞️  即将处理: {len(target_images)} 帧 (约 {len(target_images)/FPS:.1f} 秒)")

    # 4. 初始化视频写入器
    first_frame = cv2.imread(target_images[0])
    if first_frame is None:
        print("❌ 无法读取第一帧图片！")
        return
        
    height, width, _ = first_frame.shape
    size = (width, height)
    out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), FPS, size)

    # 5. 写入循环
    for i, img_path in enumerate(target_images):
        img = cv2.imread(img_path)
        if img is None:
            print(f"跳过损坏图片: {img_path}")
            continue
            
        out.write(img)
        
        # 显示进度
        if i % 100 == 0:
            print(f"\r进度: {i}/{len(target_images)}", end="")

    out.release()
    print(f"\n\n✅ 视频生成完毕！请下载 {OUTPUT_VIDEO} 查看。")

if __name__ == "__main__":
    main()
