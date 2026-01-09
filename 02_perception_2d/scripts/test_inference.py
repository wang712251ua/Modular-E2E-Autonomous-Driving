from ultralytics import YOLO
import cv2
import glob
import os

# ================= 配置 =================
# 模型路径 (确保是你刚才 fine-tune 后的 best.pt)
MODEL_PATH = "carla_yolo_project/run_daniel_data_finetune/weights/best.pt"
# 验证集路径 (自动适配 png 和 jpg)
IMAGE_DIR = "/home/ubuntu/Autonomous/data/dataset_yolo_clean/val/images"
# =======================================

def main():
    print(f"🚀 开始测试模型: {MODEL_PATH}")
    
    # 1. 检查模型是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 错误：找不到模型文件！请检查路径: {MODEL_PATH}")
        # 尝试回退到第一次训练的模型
        MODEL_PATH_ALT = "carla_yolo_project/run_daniel_data/weights/best.pt"
        if os.path.exists(MODEL_PATH_ALT):
            print(f"⚠️ 切换到备用模型: {MODEL_PATH_ALT}")
            model = YOLO(MODEL_PATH_ALT)
        else:
            return
    else:
        model = YOLO(MODEL_PATH)

    # 2. 寻找图片 (兼容 jpg 和 png)
    print(f"📂 正在从 {IMAGE_DIR} 寻找图片...")
    img_paths = glob.glob(os.path.join(IMAGE_DIR, "*.jpg")) + \
                glob.glob(os.path.join(IMAGE_DIR, "*.png"))
    
    if not img_paths:
        print(f"❌ 错误：在文件夹里没找到图片！")
        print(f"请确认目录是否存在: {os.path.exists(IMAGE_DIR)}")
        return

    # 只取前 5 张
    sample_images = img_paths[:5]
    print(f"✅ 找到 {len(img_paths)} 张图片，抽取前 {len(sample_images)} 张进行测试...")

    # 3. 推理并保存
    for i, img_path in enumerate(sample_images):
        print(f"[{i+1}/{len(sample_images)}] 处理: {os.path.basename(img_path)}")
        
        # 推理
        results = model(img_path, verbose=False)
        
        for r in results:
            im_array = r.plot()  # 画框
            
            # 保存到当前脚本运行的目录
            save_name = f"pred_result_{i}.jpg"
            cv2.imwrite(save_name, im_array)
            print(f"   -> 已保存: {os.path.abspath(save_name)}")

    print("\n🎉 测试完成！请查看当前目录下的 pred_result_*.jpg 图片。")

if __name__ == "__main__":
    main()