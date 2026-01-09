import cv2
import os
import glob
import time

# ================= 配置 =================
# 指向你的图片目录
IMAGE_DIR = "dataset_town10_skyscraper/images"
# IMAGE_DIR = "../my_clean_scripts/demo_success_run_03"
FPS = 30  # 播放速度
# =======================================

def main():
    print(f"🚀 启动简易播放器...")
    
    # 1. 获取图片
    images = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))
    
    if not images:
        print("❌ 未找到图片")
        return

    print(f"找到 {len(images)} 帧。按 'Space' 暂停，按 'Q' 退出。")
    
    # 创建窗口 (允许调整大小)
    cv2.namedWindow("Dataset Replay", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Dataset Replay", 800, 600)

    idx = 0
    paused = False

    while idx < len(images):
        if not paused:
            img_path = images[idx]
            frame = cv2.imread(img_path)
            
            if frame is None:
                idx += 1
                continue

            # 在画面上打印帧号
            cv2.putText(frame, f"Frame: {idx}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow("Dataset Replay", frame)
            idx += 1

        # 键盘控制
        key = cv2.waitKey(int(1000/FPS)) & 0xFF
        
        if key == ord('q'): # 退出
            break
        elif key == ord(' '): # 暂停/继续
            paused = not paused
            
    cv2.destroyAllWindows()
    print("播放结束。")

if __name__ == "__main__":
    main()
