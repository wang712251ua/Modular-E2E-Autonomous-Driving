from ultralytics import YOLO
import os

# ================= 配置 =================
# 指向包含 dataset.yaml 的目录
DATASET_YAML = "/home/ubuntu/Autonomous/data/dataset_yolo_clean/dataset_split.yaml"

# =======================================

def main():
    print(f"🚀 启动 YOLO 训练...")
    print(f"配置文件路径: {DATASET_YAML}")
    
    if not os.path.exists(DATASET_YAML):
        print(f"❌ 错误：找不到 {DATASET_YAML}")
        print("请确保你执行了之前的 git clone 和整理命令。")
        return

    # 1. 加载预训练模型 (YOLOv8 nano 版本，速度最快)
    model = YOLO('yolov8n.pt') 

    # 2. 开始训练
    # epochs=20: 演示项目 20 轮足够收敛
    # imgsz=640: 标准大小
    # workers=2: 防止 AWS 内存溢出
    results = model.train(
        data=DATASET_YAML, 
        epochs=20, 
        imgsz=640, 
        batch=16, 
        workers=2,
        project='carla_yolo_project',
        name='run_daniel_data'
    )
    
    print("\n✅ 训练完成！")
    print(f"最佳模型保存在: carla_yolo_project/run_daniel_data/weights/best.pt")
    print("请将这个 best.pt 路径复制到 run_demo.py 中使用。")

if __name__ == "__main__":
    main()