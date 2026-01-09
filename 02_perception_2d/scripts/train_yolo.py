from ultralytics import YOLO

# 指向你刚才训练好的 best.pt
# 确保这个路径是对的
MODEL_PATH = "carla_yolo_project/run_daniel_data/weights/best.pt" 
DATASET_YAML = "/home/ubuntu/Autonomous/data/dataset_yolo_clean/dataset_split.yaml"

def main():
    print(f"🚀 加载已训练模型: {MODEL_PATH}")
    print("开始追加训练 (Fine-tuning)...")

    # 1. 加载刚才练好的模型
    model = YOLO(MODEL_PATH) 

    # 2. 开始新一轮训练
    # 注意：这里去掉了 resume=True
    # epochs=30：表示我们在现有基础上，再练 30 轮（相当于总共 50 轮）
    results = model.train(
        data=DATASET_YAML, 
        epochs=30,      # <--- 新增的训练轮数
        imgsz=640, 
        batch=16, 
        workers=2,
        project='carla_yolo_project',
        name='run_daniel_data_finetune' # <--- 换个名字，防止覆盖
    )
    
    print("\n✅ 追加训练完成！")
    print(f"最终模型保存在: carla_yolo_project/run_daniel_data_finetune/weights/best.pt")

if __name__ == "__main__":
    main()