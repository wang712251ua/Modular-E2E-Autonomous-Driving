#!/usr/bin/env python
import torch
import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO

# 警告：必须在 (nerf_env) 环境中运行
try:
    from nerfstudio.utils.io import load_from_config
except ImportError:
    print("\n--- 错误 ---")
    print("无法导入 'nerfstudio'。")
    print("请确保您已激活正确的 conda 环境： conda activate nerf_env")
    print("------------\n")
    exit()

# --- 1. [!! 用户必须修改 !!] 设置您的模型路径 ---

# (A) GS模型 (步骤4):
#     这是我们刚刚训练成功的 'run_04_TEST_PLAN_C' 模型的 config.yml 路径
#     [cite: 7]
GS_CONFIG_PATH = "./output/gs_model/run_04_TEST_PLAN_C/run_4/splatfacto/2025-11-12_171412/config.yml"

# (B) YOLOv8模型 (步骤3):
#     根据您的要求，我们使用 last.pt (最后的模型)
#     !! 您必须将此路径替换为您的 last.pt 文件的【实际路径】!!
YOLO_MODEL_PATH = "./runs/detect/train/weights/last.pt" # <--- !! 修改这里 !!

# (C) 测试图像路径:
#     我们使用 run_4 中的第1帧数据（因为我们的GS模型是用前5帧训练的）
#     我们加载【彩色相机】(image_02) 用于YOLO检测
TEST_IMAGE_PATH = "./trajectories_runs/run_4/sync/image_02/data/000000.png"

# (D) 输出图像路径:
OUTPUT_IMAGE_PATH = "./fusion_output.png"

# (E) 要测试的帧索引 (与测试图像对应)
#    (0 对应 000000.png)
FRAME_INDEX_TO_TEST = 0

# -----------------------------------------------

def run_fusion():
    print(f"--- 步骤 1/5: 加载 YOLOv8 模型 ---")
    print(f"  路径: {YOLO_MODEL_PATH}")
    if not Path(YOLO_MODEL_PATH).exists():
        print(f"  !! 错误: 找不到 YOLO 模型。请检查 YOLO_MODEL_PATH 变量。")
        return
    # 加载 YOLO 模型
    yolo_model = YOLO(YOLO_MODEL_PATH)
    print("  YOLO 模型加载成功。")

    print(f"\n--- 步骤 2/5: 加载 Gaussian Splatting (GS) 模型 ---")
    print(f"  配置: {GS_CONFIG_PATH}")
    config_path = Path(GS_CONFIG_PATH)
    if not config_path.exists():
        print(f"  !! 错误: 找不到 GS 模型的 config.yml。请检查 GS_CONFIG_PATH 变量。")
        return
        
    # 从 config.yml 加载 nerfstudio 训练流程 (Pipeline)
    _, pipeline, _, _ = load_from_config(config_path)
    pipeline.eval() # 设置为评估模式
    gs_model = pipeline.model
    print("  GS 模型加载成功。")

    print(f"\n--- 步骤 3/5: 生成 3D 深度图 ---")
    # 从数据加载器中获取我们想要测试的那个相机（帧 0）
    # 注意：GS模型是用 image_00 (灰度) 训练的，但 image_00 和 image_02
    # 在您的 generate_traffic.py 中共享完全相同的位置和内参。
    # 我们可以安全地使用这个相机来生成深度图。
    camera = pipeline.datamanager.train_dataset.cameras[FRAME_INDEX_TO_TEST].to(pipeline.device)
    
    # 使用GS模型渲染该相机的【深度图】
    with torch.no_grad():
        outputs = gs_model.get_outputs_for_camera(camera)
    
    # 将深度图从GPU转到CPU，并转换为 numpy 数组
    depth_map = outputs['depth'].cpu().squeeze().numpy()
    # (可选) 将深度图可视化，以便调试
    # depth_normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
    # cv2.imwrite("depth_map_output.png", depth_normalized)
    print(f"  已生成深度图 (尺寸: {depth_map.shape})。")

    print(f"\n--- 步骤 4/5: 在彩色图像上运行 2D 检测 ---")
    print(f"  图像: {TEST_IMAGE_PATH}")
    if not Path(TEST_IMAGE_PATH).exists():
        print(f"  !! 错误: 找不到测试图像。请检查 TEST_IMAGE_PATH 变量。")
        return
        
    # 加载用于YOLO的【彩色】图像
    color_image = cv2.imread(TEST_IMAGE_PATH)
    
    # 运行 YOLO 检测
    # 我们只关心 'car' (class 0)
    results = yolo_model(color_image, classes=[0], conf=0.3)
    
    yolo_boxes = results[0].boxes
    print(f"  YOLO 检测到 {len(yolo_boxes)} 辆车。")

    print(f"\n--- 步骤 5/5: 执行 2D/3D 融合 ---")
    
    # 遍历所有检测到的车辆
    for box in yolo_boxes:
        # 获取 2D 边界框坐标
        x1, y1, x2, y2 = [int(i) for i in box.xyxy[0].cpu().numpy()]
        
        # 1. 从深度图中提取该 2D 框对应的深度区域
        depth_patch = depth_map[y1:y2, x1:x2]
        
        # 2. 计算该区域深度的中位数 (中位数比平均数更稳健，能抵抗异常值)
        #    我们过滤掉 0 值 (背景或无效深度)
        valid_depths = depth_patch[depth_patch > 0]
        if len(valid_depths) == 0:
            continue # 这个框里没有有效的深度信息
            
        median_depth_meters = np.median(valid_depths)
        
        result_text = f"深度: {median_depth_meters:.2f} 米"
        print(f"  [融合结果] 车辆在 [{x1}, {y1}] 处, {result_text}")

        # 3. 将结果绘制到我们的彩色图像上
        # 绘制边界框 (绿色)
        cv2.rectangle(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 绘制文本背景
        cv2.rectangle(color_image, (x1, y1 - 20), (x1 + 200, y1), (0, 255, 0), -1)
        # 绘制文本 (黑色)
        cv2.putText(color_image, result_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # 保存最终的融合图像
    cv2.imwrite(OUTPUT_IMAGE_PATH, color_image)
    print(f"\n--- 🎉 融合完成 ---")
    print(f"  结果已保存到: {OUTPUT_IMAGE_PATH}")

if __name__ == "__main__":
    run_fusion()