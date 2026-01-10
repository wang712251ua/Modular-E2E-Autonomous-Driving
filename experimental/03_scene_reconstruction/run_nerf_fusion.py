#!/usr/bin/env python
import torch
import numpy as np
import cv2
from pathlib import Path
import json # <--- 新增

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
GS_CONFIG_PATH = "./output/gs_model/run_04_TEST_PLAN_C/run_4/splatfacto/2025-11-12_171412/config.yml"

# (B) 输入的JSON文件 (来自 run_yolo.py)
BOXES_INPUT_PATH = "./boxes.json"

# (C) 测试图像路径:
TEST_IMAGE_PATH = "./trajectories_runs/run_4/sync/image_02/data/000000.png"

# (D) 输出图像路径:
OUTPUT_IMAGE_PATH = "./fusion_output.png"

# (E) 要测试的帧索引 (与测试图像对应)
FRAME_INDEX_TO_TEST = 0

# -----------------------------------------------

def run_fusion():
    print(f"--- 步骤 1/4: 加载 Gaussian Splatting (GS) 模型 (nerf_env) ---")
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

    print(f"\n--- 步骤 2/4: 生成 3D 深度图 ---")
    # 从数据加载器中获取我们想要测试的那个相机（帧 0）
    camera = pipeline.datamanager.train_dataset.cameras[FRAME_INDEX_TO_TEST].to(pipeline.device)
    
    # 使用GS模型渲染该相机的【深度图】
    with torch.no_grad():
        outputs = gs_model.get_outputs_for_camera(camera)
    
    # 将深度图从GPU转到CPU，并转换为 numpy 数组
    depth_map = outputs['depth'].cpu().squeeze().numpy()
    print(f"  已生成深度图 (尺寸: {depth_map.shape})。")

    print(f"\n--- 步骤 3/4: 加载 2D 检测结果 ---")
    print(f"  文件: {BOXES_INPUT_PATH}")
    if not Path(BOXES_INPUT_PATH).exists():
        print(f"  !! 错误: 找不到 {BOXES_INPUT_PATH}。")
        print(f"  !! 请先在 'dl_model_env' 环境中运行 'python run_yolo.py'")
        return
        
    # 加载用于YOLO的【彩色】图像 (用于绘制)
    color_image = cv2.imread(TEST_IMAGE_PATH)
    
    # 加载 JSON 边界框
    with open(BOXES_INPUT_PATH, 'r') as f:
        yolo_boxes = json.load(f)
    print(f"  加载了 {len(yolo_boxes)} 个边界框。")

    print(f"\n--- 步骤 4/4: 执行 2D/3D 融合 ---")
    
    # 遍历所有检测到的车辆
    for box in yolo_boxes:
        # 获取 2D 边界框坐标 (xyxy)
        x1, y1, x2, y2 = [int(i) for i in box]
        
        # 1. 从深度图中提取该 2D 框对应的深度区域
        depth_patch = depth_map[y1:y2, x1:x2]
        
        # 2. 计算该区域深度的中位数
        valid_depths = depth_patch[depth_patch > 0]
        if len(valid_depths) == 0:
            continue # 这个框里没有有效的深度信息
            
        median_depth_meters = np.median(valid_depths)
        
        result_text = f"深度: {median_depth_meters:.2f} 米"
        print(f"  [融合结果] 车辆在 [{x1}, {y1}] 处, {result_text}")

        # 3. 将结果绘制到我们的彩色图像上
        cv2.rectangle(color_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.rectangle(color_image, (x1, y1 - 20), (x1 + 200, y1), (0, 255, 0), -1)
        cv2.putText(color_image, result_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # 保存最终的融合图像
    cv2.imwrite(OUTPUT_IMAGE_PATH, color_image)
    print(f"\n--- 🎉 融合完成 ---")
    print(f"  结果已保存到: {OUTPUT_IMAGE_PATH}")

if __name__ == "__main__":
    run_fusion()
