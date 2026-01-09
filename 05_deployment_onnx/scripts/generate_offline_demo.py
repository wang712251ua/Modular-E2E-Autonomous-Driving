import cv2
import numpy as np
import onnxruntime as ort
import os
from ultralytics import YOLO
from collections import deque

# ===================== 🔧 配置区域 =====================
# 模型路径
YOLO_ONNX_PATH = "carla_yolo_project/run_daniel_data_finetune/weights/yolov8n_best.onnx"
E2E_ONNX_PATH = "weights/best_e2e_final.onnx"

# 数据路径
IMAGE_DIR = "demo_success_run_03"
OUTPUT_VIDEO = "tesla_fsd_offline_demo.mp4"

# 帧范围
START_FRAME = 1
END_FRAME = 1500

# E2E 模型参数 (需与训练一致)
INPUT_SIZE = 224
SEQ_LEN = 5
NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
NORM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# =======================================================

def preprocess_e2e(img_bgr):
    """E2E 模型的图像预处理"""
    img = cv2.resize(img_bgr, (INPUT_SIZE, INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - NORM_MEAN) / NORM_STD
    img = np.transpose(img, (2, 0, 1)) # HWC -> CHW
    return img

def draw_ui(img, steer, throttle, brake, msg):
    """在图像上绘制仪表盘和状态信息"""
    h, w = img.shape[:2]
    
    # 1. 绘制左上角状态栏
    cv2.rectangle(img, (10, 10), (280, 100), (0, 0, 0), -1)
    cv2.putText(img, "AUTOPILOT: ACTIVE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(img, f"STATUS: {msg}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # 2. 绘制方向盘可视化 (底部中间)
    center_x, center_y = w // 2, h - 60
    # 绘制背景弧线
    cv2.ellipse(img, (center_x, center_y), (50, 50), 0, 180, 360, (255, 255, 255), 2)
    # 绘制指针
    angle = steer * 90  # 将 -1~1 映射到角度
    pt2_x = int(center_x + 50 * np.sin(np.radians(angle)))
    pt2_y = int(center_y - 50 * np.cos(np.radians(angle)))
    cv2.line(img, (center_x, center_y), (pt2_x, pt2_y), (0, 255, 255), 3)
    cv2.putText(img, "STEER", (center_x - 25, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 3. 绘制油门/刹车条 (右下角)
    # 油门 (绿色)
    cv2.rectangle(img, (w-120, h-80), (w-100, h-20), (50, 50, 50), -1)
    t_h = int(60 * throttle)
    cv2.rectangle(img, (w-120, h-20-t_h), (w-100, h-20), (0, 255, 0), -1)
    cv2.putText(img, "T", (w-115, h-90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # 刹车 (红色)
    cv2.rectangle(img, (w-80, h-80), (w-60, h-20), (50, 50, 50), -1)
    b_h = int(60 * brake)
    cv2.rectangle(img, (w-80, h-20-b_h), (w-60, h-20), (0, 0, 255), -1)
    cv2.putText(img, "B", (w-75, h-90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

def main():
    print("🚀 启动离线演示合成脚本...")

    # 加载模型
    # YOLO 使用 ultralytics 包装加载 ONNX，方便处理检测逻辑
    yolo_model = YOLO(YOLO_ONNX_PATH)
    # E2E 使用原始 ONNX Runtime
    e2e_session = ort.InferenceSession(E2E_ONNX_PATH, providers=['CPUExecutionProvider'])
    e2e_input_name = e2e_session.get_inputs()[0].name

    # 准备视频写入
    first_img_path = os.path.join(IMAGE_DIR, f"{START_FRAME:06d}.jpg")
    first_img = cv2.imread(first_img_path)
    h, w, _ = first_img.shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 20.0, (w, h))

    frame_buffer = deque(maxlen=SEQ_LEN)
    
    print(f"🎬 开始处理帧 {START_FRAME} 到 {END_FRAME}...")

    for i in range(START_FRAME, END_FRAME + 1):
        img_path = os.path.join(IMAGE_DIR, f"{i:06d}.jpg")
        img = cv2.imread(img_path)
        if img is None: continue

        display_img = img.copy()
        
        # 1. YOLO 检测
        # ===================== 修改后的 YOLO 检测部分 =====================
        results = yolo_model(img, verbose=False)[0]
        has_vehicle = False
        
        # 定义你想显示的类别和对应的颜色 (B, G, R)

        CLASS_CONFIG = {
            0: ("VEHICLE", (0, 0, 255)),      # 红色
            1: ("BIKE", (0, 165, 255)),       # 橙色
            2: ("MOTORBIKE", (0, 165, 255)),  # 橙色
            3: ("TRAFFIC_LIGHT", (0, 255, 255)), # 黄色
            4: ("TRAFFIC_SIGN", (255, 0, 255))   # 紫色
        }
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            
            if cls_id in CLASS_CONFIG and conf > 0.25:
                label, color = CLASS_CONFIG[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # 车辆类标记
                if cls_id in [0, 1, 2]:
                    has_vehicle = True
                
                # 🔧 根据目标大小调整绘制
                box_height = y2 - y1
                
                if box_height < 50:  # 小目标（交通灯/标志）
                    # 细线框
                    cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 1)
                    # 小字体，放在框上方
                    label_str = f"{label} {conf:.2f}"
                    cv2.putText(display_img, label_str, (x1, max(y1-5, 10)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                else:  # 大目标（车辆）
                    # 粗线框
                    cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 2)
                    # 标签背景
                    label_str = f"{label} {conf:.2f}"
                    (w_text, h_text), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(display_img, (x1, y1-20), (x1+w_text, y1), color, -1)
                    cv2.putText(display_img, label_str, (x1, y1-5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        # =================================================================

        # 2. E2E 规划
        frame_buffer.append(preprocess_e2e(img))
        
        steer, throttle, brake = 0.0, 0.0, 0.0
        msg = "NORMAL"
        
        if len(frame_buffer) == SEQ_LEN:
            # 准备输入数据 [1, 5, 3, 224, 224]
            input_tensor = np.expand_dims(np.array(frame_buffer), axis=0).astype(np.float32)
            outputs = e2e_session.run(None, {e2e_input_name: input_tensor})
            actions = outputs[0][0] # [steer, throttle, brake]
            
            steer = float(actions[0])
            throttle = float(actions[1])
            brake = float(actions[2])

            # 状态逻辑判断
            if has_vehicle:
                msg = "OBSTACLE DETECTED"
            if abs(steer) > 0.1:
                msg = "EVADING / TURNING"
        
        # 3. 绘制 UI 并写入视频
        draw_ui(display_img, steer, throttle, brake, msg)
        out_video.write(display_img)

        if i % 100 == 0:
            print(f"进度: {i}/{END_FRAME}")

    out_video.release()
    print(f"🎉 视频合成完毕！请查看: {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()