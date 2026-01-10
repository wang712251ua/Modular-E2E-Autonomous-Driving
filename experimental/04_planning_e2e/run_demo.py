import carla
import cv2
import numpy as np
import torch
import torch.nn as nn
import queue
import collections
import os
import random
import math

from torchvision import models, transforms

# ===================== 配置区域 =====================
# 1. 功能开关
ENABLE_YOLO = False  # 如果需要看 YOLO 识别效果，改为 True
SAVE_EVERY = 5       # 每 5 帧保存一次图片用于分析

# 2. 路径与地图
MODEL_PATH = "weights/best_e2e_v4_recovery.pth"
YOLO_PATH = "carla_yolo_project/weights/best.pt"
MAP_NAME = "Town03"
OUTPUT_DIR = "debug_frames"

# 3. 摄像头参数
SEQ_LEN = 5
CAM_WIDTH, CAM_HEIGHT = 800, 600
CAM_FOV = 90
CAM_X, CAM_Z = 1.6, 1.7

# 4. 场景参数
NPC_COUNT = 40  # 增加一点车辆密度

# 5. 雷达参数 (侧向雷达用于变道保护)
RADAR_RANGE = 4.0  # 检测范围 (米)
LEFT_YAW = -90      # 左侧雷达朝向
RIGHT_YAW = 90      # 右侧雷达朝向

# 6. ImageNet 归一化 (必须与训练保持一致)
NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
NORM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

os.makedirs(OUTPUT_DIR, exist_ok=True)
# =================================================

if ENABLE_YOLO:
    from ultralytics import YOLO

# ============= E2E 模型结构 (ResNet18 + LSTM) ============
class E2EModel(nn.Module):
    def __init__(self):
        super(E2EModel, self).__init__()
        resnet = models.resnet18(pretrained=True)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.lstm = nn.LSTM(input_size=512, hidden_size=128, num_layers=1, batch_first=True)
        # [新增] Dropout 层 (必须与训练脚本一致)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            self.dropout, # [新增]
            nn.Linear(64, 3)
        )

    def forward(self, x):
        b, s, c, h, w = x.size()
        x = x.view(b * s, c, h, w)
        feat = self.features(x)
        feat = feat.view(b, s, -1)
        lstm_out, _ = self.lstm(feat)
        last = lstm_out[:, -1, :]
        return self.fc(last)

# ============= 图像预处理 ============
def preprocess_frame(img_bgr):
    """
    输入: HxWx3 BGR (OpenCV格式)
    输出: 1xCxHxW Tensor (归一化)
    """
    img = cv2.resize(img_bgr, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - NORM_MEAN) / NORM_STD
    img = np.transpose(img, (2, 0, 1))
    return img

# ============= 雷达安全逻辑 ============
def check_side_obstacle(radar_data, detect_range=6.0):
    """
    检查侧向雷达数据。
    雷达已物理旋转90度，所以 azimuth 0 就是正左/正右。
    检测锥角: +/- 20度 (约0.35弧度)
    """
    for detection in radar_data:
        # 过滤掉太远的点
        if detection.depth > detect_range:
            continue
        # 过滤掉噪点 (检测锥角)
        if abs(detection.azimuth) < 0.79: 
            return True, detection.depth
    return False, 999.0

# ======================== 主逻辑 ========================
def main():
    print("🚀 启动 E2E 自动驾驶 Demo (含: NPC流 + 雷达侧向保护 + YOLO可选)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 加载 E2E 模型
    print(f"Loading E2E Model: {MODEL_PATH}")
    model = E2EModel().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    else:
        print(f"❌ 错误: 找不到模型文件 {MODEL_PATH}")
        return
    model.eval()

    # 2. 加载 YOLO (可选)
    yolo_model = None
    if ENABLE_YOLO:
        print("Loading YOLO Model...")
        yolo_model = YOLO(YOLO_PATH)

    # 3. 连接 CARLA
    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)
    world = client.get_world()
    
    if MAP_NAME not in world.get_map().name:
        print(f"Loading Map: {MAP_NAME}")
        client.load_world(MAP_NAME)
        world = client.get_world()

    # 4. 配置 Traffic Manager (关键: 同步模式)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(0)

    # 5. 开启 World 同步模式
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    actor_list = []

    try:
        # ================== 生成 Ego 车辆 ==================
        bp_lib = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        ego_bp = bp_lib.find("vehicle.tesla.model3")
        ego_bp.set_attribute('role_name', 'hero')
        
        # 取第一个点给 Ego
        ego_spawn_point = spawn_points[0]
        ego = world.spawn_actor(ego_bp, ego_spawn_point)
        actor_list.append(ego)
        print("✅ Ego Vehicle Spawned")

        # ================== 生成 NPC (安全生成) ==================
        print(f"Spawning {NPC_COUNT} NPCs...")
        npc_bp_list = bp_lib.filter("vehicle.*")
        spawned_count = 0
        
        for sp in spawn_points[1:]: # 跳过 Ego 的点
            if spawned_count >= NPC_COUNT:
                break
            
            # 距离检查: 不要生成在 Ego 10米范围内
            if sp.location.distance(ego_spawn_point.location) < 10.0:
                continue
                
            npc_bp = random.choice(npc_bp_list)
            if npc_bp.has_attribute('driver_id'): # 避免生成自行车等
                npc_bp.set_attribute('driver_id', '0')
            
            npc = world.try_spawn_actor(npc_bp, sp)
            if npc:
                npc.set_autopilot(True, tm.get_port())
                actor_list.append(npc)
                spawned_count += 1
        
        print(f"✅ Spawned {spawned_count} NPCs")

        # ================== 安装传感器 ==================
        # 1. 摄像头
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(CAM_WIDTH))
        cam_bp.set_attribute("image_size_y", str(CAM_HEIGHT))
        cam_bp.set_attribute("fov", str(CAM_FOV))
        cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=CAM_X, z=CAM_Z)), attach_to=ego)
        actor_list.append(cam)

        # 2. 左雷达 (检测左侧车道)
        radar_bp = bp_lib.find("sensor.other.radar")
        radar_bp.set_attribute('horizontal_fov', '90') #稍微宽一点
        radar_bp.set_attribute('vertical_fov', '20')
        radar_bp.set_attribute('range', str(RADAR_RANGE))
        
        radar_left = world.spawn_actor(radar_bp, carla.Transform(carla.Location(x=0, z=1.0), carla.Rotation(yaw=LEFT_YAW)), attach_to=ego)
        actor_list.append(radar_left)

        # 3. 右雷达 (检测右侧车道)
        radar_right = world.spawn_actor(radar_bp, carla.Transform(carla.Location(x=0, z=1.0), carla.Rotation(yaw=RIGHT_YAW)), attach_to=ego)
        actor_list.append(radar_right)

        # 队列管理
        q_img = queue.Queue()
        q_left = queue.Queue()
        q_right = queue.Queue()

        cam.listen(q_img.put)
        radar_left.listen(q_left.put)
        radar_right.listen(q_right.put)

        # 状态 Buffer
        frame_buffer = collections.deque(maxlen=SEQ_LEN)
        frame_idx = 0

        # [新增] 强制解锁一次：防止出生时自带手刹
        print("🔓 正在强制解锁车辆...")
        # 预热几帧
        for _ in range(10): 
            world.tick()
            unlock_cmd = carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0, hand_brake=False, manual_gear_shift=False)
            ego.apply_control(unlock_cmd)

        print("🎬 开始自动驾驶循环...")

        while True:
            world.tick()

            # 获取数据 (设置超时防止死锁)
            try:
                img_data = q_img.get(timeout=2.0)
                left_data = q_left.get(timeout=2.0)
                right_data = q_right.get(timeout=2.0)
            except queue.Empty:
                print("⚠️ Sensor data missed, skipping frame")
                continue

            # 处理图像
            raw_img = np.frombuffer(img_data.raw_data, dtype=np.uint8)
            raw_img = raw_img.reshape((img_data.height, img_data.width, 4))
            img_bgr = raw_img[:, :, :3] # 去掉 Alpha 通道
            
            # 拷贝一份用于画图 (YOLO/Text)
            debug_img = img_bgr.copy()

            # ---------------- YOLO 推理 (如果开启) ----------------
            if ENABLE_YOLO and yolo_model:
                results = yolo_model(img_bgr, verbose=False)
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        # 画框
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        # 只画车辆(2)和人(0) - COCO id
                        if conf > 0.4:
                            cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # ---------------- E2E 推理 ----------------
            # 预处理并存入 Buffer
            prep_img = preprocess_frame(img_bgr)
            frame_buffer.append(prep_img)

            # 这样前 5 帧车会缓慢向前滑行，而不是被钉在原地
            steer, throttle, brake = 0.0, 0.3, 0.0
            
            if len(frame_buffer) >= SEQ_LEN:
                # 构造 Batch: (1, Seq, C, H, W)
                seq_tensor = np.array(frame_buffer)
                seq_tensor = torch.from_numpy(seq_tensor).unsqueeze(0).to(device)

                with torch.no_grad():
                    output = model(seq_tensor)[0]
                
                steer = np.clip(float(output[0]), -1.0, 1.0)
                throttle = np.clip(float(output[1]), 0.0, 1.0)
                brake = np.clip(float(output[2]), 0.0, 1.0)

            # ---------------- 雷达安全防护 (Safety Shield) ----------------
            is_left_blocked, l_dist = check_side_obstacle(left_data, detect_range=4.0)
            is_right_blocked, r_dist = check_side_obstacle(right_data, detect_range=4.0)
            # is_left_blocked, l_dist = check_side_obstacle(left_data)
            # is_right_blocked, r_dist = check_side_obstacle(right_data)

            override_msg = ""
            
            # [修改] 规则1: 左侧有车 + 模型想大幅左转 (steer < -0.3) -> 限制左转幅度
            # 不要直接归零，而是限制在 -0.1 (微左调)，保证能走直线
            if is_left_blocked and steer < -0.3:
                steer = max(steer, -0.1) 
                override_msg = f"🛡️ LEFT LIMIT ({l_dist:.1f}m)"

            # [修改] 规则2: 右侧有车 + 模型想大幅右转 (steer > 0.3) -> 限制右转幅度
            # 不要直接归零，而是限制在 0.1 (微右调)
            if is_right_blocked and steer > 0.3:
                steer = min(steer, 0.1)
                override_msg = f"🛡️ RIGHT LIMIT ({r_dist:.1f}m)"

            # ---------------- 应用控制 ----------------
            # ================= 🔧 修正后的控制逻辑 =================
            # 1. 创建控制对象
            control = carla.VehicleControl()
            
            # 2. 填入模型预测值

            # [新增] 刹车死区：过滤掉模型输出的微小刹车噪音 (e.g. 0.05)
            if brake < 0.2:
                brake = 0.0
            else:
                # 如果真的要刹车，稍微放大一点力度，确保刹住
                brake = max(brake, 0.1)
            control.brake = brake
            # 如果没踩刹车，且油门太小 (<0.3)，强制给到 0.35 保证蠕行
            if brake == 0.0 and throttle < 0.3:
                throttle = 0.35

            control.steer = steer
            control.throttle = throttle                
            control.brake = brake
            # 2. 油门/刹车：完全无视模型，强制接管
            # 逻辑：强制给 0.4 油门，不踩刹车，强迫车跑起来
            # print(f"🤖 模型输出: T={throttle:.2f} B={brake:.2f} -> 🚫 强制覆盖: T=0.40 B=0.00")
            # control.throttle = 0.4
            # control.brake = 0.0            
            # 3. 强制解锁逻辑 (关键修复！)
            control.hand_brake = False      # 强制放下手刹
            control.manual_gear_shift = False # 强制自动挡
            control.reverse = False

            # 4. 应用控制
            ego.apply_control(control)
            # ======================================================

            # ---------------- 保存/打印 ----------------
            # 在图上写字
            info_txt = f"S:{steer:.2f} T:{throttle:.2f} B:{brake:.2f}"
            cv2.putText(debug_img, info_txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            if override_msg:
                cv2.putText(debug_img, override_msg, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # === 👇 修改这里：增加实时显示功能 (仅限 DCV 环境) 👇 ===
            cv2.imshow("Auto Driving View", debug_img)
            # 必须加 waitKey，否则窗口会卡死
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            # ======================================================

            if frame_idx % SAVE_EVERY == 0:
                cv2.imwrite(f"{OUTPUT_DIR}/frame_{frame_idx:06d}.jpg", debug_img)
            
            print(f"Frame {frame_idx} | {info_txt} | {override_msg}")
            frame_idx += 1

    except KeyboardInterrupt:
        print("\n🛑 停止运行...")
    
    finally:
        # 恢复设置
        settings.synchronous_mode = False
        world.apply_settings(settings)
        # 销毁所有 actor
        print("清理 Actor...")
        client.apply_batch([carla.command.DestroyActor(x) for x in actor_list])
        print("清理完成。")

if __name__ == "__main__":
    main()