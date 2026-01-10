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
from torchvision import models

# ===================== 🔧 裸奔版配置 =====================
MODEL_PATH = "weights/best_e2e_final.pth"
MAP_NAME = "Town04"
OUTPUT_DIR = "demo_naked_results"
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# 🎮 导演配置
BLOCKER_SPAWN_INTERVAL = 400 
BLOCKER_DISTANCE = 30.0       
BLOCKER_SPEED_PERC = 60.0     

# 🌊 平滑系数 (保留这个是为了不让你晕车)
STEER_ALPHA = 0.7 

CAM_WIDTH, CAM_HEIGHT = 800, 600
INPUT_SIZE = 224
FOV = 90
NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
NORM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# ==========================================================

class E2EModel(nn.Module):
    def __init__(self):
        super(E2EModel, self).__init__()
        resnet = models.resnet18(pretrained=True)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.lstm = nn.LSTM(input_size=512, hidden_size=128, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), self.dropout, nn.Linear(64, 3)
        )

    def forward(self, x):
        b, s, c, h, w = x.size()
        x = x.view(b * s, c, h, w)
        feat = self.features(x)
        feat = feat.view(b, s, -1)
        lstm_out, _ = self.lstm(feat)
        last = lstm_out[:, -1, :]
        return self.fc(last)

def find_highway_spawn(world):
    m = world.get_map()
    wps = m.generate_waypoints(10.0) 
    cands = []
    for wp in wps:
        if wp.lane_type != carla.LaneType.Driving: continue
        if wp.is_junction: continue
        if wp.get_left_lane() and wp.get_right_lane():
            cands.append(wp)
    if not cands: return random.choice(wps).transform
    tf = random.choice(cands).transform
    tf.location.z += 0.5
    return tf

def spawn_dynamic_blocker(world, ego, bp_lib, tm_port):
    ego_loc = ego.get_location()
    ego_wp = world.get_map().get_waypoint(ego_loc)
    next_wps = ego_wp.next(BLOCKER_DISTANCE)
    if not next_wps: return None
    spawn_tf = next_wps[0].transform
    spawn_tf.location.z += 1.0
    bp = random.choice(bp_lib.filter('vehicle.*'))
    if bp.has_attribute('driver_id'): bp.set_attribute('driver_id', '0')
    blocker = world.try_spawn_actor(bp, spawn_tf)
    if blocker:
        tm = carla.Client('localhost', 2000).get_trafficmanager(tm_port)
        blocker.set_autopilot(True, tm_port)
        tm.vehicle_percentage_speed_difference(blocker, BLOCKER_SPEED_PERC)
        tm.auto_lane_change(blocker, False) 
        print(f"⚠️ [导演] 投放路障！")
        return blocker
    return None

def preprocess_frame(img_bgr):
    img = cv2.resize(img_bgr, (INPUT_SIZE, INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - NORM_MEAN) / NORM_STD
    img = np.transpose(img, (2, 0, 1))
    return img

def main():
    print(f"🚀 启动 裸奔测试 (Naked Test) | 无雷达 无规则 纯模型")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = E2EModel().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    else:
        print("❌ 没找到模型！"); return
    model.eval()

    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)
    world = client.get_world()
    if MAP_NAME not in world.get_map().name:
        client.load_world(MAP_NAME)
        world = client.get_world()

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)

    actor_list = []
    
    try:
        bp_lib = world.get_blueprint_library()
        ego_bp = bp_lib.find("vehicle.tesla.model3")
        ego_bp.set_attribute('role_name', 'hero')
        
        spawn_tf = find_highway_spawn(world)
        ego = world.spawn_actor(ego_bp, spawn_tf)
        actor_list.append(ego)
        print("✅ Ego 生成")

        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(CAM_WIDTH))
        cam_bp.set_attribute("image_size_y", str(CAM_HEIGHT))
        cam_bp.set_attribute("fov", str(FOV))
        cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.6, z=1.7)), attach_to=ego)
        actor_list.append(cam)

        q_cam = queue.Queue()
        cam.listen(q_cam.put)

        # 引擎预热：只在最开始给一点点油，防止物理引擎休眠
        for _ in range(20):
            world.tick()
            ego.apply_control(carla.VehicleControl(throttle=0.1, brake=0.0))

        frame_buffer = collections.deque(maxlen=5)
        step_count = 0
        active_blockers = []
        last_steer = 0.0

        print("🏁 GO! (Pure Model Mode)")

        while True:
            world.tick()
            step_count += 1
            
            # --- 导演逻辑 ---
            if step_count > 100 and step_count % BLOCKER_SPAWN_INTERVAL == 0:
                for blk in active_blockers[:]:
                    if not blk.is_alive or blk.get_location().distance(ego.get_location()) > 100:
                        blk.destroy(); active_blockers.remove(blk)
                blk = spawn_dynamic_blocker(world, ego, bp_lib, tm.get_port())
                if blk: active_blockers.append(blk); actor_list.append(blk)

            try:
                img_data = q_cam.get(timeout=2.0)
            except: continue

            arr = np.frombuffer(img_data.raw_data, dtype=np.uint8).reshape((CAM_HEIGHT, CAM_WIDTH, 4))
            img_bgr = arr[:, :, :3]
            disp = img_bgr.copy()
            frame_buffer.append(preprocess_frame(img_bgr))

            # 初始化变量
            steer, throttle, brake = 0.0, 0.0, 0.0
            raw_steer = 0.0
            msg = "Collecting..."

            if len(frame_buffer) >= 5:
                # 1. 模型推理
                inp = torch.from_numpy(np.array(frame_buffer)).unsqueeze(0).to(device)
                with torch.no_grad(): out = model(inp)[0]
                
                raw_steer = float(out[0])
                raw_throttle = float(out[1])
                raw_brake = float(out[2])

                # 2. 只有平滑，没有干预
                steer = STEER_ALPHA * last_steer + (1 - STEER_ALPHA) * raw_steer
                last_steer = steer
                
                throttle = np.clip(raw_throttle, 0.0, 1.0)
                brake = np.clip(raw_brake, 0.0, 1.0)
                msg = "PURE MODEL"

                # ❌ 这里没有任何 if l_blk... 的代码了 ❌
                # ❌ 也没有 FORCE LAUNCH 的代码了 ❌

            # 执行
            ego.apply_control(carla.VehicleControl(steer=steer, throttle=throttle, brake=brake))

            # UI
            cv2.putText(disp, f"Steer: {steer:.3f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.putText(disp, f"Thr: {throttle:.2f} Brk: {brake:.2f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.putText(disp, f"Msg: {msg}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            
            if step_count % 3 == 0:
                cv2.imwrite(f"{OUTPUT_DIR}/{step_count:06d}.jpg", disp)

            cv2.imshow("AutoPilot Naked", disp)
            if cv2.waitKey(1) == ord('q'): break

    finally:
        settings.synchronous_mode = False
        world.apply_settings(settings)
        client.apply_batch([carla.command.DestroyActor(x) for x in actor_list])
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()