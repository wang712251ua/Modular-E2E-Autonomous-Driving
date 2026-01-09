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

# ===================== 🔧 V4 最终配置 =====================
MODEL_PATH = "weights/best_e2e_final.pth"
MAP_NAME = "Town04"
OUTPUT_DIR = "demo_final_results"
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# 🎮 导演配置
BLOCKER_SPAWN_INTERVAL = 300  # 稍微加快一点节奏
BLOCKER_DISTANCE = 45.0       
BLOCKER_SPEED_PERC = 60.0     

# 📍 出生点选择器 (0, 1, 2, 3...)
# 修改这个数字，就能切换到地图上不同的长直道！
# 建议从 0 开始试，如果撞墙或不好跑，就改成 1，再试 2...
SPAWN_ID = 0

# 🌊 平滑系数
STEER_ALPHA = 0.8 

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
    """
    【智能选点 V2】支持 2车道 + 智能去重 + 优先左道
    """
    print(f"🗺️ 正在扫描全图 (ID: {SPAWN_ID}) | 策略: 寻找不同路段 & 包含双车道...")
    m = world.get_map()
    wps = m.generate_waypoints(5.0) 

    # 临时列表: (路点, 长度分数, 拥挤度惩罚)
    raw_candidates = []

    for wp in wps:
        # 1. 基础筛选
        if wp.lane_type != carla.LaneType.Driving: continue
        if wp.is_junction: continue
        
        # 2. 【关键修改】车道逻辑放宽
        # 不再要求左右都有路。只要左边有路 OR 右边有路，就说明是多车道，可以跑。
        has_left = wp.get_left_lane() is not None and wp.get_left_lane().lane_type == carla.LaneType.Driving
        has_right = wp.get_right_lane() is not None and wp.get_right_lane().lane_type == carla.LaneType.Driving
        
        if not (has_left or has_right): 
            continue # 单车道不要

        # 3. 优先选择“左车道” (右边有路)
        # 你的模型有向右撞墙的倾向，所以我们尽量选左边的道，让右边有缓冲空间
        bonus_score = 0
        if has_right: 
            bonus_score += 50 # 给予加分

        # 4. 测量前方直路长度
        length_count = 0
        cur = wp
        for _ in range(300): # 1500米
            nxt = cur.next(5.0)
            if not nxt or nxt[0].is_junction: break
            # 弯度检查
            yaw0 = cur.transform.rotation.yaw
            yaw1 = nxt[0].transform.rotation.yaw
            if abs(yaw1 - yaw0) > 5.0: break
            cur = nxt[0]
            length_count += 1
        
        # 只要长度超过 400米 就算合格
        if length_count > 80:
            # 总分 = 长度 + 车道位置加分
            final_score = length_count + bonus_score
            raw_candidates.append((wp, final_score))

    if not raw_candidates:
        raise RuntimeError("❌ 找不到合适道路，请检查地图")

    # 5. 排序
    raw_candidates.sort(key=lambda x: x[1], reverse=True)

    # 6. 【核心修改】地理去重 (Spatial Deduplication)
    # 防止 ID=1 只是 ID=0 往前挪了 5米
    distinct_candidates = []
    min_distance = 300.0 # 两个点至少相距 300米

    for cand in raw_candidates:
        wp_new = cand[0]
        is_far_enough = True
        
        for existing in distinct_candidates:
            wp_old = existing[0]
            dist = wp_new.transform.location.distance(wp_old.transform.location)
            if dist < min_distance:
                is_far_enough = False
                break
        
        if is_far_enough:
            distinct_candidates.append(cand)
            # 找到够用的数量就不找了，节省时间
            if len(distinct_candidates) > 10: 
                break

    # 7. 选择
    total_found = len(distinct_candidates)
    print(f"✅ 筛选出 {total_found} 个完全不同的起始位置 (已去重)")
    
    selected_idx = SPAWN_ID % total_found
    best_wp = distinct_candidates[selected_idx][0]
    
    # 打印一下当前选中的是几车道，让你心里有数
    lane_info = []
    if best_wp.get_left_lane() and best_wp.get_left_lane().lane_type == carla.LaneType.Driving: lane_info.append("左")
    lane_info.append("本")
    if best_wp.get_right_lane() and best_wp.get_right_lane().lane_type == carla.LaneType.Driving: lane_info.append("右")
    
    print(f"📍 当前选择 ID={selected_idx} | 车道结构: [{'|'.join(lane_info)}]")
    
    tf = best_wp.transform
    tf.location.z += 0.5 
    return tf


def spawn_dynamic_blocker(world, ego, bp_lib, tm_port):
    ego_loc = ego.get_location()
    ego_wp = world.get_map().get_waypoint(ego_loc)
    next_wps = ego_wp.next(BLOCKER_DISTANCE)
    if not next_wps: return None
    spawn_tf = next_wps[0].transform
    spawn_tf.location.z += 1.0
    
    # === 补丁开始：只选 4 个轮子的车 ===
    all_vehicles = bp_lib.filter('vehicle.*')
    # 列表推导式：只保留 number_of_wheels 属性为 4 的蓝图
    cars_only = [x for x in all_vehicles if int(x.get_attribute('number_of_wheels')) == 4]
    
    if not cars_only:
        print("⚠️ 警告：没找到 4 轮车，使用默认列表")
        bp = random.choice(all_vehicles)
    else:
        bp = random.choice(cars_only)
    # === 补丁结束 ===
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
    print(f"🚀 启动 Demo V4 (面试级展示) | 物理唤醒 + 地图护盾")

    import shutil
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)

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
        print("🔥 Physics warm-up...")
        for _ in range(20):  # 20 ticks ≈ 1 秒
            world.tick()
            ego.apply_control(
                carla.VehicleControl(
                    throttle=0.0,
                    brake=1.0
                )
            )
        print("🚀 Launching ego...")
        for _ in range(20):
            world.tick()
            ego.apply_control(
                carla.VehicleControl(
                    throttle=0.5,
                    steer=0.0,
                    brake=0.0
                )
            )

        # 传感器 (只需摄像头，地图护盾不需要雷达)
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(CAM_WIDTH))
        cam_bp.set_attribute("image_size_y", str(CAM_HEIGHT))
        cam_bp.set_attribute("fov", str(FOV))
        cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.6, z=1.7)), attach_to=ego)
        actor_list.append(cam)

        q_cam = queue.Queue()
        cam.listen(q_cam.put)

        # === 🔧 核心修复 1: 物理唤醒 ===
        ego.set_light_state(carla.VehicleLightState.HighBeam)
        
        frame_buffer = collections.deque(maxlen=5)
        step_count = 0
        active_blockers = []
        last_steer = 0.0

        print("🏁 GO!")

        while True:
            world.tick()
            step_count += 1
            
            # --- 导演逻辑 ---
            if step_count > 300 and step_count % BLOCKER_SPAWN_INTERVAL == 0:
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

            steer, throttle, brake = 0.0, 0.0, 0.0
            raw_steer = 0.0
            msg = "Init..."
            
            # 🔧 核心修复 2: 每帧强制确保物理状态 (解决不动问题)
            control = carla.VehicleControl()
            control.hand_brake = False
            control.manual_gear_shift = True 
            control.gear = 1 

            if len(frame_buffer) >= 5:
                # 1. 模型推理
                inp = torch.from_numpy(np.array(frame_buffer)).unsqueeze(0).to(device)
                with torch.no_grad(): out = model(inp)[0]
                
                raw_steer = float(out[0])
                raw_throttle = float(out[1])
                raw_brake = float(out[2])

                # 2. 平滑
                steer = STEER_ALPHA * last_steer + (1 - STEER_ALPHA) * raw_steer
                steer = np.clip(steer, -0.35, 0.35)
                last_steer = steer
                throttle = np.clip(raw_throttle, 0.0, 1.0)
                throttle = min(throttle, 0.6)
                brake = np.clip(raw_brake, 0.0, 1.0)
                msg = "Model"

                # === 🔧 核心修复 3: 地图护盾 (Map-based Shield) ===
                # ChatGPT 建议：如果地图说左边没路，那就把左转指令砍掉
                
                # 获取当前位置的路点信息
                try:
                    ego_loc = ego.get_location()
                    wp = world.get_map().get_waypoint(ego_loc)
                    
                    # 规则 A: 如果没有左车道，且模型想左转 -> 强制归零或微右
                    # get_left_lane() 返回 None 表示左边没车道了
                    if wp.get_left_lane() is None and wp.lane_change != carla.LaneChange.Both and wp.lane_change != carla.LaneChange.Left:
                        if steer < -0.05: # 允许微小修正，但禁止大幅变道
                            steer = 0.0
                            msg = "🚫 No Left Lane"
                            cv2.rectangle(disp, (0, 0), (50, 600), (0,0,255), -1)

                    # 规则 B: 如果没有右车道，且模型想右转 -> 强制归零或微左
                    if wp.get_right_lane() is None and wp.lane_change != carla.LaneChange.Both and wp.lane_change != carla.LaneChange.Right:
                        if steer > 0.05:
                            steer = 0.0
                            msg = "🚫 No Right Lane"
                            cv2.rectangle(disp, (750, 0), (800, 600), (0,0,255), -1)
                except:
                    pass # 如果获取路点失败，就信任模型

                # 3. 解决怠速
                v = 3.6 * math.sqrt(ego.get_velocity().x**2 + ego.get_velocity().y**2)
                if v < 5.0 and brake < 0.1:
                    throttle = max(throttle, 0.45) # 稍微给大点劲
                    msg = "🚀 Boost"

            # 写入控制
            control.steer = steer
            control.throttle = throttle
            control.brake = brake
            ego.apply_control(control)

            # UI
            cv2.putText(disp, f"Steer: {steer:.3f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.putText(disp, f"Msg: {msg}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            
            # if step_count % 3 == 0:
            #     cv2.imwrite(f"{OUTPUT_DIR}/{step_count:06d}.jpg", disp)
            cv2.imwrite(f"{OUTPUT_DIR}/{step_count:06d}.jpg", disp)
            cv2.imshow("AutoPilot Final", disp)
            if cv2.waitKey(1) == ord('q'): break

    finally:
        settings.synchronous_mode = False
        world.apply_settings(settings)
        client.apply_batch([carla.command.DestroyActor(x) for x in actor_list])
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()