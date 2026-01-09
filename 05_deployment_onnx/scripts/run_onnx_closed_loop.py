import carla
import cv2
import numpy as np
import onnxruntime as ort
import queue
import collections
import os
import random
import math
from ultralytics import YOLO

# ===================== 配置 =====================
YOLO_ONNX_PATH = "carla_yolo_project/run_daniel_data_finetune/weights/yolov8n_best.onnx"
E2E_ONNX_PATH = "weights/best_e2e_final.onnx"
MAP_NAME = "Town04"
OUTPUT_DIR = "demo_deployment_onnx"
if not os.path.exists(OUTPUT_DIR): 
    os.makedirs(OUTPUT_DIR)

BLOCKER_SPAWN_INTERVAL = 300
BLOCKER_DISTANCE = 45.0
BLOCKER_SPEED_PERC = 60.0
SPAWN_ID = 0
STEER_ALPHA = 0.8

CAM_WIDTH, CAM_HEIGHT = 800, 600
INPUT_SIZE = 224
FOV = 90
NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
NORM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# YOLO类别配置
CLASS_CONFIG = {
    0: ("VEHICLE", (0, 0, 255)),
    1: ("BIKE", (0, 165, 255)),
    2: ("MOTORBIKE", (0, 165, 255)),
    3: ("TRAFFIC_LIGHT", (0, 255, 255)),
    4: ("TRAFFIC_SIGN", (255, 0, 255))
}
# =======================================================

def find_highway_spawn(world):
    """完整的智能选点逻辑"""
    print(f"🗺️ 正在扫描全图 (ID: {SPAWN_ID}) | 策略: 寻找不同路段 & 包含双车道...")
    m = world.get_map()
    wps = m.generate_waypoints(5.0)

    raw_candidates = []

    for wp in wps:
        if wp.lane_type != carla.LaneType.Driving: continue
        if wp.is_junction: continue
        
        has_left = wp.get_left_lane() is not None and wp.get_left_lane().lane_type == carla.LaneType.Driving
        has_right = wp.get_right_lane() is not None and wp.get_right_lane().lane_type == carla.LaneType.Driving
        
        if not (has_left or has_right): 
            continue

        bonus_score = 0
        if has_right: 
            bonus_score += 50

        length_count = 0
        cur = wp
        for _ in range(300):
            nxt = cur.next(5.0)
            if not nxt or nxt[0].is_junction: break
            yaw0 = cur.transform.rotation.yaw
            yaw1 = nxt[0].transform.rotation.yaw
            if abs(yaw1 - yaw0) > 5.0: break
            cur = nxt[0]
            length_count += 1
        
        if length_count > 80:
            final_score = length_count + bonus_score
            raw_candidates.append((wp, final_score))

    if not raw_candidates:
        raise RuntimeError("❌ 找不到合适道路")

    raw_candidates.sort(key=lambda x: x[1], reverse=True)

    # 地理去重
    distinct_candidates = []
    min_distance = 300.0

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
            if len(distinct_candidates) > 10: 
                break

    total_found = len(distinct_candidates)
    print(f"✅ 筛选出 {total_found} 个完全不同的起始位置")
    
    selected_idx = SPAWN_ID % total_found
    best_wp = distinct_candidates[selected_idx][0]
    
    lane_info = []
    if best_wp.get_left_lane() and best_wp.get_left_lane().lane_type == carla.LaneType.Driving: 
        lane_info.append("左")
    lane_info.append("本")
    if best_wp.get_right_lane() and best_wp.get_right_lane().lane_type == carla.LaneType.Driving: 
        lane_info.append("右")
    
    print(f"📍 当前选择 ID={selected_idx} | 车道结构: [{'|'.join(lane_info)}]")
    
    tf = best_wp.transform
    tf.location.z += 0.5
    return tf

def spawn_dynamic_blocker(world, ego, bp_lib, tm_port):
    """完整的动态障碍物生成逻辑"""
    ego_loc = ego.get_location()
    ego_wp = world.get_map().get_waypoint(ego_loc)
    next_wps = ego_wp.next(BLOCKER_DISTANCE)
    if not next_wps: return None
    spawn_tf = next_wps[0].transform
    spawn_tf.location.z += 1.0
    
    # 只选4轮车
    all_vehicles = bp_lib.filter('vehicle.*')
    cars_only = [x for x in all_vehicles if int(x.get_attribute('number_of_wheels')) == 4]
    
    if not cars_only:
        print("⚠️ 警告：没找到4轮车")
        bp = random.choice(all_vehicles)
    else:
        bp = random.choice(cars_only)
    
    if bp.has_attribute('driver_id'): 
        bp.set_attribute('driver_id', '0')
    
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
    """E2E预处理"""
    img = cv2.resize(img_bgr, (INPUT_SIZE, INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = (img - NORM_MEAN) / NORM_STD
    img = np.transpose(img, (2, 0, 1))
    return img

def main():
    print(f"🚀 启动完整部署：YOLO感知 + E2E决策")

    import shutil
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)

    # 加载ONNX模型
    print("📦 加载YOLO ONNX...")
    yolo_model = YOLO(YOLO_ONNX_PATH)
    
    print("📦 加载E2E ONNX...")
    e2e_session = ort.InferenceSession(
        E2E_ONNX_PATH, 
        providers=['CPUExecutionProvider']
    )
    e2e_input_name = e2e_session.get_inputs()[0].name
    print("✅ 模型加载完成（CPU模式）")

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
        
        # 物理唤醒
        print("🔥 Physics warm-up...")
        for _ in range(20):
            world.tick()
            ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
        
        print("🚀 Launching ego...")
        for _ in range(20):
            world.tick()
            ego.apply_control(carla.VehicleControl(throttle=0.5, steer=0.0, brake=0.0))

        # 传感器
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(CAM_WIDTH))
        cam_bp.set_attribute("image_size_y", str(CAM_HEIGHT))
        cam_bp.set_attribute("fov", str(FOV))
        cam = world.spawn_actor(
            cam_bp, 
            carla.Transform(carla.Location(x=1.6, z=1.7)), 
            attach_to=ego
        )
        actor_list.append(cam)

        q_cam = queue.Queue()
        cam.listen(q_cam.put)

        ego.set_light_state(carla.VehicleLightState.HighBeam)
        
        frame_buffer = collections.deque(maxlen=5)
        step_count = 0
        active_blockers = []
        last_steer = 0.0

        print("🏁 GO!")

        while True:
            world.tick()
            step_count += 1
            
            # 导演逻辑
            if step_count > 300 and step_count % BLOCKER_SPAWN_INTERVAL == 0:
                for blk in active_blockers[:]:
                    if not blk.is_alive or blk.get_location().distance(ego.get_location()) > 100:
                        blk.destroy()
                        active_blockers.remove(blk)
                blk = spawn_dynamic_blocker(world, ego, bp_lib, tm.get_port())
                if blk: 
                    active_blockers.append(blk)
                    actor_list.append(blk)

            try:
                img_data = q_cam.get(timeout=2.0)
            except: 
                continue

            arr = np.frombuffer(img_data.raw_data, dtype=np.uint8).reshape((CAM_HEIGHT, CAM_WIDTH, 4))
            img_bgr = arr[:, :, :3]
            disp = img_bgr.copy()

            # 1. YOLO感知
            results = yolo_model(img_bgr, verbose=False)[0]
            has_vehicle = False
            
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                if cls_id in CLASS_CONFIG and conf > 0.3:
                    label, color = CLASS_CONFIG[cls_id]
                    
                    if cls_id in [0, 1, 2]:
                        has_vehicle = True
                    
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    box_height = y2 - y1
                    
                    if box_height < 50:  # 小目标
                        cv2.rectangle(disp, (x1, y1), (x2, y2), color, 1)
                        cv2.putText(disp, f"{label}", (x1, max(y1-5, 10)), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    else:  # 大目标
                        cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                        label_str = f"{label} {conf:.2f}"
                        (w_text, h_text), _ = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(disp, (x1, y1-20), (x1+w_text, y1), color, -1)
                        cv2.putText(disp, label_str, (x1, y1-5), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # 2. E2E决策
            frame_buffer.append(preprocess_frame(img_bgr))

            steer, throttle, brake = 0.0, 0.0, 0.0
            msg = "Init..."
            
            # 强制物理状态
            control = carla.VehicleControl()
            control.hand_brake = False
            control.manual_gear_shift = True
            control.gear = 1

            if len(frame_buffer) >= 5:
                # E2E推理
                input_tensor = np.expand_dims(np.array(frame_buffer), axis=0).astype(np.float32)
                outputs = e2e_session.run(None, {e2e_input_name: input_tensor})
                out = outputs[0][0]
                
                raw_steer = float(out[0])
                raw_throttle = float(out[1])
                raw_brake = float(out[2])

                # 平滑
                steer = STEER_ALPHA * last_steer + (1 - STEER_ALPHA) * raw_steer
                steer = np.clip(steer, -0.35, 0.35)
                last_steer = steer
                throttle = np.clip(raw_throttle, 0.0, 0.6)
                brake = np.clip(raw_brake, 0.0, 1.0)
                msg = "E2E Active"

                # 地图护盾
                try:
                    ego_loc = ego.get_location()
                    wp = world.get_map().get_waypoint(ego_loc)
                    
                    if wp.get_left_lane() is None and wp.lane_change != carla.LaneChange.Both and wp.lane_change != carla.LaneChange.Left:
                        if steer < -0.05:
                            steer = 0.0
                            msg = "🚫 No Left Lane"
                            cv2.rectangle(disp, (0, 0), (50, 600), (0,0,255), -1)

                    if wp.get_right_lane() is None and wp.lane_change != carla.LaneChange.Both and wp.lane_change != carla.LaneChange.Right:
                        if steer > 0.05:
                            steer = 0.0
                            msg = "🚫 No Right Lane"
                            cv2.rectangle(disp, (750, 0), (800, 600), (0,0,255), -1)
                except:
                    pass

                # 防怠速
                v = 3.6 * math.sqrt(ego.get_velocity().x**2 + ego.get_velocity().y**2)
                if v < 5.0 and brake < 0.1:
                    throttle = max(throttle, 0.45)
                    msg = "🚀 Boost"
                
                # YOLO状态叠加
                if has_vehicle:
                    msg = "⚠️ Obstacle Detected"

            # 执行控制
            control.steer = steer
            control.throttle = throttle
            control.brake = brake
            ego.apply_control(control)

            # UI
            cv2.putText(disp, f"Steer: {steer:.3f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            cv2.putText(disp, f"Msg: {msg}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            cv2.putText(disp, "YOLO+E2E Deployment", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 1)
            
            cv2.imwrite(f"{OUTPUT_DIR}/{step_count:06d}.jpg", disp)
            cv2.imshow("Full Deployment", disp)
            if cv2.waitKey(1) == ord('q'): 
                break

    finally:
        settings.synchronous_mode = False
        world.apply_settings(settings)
        client.apply_batch([carla.command.DestroyActor(x) for x in actor_list])
        cv2.destroyAllWindows()
        print(f"✅ 完成！图片保存在: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()