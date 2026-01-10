import carla
import random
import queue
import json
import os
import math
import numpy as np

# ================= 配置 =================
OUTPUT_DIR = "dataset_e2e_recovery_v2" # 新目录
MAP_NAME = "Town03"
NUM_EPISODES = 10         # 增加到 10 圈 (生成数据量 x3)
FRAMES_PER_EPISODE = 1000 

CAM_WIDTH, CAM_HEIGHT = 800, 600
CAM_FOV = 90

# 左右摄像头参数
LATERAL_OFFSET = 1.2      # 左右平移 1.2 米
STEER_CORRECTION = 0.2    # 稍微加大一点纠偏力度 (0.15 -> 0.2)

# 过滤参数
MIN_SPEED = 2.0           # 速度阈值
# =======================================

def main():
    print(f"🚀 启动纠偏采集 V2 (LSTM 适配版)...")
    
    # 建立目录
    for folder in ['images', 'controls']:
        os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

    client = carla.Client('localhost', 2000)
    client.set_timeout(20.0)
    world = client.get_world()
    
    if MAP_NAME not in world.get_map().name:
        client.load_world(MAP_NAME)
        world = client.get_world()

    # Traffic Manager
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.global_percentage_speed_difference(-20)

    # World Settings
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    bp_lib = world.get_blueprint_library()
    
    # 少量 NPC
    spawn_points = world.get_map().get_spawn_points()
    npc_list = []
    for _ in range(25):
        try:
            npc = world.try_spawn_actor(random.choice(bp_lib.filter('vehicle.*')), random.choice(spawn_points))
            if npc:
                npc.set_autopilot(True, tm.get_port())
                npc_list.append(npc)
        except: pass

    # 全局帧计数器 (用于文件名排序)
    # 我们将把 Left, Center, Right 拆分成不同的逻辑段
    # Center ID: 000000+
    # Left ID:   300000+
    # Right ID:  600000+
    # 这样训练脚本排序时，会先读完所有 Center，再读所有 Left... 保证 LSTM 连续性
    
    total_frames_saved = 0

    for episode in range(NUM_EPISODES):
        print(f"🎬 Episode {episode+1}/{NUM_EPISODES}")
        
        # Ego 生成
        ego_bp = bp_lib.find('vehicle.tesla.model3')
        ego_bp.set_attribute('role_name', 'hero')
        ego = world.spawn_actor(ego_bp, random.choice(spawn_points))
        
        ego.set_autopilot(True, tm.get_port())
        tm.ignore_lights_percentage(ego, 0)
        tm.distance_to_leading_vehicle(ego, 4.0)
        
        # === 3个摄像头 ===
        cam_bp = bp_lib.find('sensor.camera.rgb')
        for attr in ['image_size_x', 'image_size_y', 'fov']:
            cam_bp.set_attribute(attr, str(CAM_WIDTH if 'x' in attr else CAM_HEIGHT if 'y' in attr else CAM_FOV))

        # 1. Center
        cam_c = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.6, z=1.7)), attach_to=ego)
        # 2. Left (Y轴负向) -> 增加 x 偏移 "小幅透视偏移" (Pseudo-Projection Shift)
        # 原来是 x=1.6，现在改成 x=1.75 (即 1.6 + 0.15)
        cam_l = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.75, y=-LATERAL_OFFSET, z=1.7)), attach_to=ego)

        # 3. Right (Y轴正向) -> 增加 x 偏移
        # 同理改成 x=1.75
        cam_r = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.75, y=LATERAL_OFFSET, z=1.7)), attach_to=ego)

        q_c = queue.Queue(); q_l = queue.Queue(); q_r = queue.Queue()
        cam_c.listen(q_c.put); cam_l.listen(q_l.put); cam_r.listen(q_r.put)

        # 预热
        for _ in range(20): world.tick()

        # Episode 内循环
        for frame_in_ep in range(FRAMES_PER_EPISODE):
            world.tick()
            
            # 同步获取数据
            img_c = q_c.get(); img_l = q_l.get(); img_r = q_r.get()
            
            ctrl = ego.get_control()
            vel = ego.get_velocity()
            speed = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            
            # === 统一过滤逻辑 ===
            # 只有当速度够快，才保存这一组数据
            if speed < MIN_SPEED:
                continue

            # === 关键：平行世界命名法 ===
            # 这里的 frame_id 必须是全局唯一的，且能让排序算法把它们分开
            
            # 基础 ID (基于 episode 和 frame)
            base_id = episode * 10000 + frame_in_ep
            
            # 1. Center 数据 (ID: 100000 + base)
            # Label: 原始 Steer
            id_c = 100000 + base_id
            name_c = f"{id_c:07d}"
            img_c.save_to_disk(f"{OUTPUT_DIR}/images/{name_c}.jpg")
            with open(f"{OUTPUT_DIR}/controls/{name_c}.json", 'w') as f:
                json.dump({'steer': ctrl.steer, 'throttle': ctrl.throttle, 'brake': ctrl.brake}, f)

            # 2. Left 数据 (ID: 200000 + base)
            # 逻辑：车在左边 -> 需要向右打 -> Steer + Correction
            id_l = 200000 + base_id
            name_l = f"{id_l:07d}"
            img_l.save_to_disk(f"{OUTPUT_DIR}/images/{name_l}.jpg")
            steer_l = np.clip(ctrl.steer + STEER_CORRECTION, -1.0, 1.0)
            with open(f"{OUTPUT_DIR}/controls/{name_l}.json", 'w') as f:
                json.dump({'steer': steer_l, 'throttle': ctrl.throttle, 'brake': ctrl.brake}, f)

            # 3. Right 数据 (ID: 300000 + base)
            # 逻辑：车在右边 -> 需要向左打 -> Steer - Correction
            id_r = 300000 + base_id
            name_r = f"{id_r:07d}"
            img_r.save_to_disk(f"{OUTPUT_DIR}/images/{name_r}.jpg")
            steer_r = np.clip(ctrl.steer - STEER_CORRECTION, -1.0, 1.0)
            with open(f"{OUTPUT_DIR}/controls/{name_r}.json", 'w') as f:
                json.dump({'steer': steer_r, 'throttle': ctrl.throttle, 'brake': ctrl.brake}, f)

            total_frames_saved += 3
            if total_frames_saved % 300 == 0:
                print(f"  Saved {total_frames_saved} frames...")

        # 清理本轮
        ego.destroy()
        cam_c.destroy(); cam_l.destroy(); cam_r.destroy()

    print("✅ 采集完成！")
    print(f"📊 总数据量: {total_frames_saved} 帧")
    print(f"📂 目录: {OUTPUT_DIR}")
    client.apply_batch([carla.command.DestroyActor(x) for x in npc_list])

if __name__ == "__main__":
    main()