import carla
import random
import queue
import json
import os
import time
import math
import numpy as np
import traceback

# ================= V17 Town03 回归决战版配置 =================
# 策略：Town03 + 40车平衡密度 + 速度阶梯策略 + 海量短回合
OUTPUT_DIR = "dataset_e2e_aggressive"
MAP_NAME = "Town03"      # ✅ 回归 Town03
NUM_EPISODES = 15        # 50 个回合 (广撒网)
FRAMES_PER_EPISODE = 1000 # 短回合
TARGET_NPC_COUNT = 40    # 40 辆车 (Town03 的平衡点)
SPAWN_MIN_DIST = 15.0    # 适中距离
SPAWN_MAX_DIST = 150.0   # 适中范围

CAM_WIDTH = 800
CAM_HEIGHT = 600
CAM_FOV = 90
# ============================================

def build_projection_matrix(w, h, fov):
    focal = w / (2.0 * math.tan(math.radians(fov) / 2.0))
    K = np.identity(3)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = w / 2.0
    K[1, 2] = h / 2.0
    return K

def save_radar_data(radar_data, path):
    points = []
    for detection in radar_data:
        points.append({
            'depth': detection.depth,
            'azimuth': detection.azimuth,
            'altitude': detection.altitude,
            'velocity': detection.velocity
        })
    with open(path, 'w') as f:
        json.dump(points, f)

def main():
    print(f"🚀 启动 V17 Town03 回归版 (40 NPC, 速度阶梯, 50x1000帧)...")
    print(f"⚠️ 核心任务：海量采集后进行人工筛选和剪辑！")
    
    for folder in ['images', 'depths', 'radars', 'controls', 'poses']:
        os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)
    np.savetxt(os.path.join(OUTPUT_DIR, 'intrinsics.txt'), build_projection_matrix(CAM_WIDTH, CAM_HEIGHT, CAM_FOV))

    client = carla.Client('localhost', 2000)
    client.set_timeout(120.0)

    # 加载地图 Town03
    world = client.get_world()
    if MAP_NAME not in world.get_map().name:
        print(f"Loading map: {MAP_NAME} (这可能需要几秒钟)...")
        client.load_world(MAP_NAME)
        world = client.get_world()
        time.sleep(5)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    settings.no_rendering_mode = True # 建议开启以加快采集
    world.apply_settings(settings)

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.global_percentage_speed_difference(0)

    total_frame_count = 0

    for episode in range(NUM_EPISODES):
        print(f"\n🎬 --- Starting Episode {episode+1}/{NUM_EPISODES} ---")
        random.seed(episode * 4000) # 新种子
        tm.set_random_device_seed(episode * 4000)

        log_path = f"/data/replay_log_v17_ep{episode}.log"
        print(f"Recording log to host: {log_path}")
        client.start_recorder(log_path, True)

        actor_list = []
        sensor_list = []
        
        try:
            bp_lib = world.get_blueprint_library()
            all_spawn_points = world.get_map().get_spawn_points()
            
            current_npc_count = TARGET_NPC_COUNT
            if len(all_spawn_points) < current_npc_count + 5:
                current_npc_count = max(0, len(all_spawn_points) - 5)

            # --- A. 生成 Ego 车 ---
            print("Spawning Ego vehicle...")
            ego_bp = bp_lib.find('vehicle.tesla.model3')
            if ego_bp is None: raise RuntimeError("Could not find Ego blueprint!")
            ego_bp.set_attribute('role_name', 'hero')
            ego_spawn_point = random.choice(all_spawn_points)
            ego_vehicle = world.spawn_actor(ego_bp, ego_spawn_point)
            actor_list.append(ego_vehicle)
            world.tick()

            # --- B. 生成 NPC (以 Ego 为中心) ---
            print(f"Spawning {current_npc_count} NPCs around Ego...")
            ego_loc = ego_vehicle.get_location()
            nearby_points = [sp for sp in all_spawn_points if SPAWN_MIN_DIST <= sp.location.distance(ego_loc) <= SPAWN_MAX_DIST]
            random.shuffle(nearby_points)
            
            if len(nearby_points) < current_npc_count:
                far_points = [sp for sp in all_spawn_points if sp not in nearby_points and sp != ego_spawn_point]
                random.shuffle(far_points)
                needed = current_npc_count - len(nearby_points)
                nearby_points.extend(far_points[:needed])

            selected_points = nearby_points[:current_npc_count]

            # 生成 NPC
            npc_bps = bp_lib.filter("vehicle.*")
            npc_bps = [x for x in npc_bps if int(x.get_attribute('number_of_wheels')) == 4]

            spawned_npcs = []
            for sp in selected_points:
                npc = world.try_spawn_actor(random.choice(npc_bps), sp)
                if npc:
                    actor_list.append(npc)
                    spawned_npcs.append(npc)
            print(f"Successfully spawned {len(spawned_npcs)} NPCs.")
            
            # ================= TM 策略设置 (速度阶梯策略) =================
            print("Configuring Traffic Manager with Logical Speed Tiers...")
            
            # 1. Ego 策略 (梯队二：中等快车)
            ego_target_speed_diff = -15.0 
            ego_vehicle.set_autopilot(True, tm.get_port())
            tm.auto_lane_change(ego_vehicle, True)
            tm.vehicle_percentage_speed_difference(ego_vehicle, ego_target_speed_diff)
            tm.distance_to_leading_vehicle(ego_vehicle, 3.5) # Town03 可以稍近点
            tm.ignore_lights_percentage(ego_vehicle, 0.0)   # ✅ 严格遵守红绿灯

            # 2. NPC 策略 (梯队一 & 梯队三)
            for i, npc in enumerate(spawned_npcs):
                npc.set_autopilot(True, tm.get_port())
                tm.auto_lane_change(npc, True)
                
                if i % 2 == 0: # 慢车路障
                    speed_diff = random.uniform(10.0, 40.0)
                    tm.distance_to_leading_vehicle(npc, random.uniform(5.0, 8.0))
                else: # 极快车流
                    speed_diff = random.uniform(-35.0, -20.0)
                    tm.distance_to_leading_vehicle(npc, random.uniform(3.0, 5.0))
                
                tm.vehicle_percentage_speed_difference(npc, speed_diff)
            # ==========================================================

            # --- D. 安装传感器 ---
            print("Spawning sensors...")
            cam_bp = bp_lib.find('sensor.camera.rgb')
            if cam_bp is None: raise RuntimeError("Error: 'sensor.camera.rgb' not found.")
            cam_bp.set_attribute('image_size_x', str(CAM_WIDTH))
            cam_bp.set_attribute('image_size_y', str(CAM_HEIGHT))
            cam_bp.set_attribute('fov', str(CAM_FOV))
            cam_tf = carla.Transform(carla.Location(x=1.0, z=1.6))
            cam_rgb = world.spawn_actor(cam_bp, cam_tf, attach_to=ego_vehicle)
            
            depth_bp = bp_lib.find('sensor.camera.depth')
            if depth_bp is None: raise RuntimeError("Error: 'sensor.camera.depth' not found.")
            depth_bp.set_attribute('image_size_x', str(CAM_WIDTH))
            depth_bp.set_attribute('image_size_y', str(CAM_HEIGHT))
            depth_bp.set_attribute('fov', str(CAM_FOV))
            cam_depth = world.spawn_actor(depth_bp, cam_tf, attach_to=ego_vehicle)
            
            radar_bp = bp_lib.find('sensor.other.radar')
            if radar_bp is None: raise RuntimeError("Error: 'sensor.other.radar' not found.")
            radar_bp.set_attribute('horizontal_fov', str(60))
            radar_bp.set_attribute('vertical_fov', str(30))
            radar_bp.set_attribute('range', str(60))
            radar_tf = carla.Transform(carla.Location(x=-1.5, z=1.0), carla.Rotation(yaw=180))
            radar_rear = world.spawn_actor(radar_bp, radar_tf, attach_to=ego_vehicle)

            sensor_list.extend([cam_rgb, cam_depth, radar_rear])
            q_rgb, q_depth, q_radar = queue.Queue(), queue.Queue(), queue.Queue()
            cam_rgb.listen(q_rgb.put)
            cam_depth.listen(q_depth.put)
            radar_rear.listen(q_radar.put)

            # --- E. 采集主循环 ---
            print("Warmup (30 frames)...")
            for _ in range(30): world.tick()

            print(f"Recording Episode {episode+1}...")
            for frame_in_ep in range(FRAMES_PER_EPISODE):
                world.tick()
                try:
                    data_rgb = q_rgb.get(timeout=2.0)
                    data_depth = q_depth.get(timeout=2.0)
                    data_radar = q_radar.get(timeout=2.0)
                except queue.Empty:
                    print("Sensor data missed! Skipping frame.")
                    continue

                ego_tf = ego_vehicle.get_transform()
                ego_ctl = ego_vehicle.get_control()
                ego_vel = ego_vehicle.get_velocity()
                speed = 3.6 * math.sqrt(ego_vel.x**2 + ego_vel.y**2 + ego_vel.z**2)
                global_frame_id = total_frame_count

                data_rgb.save_to_disk(f"{OUTPUT_DIR}/images/{global_frame_id:06d}.jpg")
                data_depth.save_to_disk(f"{OUTPUT_DIR}/depths/{global_frame_id:06d}.png", carla.ColorConverter.LogarithmicDepth)
                save_radar_data(data_radar, f"{OUTPUT_DIR}/radars/{global_frame_id:06d}.json")
                
                # 在 control json 中增加 episode 信息，方便后续筛选
                with open(f"{OUTPUT_DIR}/controls/{global_frame_id:06d}.json", 'w') as f:
                    json.dump({
                        "throttle": ego_ctl.throttle, 
                        "steer": ego_ctl.steer, 
                        "brake": ego_ctl.brake, 
                        "speed": speed,
                        "episode": episode
                    }, f)
                with open(f"{OUTPUT_DIR}/poses/{global_frame_id:06d}.json", 'w') as f:
                    json.dump({"x": ego_tf.location.x, "y": ego_tf.location.y, "z": ego_tf.location.z, "pitch": ego_tf.rotation.pitch, "yaw": ego_tf.rotation.yaw, "roll": ego_tf.rotation.roll}, f)

                total_frame_count += 1
                if frame_in_ep % 200 == 0:
                    print(f"  Ep {episode+1}: {frame_in_ep}/{FRAMES_PER_EPISODE} | Speed: {speed:.1f} km/h")

        except Exception as e:
            print(f"Error in episode {episode}: {e}")
            traceback.print_exc()
        
        finally:
            print("Cleaning up episode actors...")
            if 'client' in locals(): client.stop_recorder()
            settings.synchronous_mode = False
            world.apply_settings(settings)
            time.sleep(0.5)
            for s in sensor_list:
                if s.is_alive: s.destroy()
            for a in actor_list:
                if a.is_alive: a.destroy()
            settings.synchronous_mode = True
            world.apply_settings(settings)
            print("Cleanup done. Waiting for next episode...")
            time.sleep(1)

    print(f"\n🎉 V17 Town03 回归采集完成！总计 {total_frame_count} 帧。")
    print(f"⚠️ 请务必进行人工筛选和剪辑，提取变道片段！")

if __name__ == '__main__':
    main()