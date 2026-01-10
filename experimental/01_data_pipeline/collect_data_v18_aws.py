import carla
import queue
import json
import os
import time
import math
import numpy as np
import random  # ✅ 修复：补充缺失的 random 模块

# ================= Town10HD 摩天大楼中心版 =================
OUTPUT_DIR = "dataset_town10_skyscraper"
MAP_NAME = "Town10HD"      
FRAMES_TO_RECORD = 1200    
CAM_WIDTH = 800
CAM_HEIGHT = 600
CAM_FOV = 90
# =====================================================

def build_projection_matrix(w, h, fov):
    focal = w / (2.0 * math.tan(math.radians(fov) / 2.0))
    K = np.identity(3)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = w / 2.0
    K[1, 2] = h / 2.0
    return K

def main():
    print(f"🚀 [Town10HD] 启动核心城区采集：修复版...")
    
    for folder in ['images', 'depths', 'lidars', 'sem_seg', 'poses']:
        os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

    np.savetxt(os.path.join(OUTPUT_DIR, 'intrinsics.txt'), build_projection_matrix(CAM_WIDTH, CAM_HEIGHT, CAM_FOV))

    client = carla.Client('localhost', 2000)
    client.set_timeout(60.0) 
    
    print("Loading Town10HD (约 30-60 秒)...")
    world = client.load_world(MAP_NAME)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05 
    world.apply_settings(settings)

    # ✅ 修复：提前获取蓝图库
    bp_lib = world.get_blueprint_library()
    carla_map = world.get_map()

    # --- [锁定 Town10HD 摩天大楼直道轨迹] ---
    # 起点选在 (-10.0, -50.0)，这是摩天大楼最密集的十字路口附近
    start_loc = carla.Location(x=-10.0, y=-50.0, z=2.0)
    target_wp = carla_map.get_waypoint(start_loc)
    ego_spawn = target_wp.transform
    ego_spawn.location.z += 1.0

    # 生成车辆
    ego_vehicle = world.spawn_actor(bp_lib.find('vehicle.tesla.model3'), ego_spawn)
    
    # Traffic Manager 配置
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    ego_vehicle.set_autopilot(True, tm.get_port())
    
    # 强制规划路径：不再追求绝对直线，而是跟随主干道的自然弯曲
    plan = []
    curr_wp = target_wp
    for _ in range(600): # 增加到 600 个点，覆盖约 1.2 公里
        next_wps = curr_wp.next(2.0)
        if not next_wps: break
        
        # 优化选择：如果有多个分支，我们选“最宽”的那条路（通常是主干道）
        # 或者选 z 坐标最高的（如果有立交桥）
        next_wp = sorted(next_wps, key=lambda x: x.lane_width, reverse=True)[0]
        plan.append(next_wp.transform.location)
        curr_wp = next_wp
        plan.append(curr_wp.transform.location)
    
    tm.set_path(ego_vehicle, plan) 
    tm.auto_lane_change(ego_vehicle, False) 
    tm.ignore_lights_percentage(ego_vehicle, 100.0) 
    tm.vehicle_percentage_speed_difference(ego_vehicle, -10.0)

    # 传感器挂载 (x=2.4)
    common_tf = carla.Transform(carla.Location(x=2.4, z=1.6))
    sensor_list = []
    qs = [queue.Queue() for _ in range(4)]
    blueprints = ['sensor.camera.rgb', 'sensor.camera.depth', 
                  'sensor.lidar.ray_cast', 'sensor.camera.semantic_segmentation']
    
    for i, bp_name in enumerate(blueprints):
        bp = bp_lib.find(bp_name)
        if 'camera' in bp_name:
            bp.set_attribute('image_size_x', str(CAM_WIDTH))
            bp.set_attribute('image_size_y', str(CAM_HEIGHT))
            bp.set_attribute('fov', str(CAM_FOV))
        elif 'lidar' in bp_name:
            bp.set_attribute('channels', '64')
            bp.set_attribute('range', '120')
            bp.set_attribute('points_per_second', '1300000')
            
        s = world.spawn_actor(bp, common_tf, attach_to=ego_vehicle)
        s.listen(qs[i].put)
        sensor_list.append(s)

    try:
        print("开始采集中心城区数据...")
        for i in range(FRAMES_TO_RECORD):
            world.tick()
            # 获取数据，Timeout 设为 3.0s 适配 Town10HD 加载压力
            data = [q.get(timeout=3.0) for q in qs]
            t = ego_vehicle.get_transform()
            
            ts = f"frame_{i:06d}"
            data[0].save_to_disk(f"{OUTPUT_DIR}/images/{ts}.jpg")
            data[1].save_to_disk(f"{OUTPUT_DIR}/depths/{ts}.png", carla.ColorConverter.LogarithmicDepth)
            data[2].save_to_disk(f"{OUTPUT_DIR}/lidars/{ts}.ply")
            data[3].save_to_disk(f"{OUTPUT_DIR}/sem_seg/{ts}.png", carla.ColorConverter.CityScapesPalette)

            pose = {
                "x": t.location.x, "y": t.location.y, "z": t.location.z, 
                "matrix": [[t.get_matrix()[r][c] for c in range(4)] for r in range(4)]
            }
            with open(f"{OUTPUT_DIR}/poses/{ts}.json", 'w') as f:
                json.dump(pose, f)

            if i % 100 == 0:
                print(f"Captured {i}/{FRAMES_TO_RECORD} | Location: Skyscraper Canyon")
                
    except Exception as e:
        print(f"❌ 运行出错: {e}")
    finally:
        print("清理环境...")
        settings.synchronous_mode = False
        world.apply_settings(settings)
        for s in sensor_list: s.destroy()
        ego_vehicle.destroy()
        print("Done.")

if __name__ == "__main__":
    main()