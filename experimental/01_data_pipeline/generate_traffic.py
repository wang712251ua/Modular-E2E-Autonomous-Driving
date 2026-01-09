#!/usr/bin/env python

# Copyright (c) 2021 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""Example script to generate traffic in the simulation, with spawn config save/load for reproducibility"""

import glob
import os
import sys
import time
import json  # 新增: 用于保存/加载JSON配置
import subprocess

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla
import queue
import numpy as np
import math
import cv2  # 用于保存图像
import datetime

from carla import VehicleLightState as vls

import argparse
import logging
# from numpy import random
import random  # 标准库 random

# ---------------------------------------------------------------------------------
# 🌟 新增：YOLO 标签生成函数
# ---------------------------------------------------------------------------------

def get_actor_class_id(actor):
    """
    根据 actor.type_id 映射到 kitti_autodrive.yaml 中的 class_id
    0: car, 1: van, 2: truck, 3: pedestrian, 4: bicyclist, 
    5: motorcyclist, 6: traffic_light, 7: traffic_sign
    """
    if 'walker.pedestrian' in actor.type_id:
        return 3 # Pedestrian
    
    # --- 检查非 "Car" 的特例 ---
    if 'vehicle.ford.ambulance' in actor.type_id or 'vehicle.volkswagen.t2' in actor.type_id:
        return 1 # Van
    if 'vehicle.carlamotors.carlatrailer' in actor.type_id or 'vehicle.mercedes-benz.sprinter' in actor.type_id:
        return 2 # Truck
    if 'vehicle.harley-davidson.low_rider' in actor.type_id or 'vehicle.kawasaki.ninja' in actor.type_id:
        return 5 # Motorcyclist
    if 'vehicle.bh.crossbike' in actor.type_id or 'vehicle.diamondback.century' in actor.type_id:
        return 4 # Bicyclist

    # --- "Car" 的 Catch-All 逻辑 ---
    # 如果不是以上特例，但仍然是 vehicle，则归类为 Car
    if 'vehicle' in actor.type_id:
        return 0 # Car (Default)
        
    if 'traffic_light' in actor.type_id:
        return 6 # Traffic Light
    if 'traffic_sign' in actor.type_id:
        return 7 # Traffic Sign

    return -1 # 其他 (忽略)

# ======================================================================
# ★★ V6 最终修复版（修复 AttributeError + RayCast 逻辑）★★
# ======================================================================
def generate_yolo_labels(world, camera, image_width, image_height, frame_idx=0, debug_file=None, sem_data=None):

    yolo_labels = []

    # ---------- 1. Intrinsics ----------
    fov = float(camera.attributes["fov"])
    f = image_width / (2.0 * math.tan(math.radians(fov) / 2.0))
    cx, cy = image_width / 2.0, image_height / 2.0

    K = np.array([[f, 0, cx],
                  [0, f, cy],
                  [0, 0, 1]])

    # ---------- 2. Extrinsics ----------
    world2cam_ue = np.array(camera.get_transform().get_inverse_matrix())

    # Unreal → CV 转换矩阵
    ue2cv = np.array([
        [0,  1,  0, 0],   # Xcv = Y
        [0,  0, -1, 0],   # Ycv = -Z
        [1,  0,  0, 0],   # Zcv = X
        [0,  0,  0, 1]
    ])

    world2cam_cv = ue2cv @ world2cam_ue

    # Ego ID
    ego_id = camera.parent.id if camera.parent else -1
    camera_loc = camera.get_transform().location

    # ----------- debug header ----------
    if debug_file and frame_idx < 10:
        debug_file.write(f"\n================ Frame {frame_idx} ================\n")

    # ---------- 3. Filter Actors ----------
    actors = world.get_actors()
    relevant_actors = [
        a for a in actors if (
            'vehicle' in a.type_id or 
            'walker' in a.type_id or 
            'traffic_light' in a.type_id or 
            'traffic.traffic_light' in a.type_id
        )
    ]

    for actor in relevant_actors:

        type_name = actor.type_id
        if actor.id == ego_id:
            continue

        class_id = get_actor_class_id(actor)
        if class_id == -1:
            continue

        # ----------- A. 距离 (用 min vert dist, 放宽到150m) -----------
        bb = actor.bounding_box
        verts = bb.get_world_vertices(actor.get_transform())
        min_dist = min(vert.distance(camera_loc) for vert in verts)
        if min_dist > 150:
            if debug_file and frame_idx < 10:
                debug_file.write(f"[DIST] Actor {actor.id} {type_name}: REJECT too far ({min_dist:.1f}m)\n")
            continue
        if min_dist < 1.5:
            if debug_file and frame_idx < 10:
                debug_file.write(f"[DIST] Actor {actor.id} {type_name}: REJECT too close ({min_dist:.1f}m)\n")
            continue

        # ----------- B. RayCast 遮挡检查 (加 traffic_light) ----------
        is_occluded = False
        hit_info = "None"

        if ('vehicle' in type_name) or ('walker' in type_name) or ('traffic_light' in type_name) or ('traffic.traffic_light' in type_name):
            # cast_ray 返回的是 LabelledPoint 列表，只包含 location 和 label
            # 它只检测静态地图物体，检测不到动态 Actor
            hits = world.cast_ray(camera_loc, actor.get_transform().location)
            for hit in hits:
                # 检查 hit.label 是否属于遮挡物
                # 我们过滤掉路面(Roads/Sidewalks)和标线，除此之外的垂直物体都算遮挡
                if hit.label in [
                    carla.CityObjectLabel.Buildings,
                    carla.CityObjectLabel.Fences,
                    carla.CityObjectLabel.Walls,
                    carla.CityObjectLabel.Terrain,
                    carla.CityObjectLabel.Vegetation,
                    carla.CityObjectLabel.Static,
                    carla.CityObjectLabel.Poles,
                    carla.CityObjectLabel.GuardRail,
                    carla.CityObjectLabel.Bridge,
                    carla.CityObjectLabel.Ground
                ]:
                    is_occluded = True
                    hit_info = str(hit.label)
                    break

        if is_occluded:
            if debug_file and frame_idx < 10:
                debug_file.write(f"[RAY] Actor {actor.id} {type_name}: OCCLUDED by {hit_info}\n")
            continue

        # ----------- C. Bounding box 投影 ----------
        pts_2d = []
        verts_debug = []  # store for debug

        for vert in verts:

            Pw = np.array([vert.x, vert.y, vert.z, 1.0])

            Pc_ue = world2cam_ue @ Pw     # Unreal camera
            Pc_cv = ue2cv @ Pc_ue         # CV camera

            X, Y, Z, _ = Pc_cv

            # ---- Debug each vertex ----
            verts_debug.append((vert.x, vert.y, vert.z, Pc_ue.copy(), Pc_cv.copy()))

            if Z <= 1.0:  # 提高阈值
                # Z <=0 means behind camera or flipped
                continue

            # Normalize & Project
            xn = X / Z
            yn = Y / Z

            # ---- 过滤 outlier xn/yn ----
            if abs(xn) > 5.0 or abs(yn) > 5.0:
                continue  # discard outlier point

            u = xn * f + cx
            v = yn * f + cy

            pts_2d.append([u, v])

        # If <3 vertices, ignore
        if len(pts_2d) < 3:
            if debug_file and frame_idx < 10:
                debug_file.write(f"[PROJ] Actor {actor.id} {type_name}: too few visible verts ({len(pts_2d)})\n")
            continue

        pts = np.array(pts_2d)
        xmin, xmax = np.min(pts[:,0]), np.max(pts[:,0])
        ymin, ymax = np.min(pts[:,1]), np.max(pts[:,1])

        w_px = xmax - xmin
        h_px = ymax - ymin

        if sem_data is not None:
            x1, y1, x2, y2 = max(0, int(xmin)), max(0, int(ymin)), min(image_width-1, int(xmax)), min(image_height-1, int(ymax))
            if x2 <= x1 or y2 <= y1: continue
            crop = sem_data[y1:y2, x1:x2]
            # CARLA IDs: 4=Pedestrian, 10=Vehicles, 12=TrafficSign, 18=TrafficLight
            sem_id_map = {
                0: 10, # Car -> Vehicle
                1: 10, # Van -> Vehicle
                2: 10, # Truck -> Vehicle
                3: 4,  # Pedestrian -> Pedestrian
                4: 10, # Bicyclist -> Vehicle (CARLA 把骑行者也算 Vehicle，或者用 4) -> 建议先试 10
                5: 10, # Motorcyclist -> Vehicle
                6: 18, # TrafficLight -> TrafficLight (ID 18)
                7: 12  # TrafficSign -> TrafficSign
            }
            target_id = sem_id_map.get(class_id, 0)
            visible_pixels = np.sum(crop == target_id)
            total_pixels = crop.size
            visible_ratio = visible_pixels / total_pixels if total_pixels > 0 else 0
            if visible_ratio < 0.3:
                if debug_file: debug_file.write(f"[SEM] Actor {actor.id} {type_name}: Skip (ratio {visible_ratio:.2f} <0.3)\n")
                continue
            
        # ---- size filter ----
        if w_px < 5 or h_px < 5:
            if debug_file and frame_idx < 10:
                debug_file.write(f"[SIZE] Actor {actor.id}: TOO SMALL ({w_px:.1f}x{h_px:.1f})\n")
            continue

        # ----- convert to YOLO -----
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(image_width - 1, xmax)
        ymax = min(image_height - 1, ymax)

        cx_n = (xmin + xmax) / 2 / image_width
        cy_n = (ymin + ymax) / 2 / image_height
        w_n  = (xmax - xmin) / image_width
        h_n  = (ymax - ymin) / image_height

        # ---- sanity check for huge bbox ----
        if w_n > 0.8 or h_n > 0.8:
            if debug_file and frame_idx < 10:
                debug_file.write(f"[SANITY] Actor {actor.id} {type_name}: REJECT huge norm ({w_n:.2f}x{h_n:.2f})\n")
            continue

        # ---- record successful ----
        if debug_file and frame_idx < 10:
            debug_file.write(f"[OK] Actor {actor.id} {type_name} Dist={min_dist:.1f}m Size=({w_px:.1f}x{h_px:.1f})\n")

        yolo_labels.append(f"{class_id} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}")

    return yolo_labels


def get_actor_blueprints(world, filter, generation):
    bps = world.get_blueprint_library().filter(filter)

    if generation.lower() == "all":
        return bps

    if len(bps) == 1:
        return bps

    try:
        int_generation = int(generation)
        if int_generation in [1, 2, 3]:
            bps = [x for x in bps if int(x.get_attribute('generation')) == int_generation]
            return bps
        else:
            print("   Warning! Actor Generation is not valid. No actor will be spawned.")
            return []
    except:
        print("   Warning! Actor Generation is not valid. No actor will be spawned.")
        return []
    
# 新增：模型控制函数
def get_control_from_model(ego_vehicle, world, image_queue=None, lidar_queue=None):  # 增加队列参数以获取传感器数据
    # 先简单实现直线运动（throttle=0.5, steer=0, brake=0）
    control = carla.VehicleControl()
    control.throttle = 0.5  # 加速前进
    control.steer = 0.0     # 直行无转向
    control.brake = 0.0     # 无刹车
    # 静止不动选项：注释上面三行，启用下面
    # control.throttle = 0.0
    # control.steer = 0.0
    # control.brake = 1.0   # 刹车锁定
    
    # 验证传感器抱怨数据接收
    if image_queue is not None:
        try:
            image = image_queue.get_nowait()  # 非阻塞获取
            # print(f"Received image data: frame {image.frame}, size {image.width}x{image.height}")
            image_queue.put(image)  # 放回队列以免影响其他逻辑
        except queue.Empty:
            print("No image data available")
    
    if lidar_queue is not None:
        try:
            lidar_data = lidar_queue.get_nowait()
            points = np.frombuffer(lidar_data.raw_data, dtype=np.dtype('f4')).reshape(-1, 4)
            # print(f"Received LiDAR data: {points.shape[0]} points")
            lidar_queue.put(lidar_data)  # 放回队列
        except queue.Empty:
            print("No LiDAR data available")
    
    # 将来替换为真实模型：如
    # sensor_data = 处理图像/LiDAR
    # control.throttle, control.steer, control.brake = model.predict(sensor_data)
    return control

def main():
    argparser = argparse.ArgumentParser(
        description=__doc__)
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '-n', '--number-of-vehicles',
        metavar='N',
        default=30,
        type=int,
        help='Number of NPC vehicles (default: 30)')  # 修改: 默认NPC数，+1 ego
    argparser.add_argument(
        '-w', '--number-of-walkers',
        metavar='W',
        default=10,
        type=int,
        help='Number of walkers (default: 10)')
    argparser.add_argument(
        '--safe',
        action='store_true',
        help='Avoid spawning vehicles prone to accidents')
    argparser.add_argument(
        '--filterv',
        metavar='PATTERN',
        default='vehicle.*',
        help='Filter vehicle model (default: "vehicle.*")')
    argparser.add_argument(
        '--generationv',
        metavar='G',
        default='All',
        help='restrict to certain vehicle generation (values: "1","2","All" - default: "All")')
    argparser.add_argument(
        '--filterw',
        metavar='PATTERN',
        default='walker.pedestrian.*',
        help='Filter pedestrian type (default: "walker.pedestrian.*")')
    argparser.add_argument(
        '--generationw',
        metavar='G',
        default='2',
        help='restrict to certain pedestrian generation (values: "1","2","All" - default: "2")')
    argparser.add_argument(
        '--tm-port',
        metavar='P',
        default=8000,
        type=int,
        help='Port to communicate with TM (default: 8000)')
    argparser.add_argument(
        '--asynch',
        action='store_true',
        help='Activate asynchronous mode execution')
    argparser.add_argument(
        '--hybrid',
        action='store_true',
        help='Activate hybrid mode for Traffic Manager')
    argparser.add_argument(
        '-s', '--seed',
        metavar='S',
        type=int,
        help='Set random device seed and deterministic mode for Traffic Manager')
    argparser.add_argument(
        '--seedw',
        metavar='S',
        default=0,
        type=int,
        help='Set the seed for pedestrians module')
    argparser.add_argument(
        '--car-lights-on',
        action='store_true',
        default=False,
        help='Enable automatic car light management')
    argparser.add_argument(
        '--respawn',
        action='store_true',
        default=False,
        help='Automatically respawn dormant vehicles (only in large maps)')
    argparser.add_argument(
        '--no-rendering',
        action='store_true',
        default=False,
        help='Activate no rendering mode')
    argparser.add_argument(
        '--num-frames',
        metavar='F',
        default=1200,
        type=int,
        help='Number of frames to simulate (default: 1200)')
    argparser.add_argument(
        '--save-config',
        type=str,
        default="",
        help='Path to save spawn configuration JSON (first run)')  # 新增: 保存配置参数
    argparser.add_argument(
        '--spawn-config',
        type=str,
        default="",
        help='Path to load spawn configuration JSON (replay run)')  # 新增: 加载配置参数
    argparser.add_argument(
        '--recorder-filename',
        type=str,
        default="trajectory.log",
        help='Recorder filename')
    argparser.add_argument(
        '--recorder-time',
        type=int,
        default=600,
        help='Recorder duration in seconds')
    argparser.add_argument(
        '--csv-output',
        type=str,
        default="ego_control.csv",
        help='CSV file for ego control signals')
    argparser.add_argument(
        '--output-dir',
        type=str,
        default="output",
        help='Base output directory (default: output)')
    argparser.add_argument(
        '--load-only',
        action='store_true',
        help='Only load map and set weather, no spawn')
    argparser.add_argument(
        '--spawn-only',
        action='store_true',
        help='Only spawn actors, assume map loaded')
    argparser.add_argument(
        '--manual-control',
        action='store_true',
        default=False,
        help='If set, Ego vehicle is spawned without autopilot and controlled by the model.')    

    args = argparser.parse_args()

    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)

    vehicles_list = []
    walkers_list = []
    all_id = []
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    synchronous_master = False

    spawn_config = {}  # 新增: 用于保存或加载的配置字典
    if args.load_only:
        print("Load only mode activated - only loading map and weather")
    if args.spawn_only:
        print("Spawn only mode activated - assuming map is loaded, only spawning actors")

    try:
        # 新增: 如果指定 --spawn-config，从JSON加载配置
        if args.spawn_config:
            with open(args.spawn_config, 'r') as f:
                spawn_config = json.load(f)
            print(f"Loaded spawn config from {args.spawn_config}")
            if 'seed' in spawn_config:
                args.seed = spawn_config['seed']
                random.seed(args.seed)
        else:
            # 新增: 设置种子并记录
            random.seed(args.seed if args.seed is not None else int(time.time()))
            spawn_config['seed'] = args.seed if args.seed is not None else int(time.time())

        world = client.get_world()
        if not args.spawn_only:
            current_map = world.get_map().name
            desired_map = 'Town03'
            if desired_map not in current_map:
                try:
                    print("Attempting map load via Python API...")
                    client.load_world(desired_map)
                    # 循环等待加载完成
                    for _ in range(60):  # 最多 120s
                        time.sleep(2)
                        try:
                            world = client.get_world()
                            new_map = world.get_map().name
                            if desired_map in new_map:
                                print(f"Map loaded via Python API after wait: {new_map}")
                                break
                        except Exception as e:
                            print(f"Wait error: {e}")
                    else:
                        print("Map load timed out via Python API")
                except RuntimeError as e:
                    print(f"Map load failed: {e}")
            weather = carla.WeatherParameters.ClearNoon
            world.set_weather(weather)        
            time.sleep(5)
            print("Current weather: " + str(world.get_weather()))

        if not args.load_only:
            spawn_config['map'] = world.get_map().name  # 新增: 记录当前地图
            spawn_config['weather'] = 'ClearNoon'  # 新增: 记录天气
            traffic_manager = client.get_trafficmanager(args.tm_port)
            # 优化TM生成复杂行为
            traffic_manager.global_percentage_speed_difference(-30.0)  # 全局超速30%，促超车
            traffic_manager.set_global_distance_to_leading_vehicle(4.0)  # 近距离，促避让
            traffic_manager.set_hybrid_physics_mode(True)  # 混合物理，30辆不卡
            traffic_manager.set_hybrid_physics_radius(50.0)  # 50m内全物理
            for actor_id in vehicles_list[1:]:  # 跳过ego，NPC更激进
                actor = world.get_actor(actor_id)
                traffic_manager.auto_lane_change(actor, True)  # 强制变道
                traffic_manager.vehicle_percentage_speed_difference(actor, random.uniform(-50, 0))  # 随机超速
                traffic_manager.distance_to_leading_vehicle(actor, random.uniform(1.0, 3.0))  # 随机小距离
            # traffic_manager.set_global_distance_to_leading_vehicle(2.5)
            if args.respawn:
                traffic_manager.set_respawn_dormant_vehicles(True)
            if args.hybrid:
                traffic_manager.set_hybrid_physics_mode(True)
                traffic_manager.set_hybrid_physics_radius(70.0)
            if args.seed is not None:
                traffic_manager.set_random_device_seed(args.seed)

            settings = world.get_settings()
            if not args.asynch:
                traffic_manager.set_synchronous_mode(True)
                if not settings.synchronous_mode:
                    synchronous_master = True
                    settings.synchronous_mode = True
                    settings.fixed_delta_seconds = 0.1
            world.apply_settings(settings)

            blueprints = get_actor_blueprints(world, args.filterv, args.generationv)
            if not blueprints:
                raise ValueError("Couldn't find any vehicles with the specified filters")
            blueprintsWalkers = get_actor_blueprints(world, args.filterw, args.generationw)
            if not blueprintsWalkers:
                raise ValueError("Couldn't find any walkers with the specified filters")

            if args.safe:
                blueprints = [x for x in blueprints if x.get_attribute('base_type') == 'car']

            blueprints = sorted(blueprints, key=lambda bp: bp.id)

            spawn_points = world.get_map().get_spawn_points()
            if not spawn_points:
                raise ValueError("Map has no spawn points!")

            # 2. 🌟 修正：为 Ego 随机选择一个出生点
            #    (random.choice 受 $SEED 影响，确保每次运行都不同)
            ego_transform = random.choice(spawn_points)
            ego_transform.location.z += 0.5 # 抬高 0.5m 避免生成时与地面碰撞
            spawn_points.remove(ego_transform) # 确保 NPC 不会刷在 Ego 身上
            
            print(f"Ego Ego spawned at: {ego_transform.location}")

            # 3. 🌟 修正：为 NPC 查找 Ego 周围 100 米内的出生点
            npc_spawn_points = [
                p for p in spawn_points 
                if p.location.distance(ego_transform.location) < 150.0
            ]
            
            if len(npc_spawn_points) < args.number_of_vehicles:
                # 如果 Ego 周围的点不够 (例如 Ego 刷在了地图边缘)，则从地图剩余点中补充
                print(f"Warning: Only {len(npc_spawn_points)} spawn points found near Ego. Supplementing from full map.")
                needed = args.number_of_vehicles - len(npc_spawn_points)
                # 从不在附近的点中补充
                far_points = [p for p in spawn_points if p.location.distance(ego_transform.location) >= 150.0]
                npc_spawn_points.extend(random.sample(far_points, min(needed, len(far_points))))

            print(f"Using {len(npc_spawn_points)} spawn points for {args.number_of_vehicles} NPCs near Ego.")

            num_vehicles = args.number_of_vehicles + 1  # +1 for ego
            if args.spawn_config:
                num_vehicles = len(spawn_config.get('npc_vehicles', [])) + (1 if 'ego' in spawn_config else 0)
            if num_vehicles > len(spawn_points):
                logging.warning(f'requested {num_vehicles} vehicles, but could only find {len(spawn_points)} spawn points')
                num_vehicles = len(spawn_points)

            SpawnActor = carla.command.SpawnActor
            SetAutopilot = carla.command.SetAutopilot
            FutureActor = carla.command.FutureActor

            # Spawn vehicles (ego + NPC)
            batch = []
            if not args.spawn_config:
                spawn_config['ego'] = None
                spawn_config['npc_vehicles'] = []

            # Ego spawn
            blueprint = random.choice(blueprints)
            if blueprint.has_attribute('color'):
                color = random.choice(blueprint.get_attribute('color').recommended_values)
                blueprint.set_attribute('color', color)
            blueprint.set_attribute('role_name', 'hero')
            attributes = {'color': color} if blueprint.has_attribute('color') else {}
            batch.append(SpawnActor(blueprint, ego_transform).then(SetAutopilot(FutureActor, True, traffic_manager.get_port())))
            spawn_config['ego'] = {
                'blueprint': blueprint.id,
                'role_name': 'hero',
                'attributes': attributes,
                'location': {'x': ego_transform.location.x, 'y': ego_transform.location.y, 'z': ego_transform.location.z},
                'rotation': {'pitch': ego_transform.rotation.pitch, 'yaw': ego_transform.rotation.yaw, 'roll': ego_transform.rotation.roll}
            }
            print(f"Ego spawned at {ego_transform.location}")  # Debug

            # NPC spawn
            # for _ in range(args.number_of_vehicles):
                # if not npc_spawn_points:
                #     print(f"Warning: No more spawn points for NPC, stopping at {len(spawn_config['npc_vehicles'])} NPCs")
                #     break
                # blueprint = random.choice(blueprints)
                # if blueprint.has_attribute('color'):
                #     color = random.choice(blueprint.get_attribute('color').recommended_values)
                #     blueprint.set_attribute('color', color)
                # if blueprint.has_attribute('driver_id'):
                #     driver_id = random.choice(blueprint.get_attribute('driver_id').recommended_values)
                #     blueprint.set_attribute('driver_id', driver_id)
                # blueprint.set_attribute('role_name', 'autopilot')
                # transform = random.choice(npc_spawn_points)
                # attributes = {'color': color} if blueprint.has_attribute('color') else {}
                # if blueprint.has_attribute('driver_id'):
                #     attributes['driver_id'] = driver_id
                # batch.append(SpawnActor(blueprint, transform).then(SetAutopilot(FutureActor, True, traffic_manager.get_port())))
                # spawn_config['npc_vehicles'].append({
                #     'blueprint': blueprint.id,
                #     'role_name': 'autopilot',
                #     'attributes': attributes,
                #     'location': {'x': transform.location.x, 'y': transform.location.y, 'z': transform.location.z},
                #     'rotation': {'pitch': transform.rotation.pitch, 'yaw': transform.rotation.yaw, 'roll': transform.rotation.roll}
                # })
                # npc_spawn_points.remove(transform)

            if args.spawn_config:
                with open(args.spawn_config, 'r') as f:
                    spawn_config = json.load(f)
                print(f"Loaded spawn config from {args.spawn_config}")

                if 'seed' in spawn_config:
                    args.seed = spawn_config['seed']
                    random.seed(args.seed)
                    if args.seedw:
                        world.set_pedestrians_seed(args.seedw)

                # Ego replay (忽略旧 id)
                if 'ego' in spawn_config:
                    ego_data = spawn_config['ego']
                    blueprint = world.get_blueprint_library().find(ego_data['blueprint'])
                    for attr, value in ego_data['attributes'].items():
                        blueprint.set_attribute(attr, value)
                    blueprint.set_attribute('role_name', ego_data.get('role_name', 'hero'))
                    transform = carla.Transform(
                        carla.Location(**ego_data['location']),
                        carla.Rotation(**ego_data['rotation'])
                    )

                    success = False
                    retries = 0
                    while not success and retries < 5:
                        response = client.apply_batch_sync([SpawnActor(blueprint, transform).then(SetAutopilot(FutureActor, True, traffic_manager.get_port()))], synchronous_master)[0]
                        if response.error:
                            logging.error(f"Ego replay retry {retries+1}/5 failed: {response.error}")
                            retries += 1
                            transform.location.z += 0.1
                        else:
                            success = True
                            vehicles_list.append(response.actor_id)
                            ego_data['actor_id'] = response.actor_id
                            ego_data['spawn_success'] = True

                    if not success:
                        ego_data['spawn_success'] = False
                        print("Ego replay spawn failed after retries")

                # NPC replay (忽略旧 id)
                for npc_data in spawn_config.get('npc_vehicles', []):
                    blueprint = world.get_blueprint_library().find(npc_data['blueprint'])
                    for attr, value in npc_data['attributes'].items():
                        blueprint.set_attribute(attr, value)
                    blueprint.set_attribute('role_name', npc_data.get('role_name', 'autopilot'))
                    transform = carla.Transform(
                        carla.Location(**npc_data['location']),
                        carla.Rotation(**npc_data['rotation'])
                    )

                    success = False
                    retries = 0
                    while not success and retries < 5:
                        response = client.apply_batch_sync([SpawnActor(blueprint, transform).then(SetAutopilot(FutureActor, True, traffic_manager.get_port()))], synchronous_master)[0]
                        if response.error:
                            logging.error(f"NPC replay retry {retries+1}/5 failed: {response.error}")
                            retries += 1
                            transform.location.z += 0.1
                        else:
                            success = True
                            vehicles_list.append(response.actor_id)
                            npc_data['actor_id'] = response.actor_id
                            npc_data['spawn_success'] = True

                    if not success:
                        npc_data['spawn_success'] = False
                        print("NPC replay spawn failed after retries")

                # 保存更新 JSON (覆盖原文件)
                with open(args.spawn_config, 'w') as f:
                    json.dump(spawn_config, f, indent=4)
                print(f"Updated spawn config saved to {args.spawn_config}")
            else:
                # 新增: 生成ego车辆（第一个spawn点）
                # 生成 ego，用固定位置（这里用 JSON 里第一个 NPC 的点）
                spawn_config['ego'] = None
                spawn_config['npc_vehicles'] = []

                # (A) 生成 Ego 车辆 (使用 V14 的 'ego_transform')
                # 固定 ego 模型为 Tesla Model 3
                blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")

                # 设置属性（颜色等）
                attributes = {}
                if blueprint.has_attribute('color'):
                    color = random.choice(blueprint.get_attribute('color').recommended_values)
                    blueprint.set_attribute('color', color)
                    attributes['color'] = color
                if blueprint.has_attribute('driver_id'):
                    driver_id = random.choice(blueprint.get_attribute('driver_id').recommended_values)
                    blueprint.set_attribute('driver_id', driver_id)
                    attributes['driver_id'] = driver_id

                blueprint.set_attribute('role_name', 'hero')

                # spawn ego，带重试机制
                success = False
                retries = 0
                while not success and retries < 5:
                    # 只有在不需要手动控制时才添加 SetAutopilot
                    spawn_command = SpawnActor(blueprint, ego_transform)
                    if not args.manual_control:
                        # 默认行为（Autopilot）
                        spawn_command = spawn_command.then(
                            SetAutopilot(FutureActor, True, traffic_manager.get_port()))

                    response = client.apply_batch_sync(
                        [spawn_command],
                        synchronous_master
                    )[0]

                    if response.error:
                        logging.error(f"Ego spawn retry {retries+1}/5 failed: {response.error}")
                        retries += 1
                        ego_transform.location.z += 0.1  # 往上抬一点，避免碰撞失败
                    else:
                        success = True
                        vehicles_list.append(response.actor_id)  # 记得把 ego 加入 vehicles_list

                        # 挂载左RGB相机 (image_02)
                        camera_bp = world.get_blueprint_library().find('sensor.camera.rgb')
                        camera_bp.set_attribute('image_size_x', '1242')
                        camera_bp.set_attribute('image_size_y', '375')
                        camera_bp.set_attribute('fov', '81.43')
                        camera_bp.set_attribute('sensor_tick', '0.1')
                        camera_transform = carla.Transform(carla.Location(x=1.50, y=-0.266, z=1.65))
                        camera = world.spawn_actor(camera_bp, camera_transform, attach_to=world.get_actor(vehicles_list[0]))  # 假设ego是vehicles_list[0]
                        image_queue = queue.Queue()
                        camera.listen(image_queue.put)
                        sem_queue = queue.Queue()
                        actor_list = []  # 定义 actor_list
                        blueprint_library = world.get_blueprint_library()  # 定义 blueprint_library
                        sem_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
                        sem_bp.set_attribute('image_size_x', '1242')
                        sem_bp.set_attribute('image_size_y', '375')
                        sem_bp.set_attribute('fov', '81.43')
                        sem = world.spawn_actor(sem_bp, camera_transform, attach_to=world.get_actor(vehicles_list[0]))
                        actor_list.append(sem)
                        sem.listen(lambda data: sem_queue.put(np.frombuffer(data.raw_data, dtype=np.uint8).reshape(data.height, data.width, 4)[:, :, 0]))  # ID channel
                        # 挂载右彩色RGB (image_03)
                        camera_right_bp = world.get_blueprint_library().find('sensor.camera.rgb')
                        camera_right_bp.set_attribute('image_size_x', '1242')
                        camera_right_bp.set_attribute('image_size_y', '375')
                        camera_right_bp.set_attribute('fov', '81.43')
                        camera_right_bp.set_attribute('sensor_tick', '0.1')
                        camera_right_transform = carla.Transform(carla.Location(x=1.50, y=0.266, z=1.65))
                        camera_right = world.spawn_actor(camera_right_bp, camera_right_transform, attach_to=world.get_actor(vehicles_list[0]))
                        image_right_queue = queue.Queue()
                        camera_right.listen(image_right_queue.put)

                        # 挂载左灰度RGB (image_00, 转灰)
                        camera_gray_left_bp = world.get_blueprint_library().find('sensor.camera.rgb')
                        camera_gray_left_bp.set_attribute('image_size_x', '1242')
                        camera_gray_left_bp.set_attribute('image_size_y', '375')
                        camera_gray_left_bp.set_attribute('fov', '81.43')
                        camera_gray_left_bp.set_attribute('sensor_tick', '0.1')
                        camera_gray_left_transform = carla.Transform(carla.Location(x=1.50, y=-0.266, z=1.65))  # 同左彩
                        camera_gray_left = world.spawn_actor(camera_gray_left_bp, camera_gray_left_transform, attach_to=world.get_actor(vehicles_list[0]))
                        image_gray_left_queue = queue.Queue()
                        camera_gray_left.listen(image_gray_left_queue.put)

                        # 挂载右灰度RGB (image_01, 转灰)
                        camera_gray_right_bp = world.get_blueprint_library().find('sensor.camera.rgb')
                        camera_gray_right_bp.set_attribute('image_size_x', '1242')
                        camera_gray_right_bp.set_attribute('image_size_y', '375')
                        camera_gray_right_bp.set_attribute('fov', '81.43')
                        camera_gray_right_bp.set_attribute('sensor_tick', '0.1')
                        camera_gray_right_transform = carla.Transform(carla.Location(x=1.50, y=0.266, z=1.65))  # 同右彩
                        camera_gray_right = world.spawn_actor(camera_gray_right_bp, camera_gray_right_transform, attach_to=world.get_actor(vehicles_list[0]))
                        image_gray_right_queue = queue.Queue()
                        camera_gray_right.listen(image_gray_right_queue.put)

                        # 挂载LiDAR (velodyne)
                        lidar_bp = world.get_blueprint_library().find('sensor.lidar.ray_cast')
                        lidar_bp.set_attribute('channels', '64')
                        lidar_bp.set_attribute('rotation_frequency', '10')
                        lidar_bp.set_attribute('points_per_second', '130000')
                        lidar_bp.set_attribute('upper_fov', '2')
                        lidar_bp.set_attribute('lower_fov', '-24.8')
                        lidar_bp.set_attribute('sensor_tick', '0.1')
                        lidar_transform = carla.Transform(carla.Location(x=1.50, y=0.0, z=1.73))
                        lidar = world.spawn_actor(lidar_bp, lidar_transform, attach_to=world.get_actor(vehicles_list[0]))
                        lidar_queue = queue.Queue()
                        lidar.listen(lidar_queue.put)

                        # 挂载IMU
                        imu_bp = world.get_blueprint_library().find('sensor.other.imu')
                        imu_bp.set_attribute('sensor_tick', '0.01')  # IMU 100Hz（KITTI OXTS等价）
                        imu_transform = carla.Transform(carla.Location(x=0, y=0, z=0))
                        imu = world.spawn_actor(imu_bp, imu_transform, attach_to=world.get_actor(vehicles_list[0]))
                        imu_queue = queue.Queue()
                        imu.listen(imu_queue.put)

                        # 挂载GNSS
                        gnss_bp = world.get_blueprint_library().find('sensor.other.gnss')
                        gnss_bp.set_attribute('sensor_tick', '0.1')
                        gnss = world.spawn_actor(gnss_bp, imu_transform, attach_to=world.get_actor(vehicles_list[0]))
                        gnss_queue = queue.Queue()
                        gnss.listen(gnss_queue.put)

                        # 创建输出目录和文件
                        for dir in ['image_02/data', 'image_03/data', 'image_00/data', 'image_01/data', 'velodyne_points/data/', 'oxts/data']:
                            os.makedirs(f'{args.output_dir}/sync/{dir}', exist_ok=True)
                        timestamps_file = open(f'{args.output_dir}/sync/image_02/timestamps.txt', 'w')
                        controls_file = open(args.csv_output, 'w')
                        controls_file.write('frame,timestamp,throttle,steer,brake\n')  # CSV头
                        
                        # 生成calib文件
                        calib_dir = f'{args.output_dir}/calib'
                        os.makedirs(calib_dir, exist_ok=True)

                        # cam2cam.txt (4相机内参/外参)
                        with open(f'{calib_dir}/cam2cam.txt', 'w') as f:
                            # === 无需修改：保持单位矩阵 ===
                            f.write('S_rect_00: 1 0 0 0 0 1 0 0 0 0 1 0\n')  
                            f.write('S_rect_01: 1 0 0 0 0 1 0 0 0 0 1 0\n')
                            f.write('S_rect_02: 1 0 0 0 0 1 0 0 0 0 1 0\n')
                            f.write('S_rect_03: 1 0 0 0 0 1 0 0 0 0 1 0\n')

                            # === 保留单位旋转 ===
                            f.write('R_rect_00: 1 0 0 0 1 0 0 0 1\n')

                            # === 用真实参数生成投影矩阵 ===
                            f.write(f'P_rect_00: 7.215377e+02 0.000000e+00 6.095593e+02 0.000000e+00 0.000000e+00 7.215377e+02 1.728540e+02 0.000000e+00 0.000000e+00 0.000000e+00 1.000000e+00 0.000000e+00\n')
                            f.write(f'P_rect_01: 7.215377e+02 0.000000e+00 6.095593e+02 {-7.215377e+02*0.532:.6e} 0.000000e+00 7.215377e+02 1.728540e+02 0.000000e+00 0.000000e+00 0.000000e+00 1.000000e+00 0.000000e+00\n')
                            f.write(f'P_rect_02: 7.215377e+02 0.000000e+00 6.095593e+02 0.000000e+00 0.000000e+00 7.215377e+02 1.728540e+02 0.000000e+00 0.000000e+00 0.000000e+00 1.000000e+00 0.000000e+00\n')
                            f.write(f'P_rect_03: 7.215377e+02 0.000000e+00 6.095593e+02 {-7.215377e+02*0.532:.6e} 0.000000e+00 7.215377e+02 1.728540e+02 0.000000e+00 0.000000e+00 0.000000e+00 1.000000e+00 0.000000e+00\n')

                        # velo2cam.txt (LiDAR到相机0的转换)
                        with open(f'{calib_dir}/velo2cam.txt', 'w') as f:
                            f.write('R: 7.533745e-03 -9.999714e-01 -6.166020e-04 1.480249e-02 7.280733e-04 -9.998902e-01 9.998621e-01 7.523790e-03 1.480755e-02\n')
                            f.write('T: -1.000000e-01 2.660000e-01 8.000000e-02\n')


                        # imu2velo.txt (IMU到LiDAR)
                        with open(f'{calib_dir}/imu2velo.txt', 'w') as f:
                            f.write('R: 1 0 0 0 1 0 0 0 1\n')
                            f.write('T: 1.500000e+00 0.000000e+00 1.730000e+00\n')

                        spawn_config['ego'] = {
                            'blueprint': blueprint.id,
                            'role_name': 'hero',
                            'attributes': attributes,
                            'location': {
                                'x': ego_transform.location.x,
                                'y': ego_transform.location.y,
                                'z': ego_transform.location.z
                            },
                            'rotation': {
                                'pitch': ego_transform.rotation.pitch,
                                'yaw': ego_transform.rotation.yaw,
                                'roll': ego_transform.rotation.roll
                            },
                            'actor_id': response.actor_id
                        }

                if not success:
                    print("Ego spawn failed even with fixed position")

                # 修改: 生成NPC车辆（从第二个spawn点开始，添加重试机制）
                used_points = [0]  # 新增: 排除Ego的spawn点索引
                for n in range(args.number_of_vehicles):
                    
                    if not npc_spawn_points:
                        print(f"Warning: No more concentrated spawn points available, stopping at {n} NPCs.")
                        break

                    success = False
                    retries = 0
                    while not success and retries < 3:
                        
                        transform = random.choice(npc_spawn_points) 

                        blueprint = random.choice(blueprints)
                        attributes = {}
                        if blueprint.has_attribute('color'):
                            color = random.choice(blueprint.get_attribute('color').recommended_values)
                            blueprint.set_attribute('color', color)
                            attributes['color'] = color
                        if blueprint.has_attribute('driver_id'):
                            driver_id = random.choice(blueprint.get_attribute('driver_id').recommended_values)
                            blueprint.set_attribute('driver_id', driver_id)
                            attributes['driver_id'] = driver_id
                        blueprint.set_attribute('role_name', 'autopilot')

                        response = client.apply_batch_sync([SpawnActor(blueprint, transform).then(SetAutopilot(FutureActor, True, traffic_manager.get_port()))], synchronous_master)[0]

                        if response.error:
                            logging.error(f"NPC spawn retry {retries+1}/3 failed: {response.error}")
                            retries += 1
                        else:
                            vehicles_list.append(response.actor_id)

                            npc_spawn_points.remove(transform) 
                            success = True
                            
                            spawn_config['npc_vehicles'].append({
                                'blueprint': blueprint.id,
                                'role_name': 'autopilot',
                                'attributes': attributes,
                                'location': {'x': transform.location.x, 'y': transform.location.y, 'z': transform.location.z},
                                'rotation': {'pitch': transform.rotation.pitch, 'yaw': transform.rotation.yaw, 'roll': transform.rotation.roll},
                                'actor_id': response.actor_id
                            })

                    if not success:
                        print(f"Warning: Failed to spawn NPC after 3 retries.")

            # 修改: 执行batch spawn（仅replay模式用batch，新生成模式已单次处理NPC）
            if args.spawn_config:
                responses = client.apply_batch_sync(batch, synchronous_master)
                for i, response in enumerate(responses):
                    if response.error:
                        logging.error(response.error)
                        if i == 0 and spawn_config['ego']:  # 修改: Ego失败打印warning
                            print(f"Warning: Ego spawn failed during replay: {response.error}")
                            spawn_config['ego_error'] = f"Spawn failed: {response.error}"  # 新增: 记录错误
                    else:
                        vehicles_list.append(response.actor_id)
                        if i == 0 and spawn_config['ego']:
                            spawn_config['ego']['actor_id'] = response.actor_id
                            print(f"Ego vehicle spawned with ID: {response.actor_id}")
                        elif i > 0 and i-1 < len(spawn_config['npc_vehicles']):
                            spawn_config['npc_vehicles'][i-1]['actor_id'] = response.actor_id

            # 原有: 设置车灯
            if args.car_lights_on:
                all_vehicle_actors = world.get_actors(vehicles_list)
                for actor in all_vehicle_actors:
                    traffic_manager.update_vehicle_lights(actor, True)

            # -------------
            # Spawn Walkers (保留逻辑，但不记录到JSON)
            # -------------
            percentagePedestriansRunning = 0.0
            percentagePedestriansCrossing = 0.0
            if args.seedw:
                world.set_pedestrians_seed(args.seedw)
                random.seed(args.seedw)
            spawn_points = []
            # 'ego_transform' 是我们在第 562 行定义的随机 Ego 出生点
            ego_location = ego_transform.location 
            
            print(f"正在为 {args.number_of_walkers} 个行人在 Ego (150m) 附近查找出生点...")
            
            for i in range(args.number_of_walkers):
                spawn_point = carla.Transform()
                
                # 尝试 10 次为这个行人找到一个近的点
                found = False
                for _ in range(10): 
                    loc = world.get_random_location_from_navigation()
                    if (loc != None) and (loc.distance(ego_location) < 100.0): # 🌟 关键：检查距离
                        spawn_point.location = loc
                        spawn_points.append(spawn_point)
                        found = True
                        break
                
                if not found:
                    print(f"Warning: 未能为行人 {i} 找到 150m 内的出生点。")
            
            print(f"成功在 Ego 附近找到了 {len(spawn_points)} 个行人出生点。")

            batch = []
            walker_speed = []
            for spawn_point in spawn_points:
                walker_bp = random.choice(blueprintsWalkers)
                if walker_bp.has_attribute('is_invincible'):
                    walker_bp.set_attribute('is_invincible', 'false')
                if walker_bp.has_attribute('speed'):
                    if (random.random() > percentagePedestriansRunning):
                        walker_speed.append(walker_bp.get_attribute('speed').recommended_values[1])
                    else:
                        walker_speed.append(walker_bp.get_attribute('speed').recommended_values[2])
                else:
                    walker_speed.append(0.0)
                batch.append(SpawnActor(walker_bp, spawn_point))

            results = client.apply_batch_sync(batch, True)
            walker_speed2 = []
            for i in range(len(results)):
                if results[i].error:
                    logging.error(results[i].error)
                else:
                    walkers_list.append({"id": results[i].actor_id})
                    walker_speed2.append(walker_speed[i])
            walker_speed = walker_speed2

            batch = []
            walker_controller_bp = world.get_blueprint_library().find('controller.ai.walker')
            for i in range(len(walkers_list)):
                batch.append(SpawnActor(walker_controller_bp, carla.Transform(), walkers_list[i]["id"]))
            results = client.apply_batch_sync(batch, True)
            for i in range(len(results)):
                if results[i].error:
                    logging.error(results[i].error)
                else:
                    walkers_list[i]["con"] = results[i].actor_id

            for i in range(len(walkers_list)):
                all_id.append(walkers_list[i]["con"])
                all_id.append(walkers_list[i]["id"])
            all_actors = world.get_actors(all_id)

            if args.asynch or not synchronous_master:
                world.wait_for_tick()
            else:
                world.tick()

            world.set_pedestrians_cross_factor(percentagePedestriansCrossing)
            for i in range(0, len(all_id), 2):
                all_actors[i].start()
                all_actors[i].go_to_location(world.get_random_location_from_navigation())
                all_actors[i].set_max_speed(float(walker_speed[int(i/2)]))

            print('spawned %d vehicles (1 ego + %d NPC) and %d walkers, press Ctrl+C to exit.' % (len(vehicles_list), len(vehicles_list)-1, len(walkers_list)))  # 修改: 显示ego+NPC数量
            # 等待 all actors 出现
            for _ in range(30):
                actors = world.get_actors()
                ready = all(actors.find(actor_id) is not None for actor_id in vehicles_list + all_id)
                if ready:
                    print("All actors ready")
                    break
                time.sleep(2)  # ✅ 只有没准备好时才等 2 秒再重试
            else:
                print("Timeout waiting for actors")

            # 新增: 保存配置到JSON（不含walkers）
            if args.save_config:
                with open(args.save_config, 'w') as f:
                    json.dump(spawn_config, f, indent=4)
                    f.flush()
                    os.fsync(f.fileno())   # 强制写盘，确保落到磁盘
                print(f"Saved spawn config to {args.save_config}")

            # 🌟 新增：在此处直接启动 CARLA 录制器
            # (这取代了 start_recording.py 的功能)
            
            # 从 output-dir (例如 /output/run_1) 中提取 run_id (例如 1)
            try:
                run_id = args.output_dir.split('_')[-1]
            except:
                run_id = "unknown"
                
            log_file_path = f'{args.output_dir}/trajectory_{run_id}.log'
            print(f"Starting CARLA recorder to: {log_file_path}")
            client.start_recorder(log_file_path)

            # 🌟 新增：打开诊断日志文件
            debug_log_path = f"{args.output_dir}/debug_analysis.txt"
            debug_file = open(debug_log_path, 'w')
            # 自动调用 start_recording.py
            # recorder_cmd = [
            #     'python3', 'start_recording.py',
            #     '--host', args.host,
            #     '--port', str(args.port),
            #     '--recorder-filename', args.recorder_filename,
            #     '--recorder-time', str(args.recorder_time),
            #     '--spawn-config', args.save_config or args.spawn_config,
            #     '--csv-output', args.csv_output
            # ]
            # time.sleep(1)
            # subprocess.Popen(recorder_cmd)

            traffic_manager.global_percentage_speed_difference(30.0)

            for frame in range(args.num_frames):
                if not args.asynch and synchronous_master:
                    world.tick()
                else:
                    world.wait_for_tick()
                    
                # 应用模型控制
                if vehicles_list and args.manual_control:
                    ego_vehicle = world.get_actor(vehicles_list[0])
                    control = get_control_from_model(ego_vehicle, world, image_queue, lidar_queue)  # 传递队列
                    ego_vehicle.apply_control(control)
                
                # 保存图像
                image = image_queue.get()
                image_width = image.width
                image_height = image.height
                try:
                    sem_data = sem_queue.get(timeout=2.0)
                except queue.Empty:
                    sem_data = None

                array = np.frombuffer(image.raw_data, dtype=np.uint8)
                array = np.reshape(array, (image.height, image.width, 4))[:, :, :3]  # RGB
                cv2.imwrite(f'{args.output_dir}/sync/image_02/data/{frame:06d}.png', array)
                # ---------------------------------------------------------------------------------
                # 🌟 新增：生成并保存 YOLO 标签 (与 image_02 同步)
                # ---------------------------------------------------------------------------------
                # 确保在循环开始前创建了目录
                if frame == 0:
                    os.makedirs(f'{args.output_dir}/sync/label_2/data', exist_ok=True)
                    
                # 调用新函数 (camera 是 image_02 的相机对象, 在第 627 行定义)
                yolo_labels = generate_yolo_labels(
                    world, camera, image_width, image_height,
                    frame_idx=frame, 
                    debug_file=debug_file, 
                    sem_data=sem_data
                )
                # yolo_labels = generate_yolo_labels(world, camera, image_width, image_height)
                
                # 将标签写入 .txt 文件
                label_path = f'{args.output_dir}/sync/label_2/data/{frame:06d}.txt'
                with open(label_path, 'w') as f:
                    for line in yolo_labels:
                        f.write(line + '\n')
                # ---------------------------------------------------------------------------------
                # 🌟 结束新增代码
                # ---------------------------------------------------------------------------------

                # 3. 主循环：在左图像保存后添加 (加try防不同步)
                try:
                    # 保存右彩色
                    image_right = image_right_queue.get(timeout=2.0)
                    array_right = np.frombuffer(image_right.raw_data, dtype=np.uint8).reshape((image_right.height, image_right.width, 4))[:, :, :3]
                    # cv2.imwrite(f'{args.output_dir}/sync/image_03/data/{frame:06d}.png', array_right)  # 压缩
                except queue.Empty:
                    print(f'Frame {frame}: Right camera data empty, skipping.')

                try:
                    # 保存左灰度
                    image_gray_left = image_gray_left_queue.get(timeout=2.0)
                    array_gray_left = np.frombuffer(image_gray_left.raw_data, dtype=np.uint8).reshape((image_gray_left.height, image_gray_left.width, 4))[:, :, :3]
                    gray_left  = cv2.cvtColor(array_gray_left,  cv2.COLOR_BGR2GRAY)
                    cv2.imwrite(f'{args.output_dir}/sync/image_00/data/{frame:06d}.png', gray_left)
                except queue.Empty:
                    print(f'Frame {frame}: Gray left data empty, skipping.')

                try:
                    # 保存右灰度
                    image_gray_right = image_gray_right_queue.get(timeout=2.0)
                    array_gray_right = np.frombuffer(image_gray_right.raw_data, dtype=np.uint8).reshape((image_gray_right.height, image_gray_right.width, 4))[:, :, :3]
                    gray_right = cv2.cvtColor(array_gray_right, cv2.COLOR_BGR2GRAY)
                    # cv2.imwrite(f'{args.output_dir}/sync/image_01/data/{frame:06d}.png', gray_right)
                except queue.Empty:
                    print(f'Frame {frame}: Gray right data empty, skipping.')

                try:
                    # 保存LiDAR bin
                    lidar_data = lidar_queue.get(timeout=2.0)
                    points = np.frombuffer(lidar_data.raw_data, dtype=np.dtype('f4')).reshape((-1, 4))
                    points.tofile(f'{args.output_dir}/sync/velodyne_points/data/{frame:06d}.bin')
                except queue.Empty:
                    print(f'Frame {frame}: LiDAR data empty, skipping.')

                try:
                    # 获取传感器数据
                    imu_data = imu_queue.get(timeout=2.0)
                    gnss_data = gnss_queue.get(timeout=2.0)
                    
                    # 获取车辆状态
                    ego_transform = world.get_actor(vehicles_list[0]).get_transform()
                    roll = ego_transform.rotation.roll * 3.1415926 / 180  # 弧度
                    pitch = ego_transform.rotation.pitch * 3.1415926 / 180
                    yaw = ego_transform.rotation.yaw * 3.1415926 / 180
                    velocity = world.get_actor(vehicles_list[0]).get_velocity()  # m/s
                    vf = -velocity.x  # CARLA x forward -> KITTI vf (负号调整)
                    vl = velocity.y   # CARLA y right -> KITTI vl
                    vu = velocity.z   # CARLA z up -> KITTI vu
                    acceleration = world.get_actor(vehicles_list[0]).get_acceleration()  # m/s^2
                    af = -acceleration.x  # CARLA x forward -> KITTI af
                    al = acceleration.y   # CARLA y right -> KITTI al
                    au = acceleration.z   # CARLA z up -> KITTI au
                    
                    # 构造oxts (30字段)
                    oxts = f'{gnss_data.latitude} {gnss_data.longitude} {gnss_data.altitude} {roll} {pitch} {yaw} {vf} {vl} {vu} 0 0 0 {af} {al} {au} {imu_data.accelerometer.x} {imu_data.accelerometer.y} {imu_data.accelerometer.z} {imu_data.gyroscope.x} {imu_data.gyroscope.y} {imu_data.gyroscope.z} 0 0 0 0 0 0 0 0\n'
                    with open(f'{args.output_dir}/sync/oxts/data/{frame:06d}.txt', 'w') as f:
                        f.write(oxts)
                except queue.Empty:
                    print(f'Frame {frame}: IMU/GNSS data empty, skipping.')

                # 保存时间戳
                timestamps_file.write(f'{frame:06d} {image.timestamp}\n')
                
                # 保存控制信号
                ego_vehicle = world.get_actor(vehicles_list[0])
                control = ego_vehicle.get_control()
                controls_file.write(f'{frame},{image.timestamp},{control.throttle},{control.steer},{control.brake}\n')
            # 关闭文件
            timestamps_file.close()
            controls_file.close()

    finally:
        # 🌟 新增：停止录制 (确保在任何清理操作之前)
        if not args.load_only: # 只有在启动了录制的情况下才停止
            try:
                client.stop_recorder()
                print("CARLA recorder stopped.")
            except Exception as e:
                print(f"Error stopping recorder: {e}")

        if not args.asynch and synchronous_master:
            settings = world.get_settings()
            settings.synchronous_mode = False
            settings.no_rendering_mode = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)

        print('\ndestroying %d vehicles' % len(vehicles_list))
        if 'camera' in locals() and camera is not None:
            camera.destroy()
        if 'camera_right' in locals() and camera_right is not None:
            camera_right.destroy()
        if 'camera_gray_left' in locals() and camera_gray_left is not None:
            camera_gray_left.destroy()
        if 'camera_gray_right' in locals() and camera_gray_right is not None:
            camera_gray_right.destroy()
        if 'lidar' in locals() and lidar is not None:
            lidar.destroy()
        if 'imu' in locals() and imu is not None:
            imu.destroy()
        if 'gnss' in locals() and gnss is not None:
            gnss.destroy()
        if 'debug_file' in locals() and debug_file: 
            debug_file.close()
        if 'sem' in locals() and sem is not None:
            sem.destroy()
        client.apply_batch([carla.command.DestroyActor(x) for x in vehicles_list])  # 修改: 确保销毁所有，包括Ego

        for i in range(0, len(all_id), 2):
            all_actors[i].stop()

        print('\ndestroying %d walkers' % len(walkers_list))
        client.apply_batch([carla.command.DestroyActor(x) for x in all_id])

        time.sleep(0.5)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        print('\ndone.')
