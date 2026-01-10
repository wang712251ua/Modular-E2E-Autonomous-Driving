import carla
import random
import queue
import json
import os
import math
import time
import numpy as np

# ======================= 配置 =========================
OUTPUT_DIR = "dataset_highway_straight"
MAP_NAME = "Town04"

NUM_EPISODES = 50          # 你计划的规模
EPISODE_FRAMES = 320        # 与超车 episode 对齐

MIN_SPEED = 15.0            # km/h，避免起步噪声

# ---- 三摄像头参数（与超车一致）----
LATERAL_OFFSET = 1.2
STEER_CORRECTION = 0.08
EP_STRIDE = 10000
# =====================================================

def make_frame_id(cam_id: int, scene_id: int, ep: int, frame: int) -> int:
    """
    cam_id: 1=center, 2=left, 3=right
    scene_id: 1=overtake, 2=straight
    ep: episode index
    frame: frame index (0~999)
    """
    return (
        cam_id * 10_000_000_000 +
        scene_id * 100_000_000 +
        ep * 10_000 +
        frame
    )

def speed(actor):
    """返回 m/s"""
    v = actor.get_velocity()
    return math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)


def connect_world():
    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)

    world = client.get_world()
    if MAP_NAME not in world.get_map().name:
        client.load_world(MAP_NAME)
        world = client.get_world()

    print("⏳ Warming up CARLA...")
    time.sleep(10)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    for _ in range(10):
        world.tick()

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.global_percentage_speed_difference(20.0)

    print("✅ Sync world + TM ready")
    return client, world, tm


def find_highway_spawn(world):
    """
    与超车脚本保持一致：
    - 非 junction
    - 至少有一个相邻车道
    - 前方连续道路
    """
    m = world.get_map()
    wps = m.generate_waypoints(5.0)
    cands = []

    for wp in wps:
        if wp.lane_type != carla.LaneType.Driving:
            continue
        if wp.is_junction:
            continue
        if not (wp.get_left_lane() or wp.get_right_lane()):
            continue

        ok = True
        cur = wp
        for _ in range(15):
            nxt = cur.next(5.0)
            if not nxt or nxt[0].is_junction:
                ok = False
                break
            cur = nxt[0]

        if ok:
            cands.append(wp)

    tf = random.choice(cands).transform
    tf.location.z += 0.5
    return tf


def lane_context_from_wp(wp):
    if wp.get_left_lane() and wp.get_right_lane():
        return "MIDDLE"
    if wp.get_left_lane():
        return "RIGHT_BOUND"
    if wp.get_right_lane():
        return "LEFT_BOUND"
    return "UNKNOWN"


def main():
    os.makedirs(f"{OUTPUT_DIR}/images", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/controls", exist_ok=True)

    manifest = open(f"{OUTPUT_DIR}/episodes_manifest.jsonl", "w")

    client, world, tm = connect_world()
    bp_lib = world.get_blueprint_library()

    for ep in range(NUM_EPISODES):

        actors = []

        # ---- 统计 ----
        frames_center = 0
        frames_left = 0
        frames_right = 0

        result = "STRAIGHT"

        try:
            # ===== Ego vehicle =====
            ego_bp = bp_lib.find("vehicle.tesla.model3")
            ego_bp.set_attribute("role_name", "hero")
            ego = world.try_spawn_actor(ego_bp, find_highway_spawn(world))
            if not ego:
                continue
            actors.append(ego)

            ego.set_autopilot(True, tm.get_port())
            tm.vehicle_percentage_speed_difference(ego, -10)

            # 稍等稳定
            for _ in range(10):
                world.tick()

            # ===== Cameras =====
            cam_bp = bp_lib.find("sensor.camera.rgb")
            cam_bp.set_attribute("image_size_x", "800")
            cam_bp.set_attribute("image_size_y", "600")
            cam_bp.set_attribute("fov", "90")

            cam_c = world.spawn_actor(
                cam_bp,
                carla.Transform(carla.Location(x=1.6, z=1.7)),
                attach_to=ego
            )
            cam_l = world.spawn_actor(
                cam_bp,
                carla.Transform(carla.Location(x=1.75, y=-LATERAL_OFFSET, z=1.7)),
                attach_to=ego
            )
            cam_r = world.spawn_actor(
                cam_bp,
                carla.Transform(carla.Location(x=1.75, y=LATERAL_OFFSET, z=1.7)),
                attach_to=ego
            )

            actors += [cam_c, cam_l, cam_r]

            q_c, q_l, q_r = queue.Queue(), queue.Queue(), queue.Queue()
            cam_c.listen(q_c.put)
            cam_l.listen(q_l.put)
            cam_r.listen(q_r.put)

            ego_wp0 = world.get_map().get_waypoint(ego.get_location())
            lane_context = lane_context_from_wp(ego_wp0)

            # ===== 主循环 =====
            for frame in range(EPISODE_FRAMES):
                world.tick()
                try:
                    img_c = q_c.get(timeout=1.0)
                    img_l = q_l.get(timeout=1.0)
                    img_r = q_r.get(timeout=1.0)
                except queue.Empty:
                    continue

                if speed(ego) * 3.6 < MIN_SPEED:
                    continue

                ctrl = ego.get_control()
                # base_id = ep * EP_STRIDE + frame
                scene_id = 2  # 2 = straight

                # --- Center ---
                center_id = make_frame_id(1, scene_id, ep, frame)
                img_c.save_to_disk(f"{OUTPUT_DIR}/images/{center_id:11d}.jpg")
                with open(f"{OUTPUT_DIR}/controls/{center_id:11d}.json", "w") as f:
                    json.dump({"s": float(ctrl.steer),
                               "t": ctrl.throttle,
                               "b": ctrl.brake}, f)
                frames_center += 1

                # --- Left ---
                left_id   = make_frame_id(2, scene_id, ep, frame)
                img_l.save_to_disk(f"{OUTPUT_DIR}/images/{left_id:11d}.jpg")
                with open(f"{OUTPUT_DIR}/controls/{left_id:11d}.json", "w") as f:
                    json.dump({"s": float(np.clip(ctrl.steer + STEER_CORRECTION, -1, 1)),
                               "t": ctrl.throttle,
                               "b": ctrl.brake}, f)
                frames_left += 1

                # --- Right ---
                right_id  = make_frame_id(3, scene_id, ep, frame)
                img_r.save_to_disk(f"{OUTPUT_DIR}/images/{right_id:11d}.jpg")
                with open(f"{OUTPUT_DIR}/controls/{right_id:11d}.json", "w") as f:
                    json.dump({"s": float(np.clip(ctrl.steer - STEER_CORRECTION, -1, 1)),
                               "t": ctrl.throttle,
                               "b": ctrl.brake}, f)
                frames_right += 1

        finally:
            for a in actors:
                if a.is_alive:
                    a.destroy()

            manifest.write(json.dumps({
                "episode": ep,
                "result": result,
                "frames_center": frames_center,
                "frames_left": frames_left,
                "frames_right": frames_right,
                "frames_total": frames_center + frames_left + frames_right,
                "lane_context": lane_context
            }) + "\n")
            manifest.flush()

        print(f"🚗 EP {ep+1} | STRAIGHT | "
              f"C={frames_center} L={frames_left} R={frames_right}")

    manifest.close()
    print("✅ STRAIGHT collection finished")


if __name__ == "__main__":
    main()
