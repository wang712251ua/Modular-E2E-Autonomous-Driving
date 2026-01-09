import carla
import random
import queue
import json
import os
import math
import time
import numpy as np

# ======================= 配置 =========================
OUTPUT_DIR = "dataset_highway_overtake"
MAP_NAME = "Town04"

NUM_EPISODES = 150
MAX_FRAMES = 1500

MIN_SPEED = 15.0

FOLLOW_MAX_FRAMES = 180
PASS_CLEARANCE_M = 10.0
PASS_CONFIRM_FRAMES = 60
POST_PASS_FRAMES = 120

# ---- 三摄像头参数 ----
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
    time.sleep(15)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    for _ in range(10):
        world.tick()

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.global_percentage_speed_difference(30.0)

    print("✅ Sync world + TM ready")
    return client, world, tm


def find_highway_spawn(world):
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


def spawn_blocker(world, ego, bps, tm_port):
    mp = world.get_map()
    wp = mp.get_waypoint(ego.get_location())
    for d in [30, 35, 40]:
        nxt = wp.next(d)
        if not nxt:
            continue
        tf = nxt[0].transform
        tf.location.z += 0.5
        bp = random.choice(bps)
        blk = world.try_spawn_actor(bp, tf)
        if blk:
            tm = client.get_trafficmanager(tm_port)
            blk.set_autopilot(True, tm_port)
            tm.vehicle_percentage_speed_difference(blk, 45.0)
            tm.auto_lane_change(blk, False)
            return blk
    return None


def lane_context_from_wp(wp):
    if wp.get_left_lane() and wp.get_right_lane():
        return "MIDDLE"
    if wp.get_left_lane():
        return "RIGHT_BOUND"
    if wp.get_right_lane():
        return "LEFT_BOUND"
    return "UNKNOWN"


def forward_gap(ego, blk, wp):
    fwd = wp.transform.get_forward_vector()
    dx = blk.get_location().x - ego.get_location().x
    dy = blk.get_location().y - ego.get_location().y
    return -(dx * fwd.x + dy * fwd.y)


def main():
    os.makedirs(f"{OUTPUT_DIR}/images", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/controls", exist_ok=True)

    manifest = open(f"{OUTPUT_DIR}/episodes_manifest.jsonl", "w")

    global client
    client, world, tm = connect_world()

    bp_lib = world.get_blueprint_library()
    veh_bps = [bp for bp in bp_lib.filter("vehicle.*")
               if int(bp.get_attribute("number_of_wheels")) == 4]

    for ep in range(NUM_EPISODES):
        actors = []

        # ---- 统计 ----
        frames_center = 0
        frames_left = 0
        frames_right = 0

        state = "APPROACH"
        approach_frames = 0
        pass_confirm = 0
        post_frames = 0
        pass_direction = None
        result = "UNKNOWN"

        try:
            ego_bp = bp_lib.find("vehicle.tesla.model3")
            ego_bp.set_attribute("role_name", "hero")
            ego = world.try_spawn_actor(ego_bp, find_highway_spawn(world))
            if not ego:
                continue
            actors.append(ego)

            ego.set_autopilot(True, tm.get_port())
            tm.vehicle_percentage_speed_difference(ego, -30)

            for _ in range(10):
                world.tick()

            blk = spawn_blocker(world, ego, veh_bps, tm.get_port())
            if blk:
                actors.append(blk)

            cam_bp = bp_lib.find("sensor.camera.rgb")
            cam_bp.set_attribute("image_size_x", "800")
            cam_bp.set_attribute("image_size_y", "600")
            cam_bp.set_attribute("fov", "90")

            cam_c = world.spawn_actor(cam_bp,
                                      carla.Transform(carla.Location(x=1.6, z=1.7)),
                                      attach_to=ego)
            cam_l = world.spawn_actor(cam_bp,
                                      carla.Transform(carla.Location(x=1.75, y=-LATERAL_OFFSET, z=1.7)),
                                      attach_to=ego)
            cam_r = world.spawn_actor(cam_bp,
                                      carla.Transform(carla.Location(x=1.75, y=LATERAL_OFFSET, z=1.7)),
                                      attach_to=ego)
            actors += [cam_c, cam_l, cam_r]

            q_c, q_l, q_r = queue.Queue(), queue.Queue(), queue.Queue()
            cam_c.listen(q_c.put)
            cam_l.listen(q_l.put)
            cam_r.listen(q_r.put)

            ego_wp0 = world.get_map().get_waypoint(ego.get_location())
            initial_lane_id = ego_wp0.lane_id
            lane_context = lane_context_from_wp(ego_wp0)

            for frame in range(MAX_FRAMES):
                world.tick()
                try:
                    img_c = q_c.get(timeout=1.0)
                    img_l = q_l.get(timeout=1.0)
                    img_r = q_r.get(timeout=1.0)
                except queue.Empty:
                    continue

                if speed(ego) * 3.6 < MIN_SPEED:
                    continue

                ego_wp = world.get_map().get_waypoint(ego.get_location())

                if state == "APPROACH":
                    approach_frames += 1
                    if ego_wp.lane_id != initial_lane_id:
                        pass_direction = "LEFT" if ego_wp.lane_id > initial_lane_id else "RIGHT"
                        state = "LANE_CHANGE"
                    if approach_frames > FOLLOW_MAX_FRAMES:
                        result = "NO_EVENT"
                        break

                if state in ["LANE_CHANGE", "PASSING"] and blk:
                    gap = forward_gap(ego, blk, ego_wp)
                    if gap > PASS_CLEARANCE_M:
                        pass_confirm += 1
                        state = "PASSING"
                    else:
                        pass_confirm = 0
                    if pass_confirm >= PASS_CONFIRM_FRAMES:
                        state = "POST_PASS"

                if state == "POST_PASS":
                    post_frames += 1
                    if post_frames >= POST_PASS_FRAMES:
                        result = "PASS"
                        break

                ctrl = ego.get_control()
                # base_id = ep * EP_STRIDE + frame
                scene_id = 1  # 1 = overtake

                # ---- Center（必存）----
                center_id = make_frame_id(1, scene_id, ep, frame)
                img_c.save_to_disk(f"{OUTPUT_DIR}/images/{center_id:11d}.jpg")
                with open(f"{OUTPUT_DIR}/controls/{center_id:11d}.json", "w") as f:
                    json.dump({"s": float(ctrl.steer),
                               "t": ctrl.throttle,
                               "b": ctrl.brake}, f)
                frames_center += 1

                # ---- Left（纠偏）----
                left_id   = make_frame_id(2, scene_id, ep, frame)
                img_l.save_to_disk(f"{OUTPUT_DIR}/images/{left_id:11d}.jpg")
                with open(f"{OUTPUT_DIR}/controls/{left_id:11d}.json", "w") as f:
                    json.dump({"s": float(np.clip(ctrl.steer + STEER_CORRECTION, -1, 1)),
                               "t": ctrl.throttle,
                               "b": ctrl.brake}, f)
                frames_left += 1

                # ---- Right（纠偏）----
                right_id  = make_frame_id(3, scene_id, ep, frame)
                img_r.save_to_disk(f"{OUTPUT_DIR}/images/{right_id:11d}.jpg")
                with open(f"{OUTPUT_DIR}/controls/{right_id:11d}.json", "w") as f:
                    json.dump({"s": float(np.clip(ctrl.steer - STEER_CORRECTION, -1, 1)),
                               "t": ctrl.throttle,
                               "b": ctrl.brake}, f)
                frames_right += 1

            if result == "UNKNOWN":
                result = "NO_EVENT"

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
                "lane_context": lane_context,
                "pass_direction": pass_direction
            }) + "\n")
            manifest.flush()

        print(f"🎬 EP {ep+1} | {result} | "
              f"C={frames_center} L={frames_left} R={frames_right}")

    manifest.close()
    print("✅ V12.7 + 3CAM + STATS finished")


if __name__ == "__main__":
    main()
