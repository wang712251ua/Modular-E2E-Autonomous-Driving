#!/usr/bin/env python3
import carla
import time
import sys

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(2.0)

success = False
for attempt in range(30):  # 最多等 60s
    try:
        world = client.get_world()
        print(f"[wait_for_carla] Connected. Map={world.get_map().name}")
        success = True
        break
    except Exception:
        print(f"[wait_for_carla] Waiting... attempt {attempt+1}")
        time.sleep(2)

if not success:
    print("[wait_for_carla] ERROR: CARLA world not ready after 60s.")
    sys.exit(1)

