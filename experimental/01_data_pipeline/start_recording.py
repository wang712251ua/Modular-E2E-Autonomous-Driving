#!/usr/bin/env python

# Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

import glob
import os
import sys
import csv  # 新增: 保存 CSV
import json

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla

import argparse
import random
import time
import logging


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
        default=0,
        type=int,
        help='number of vehicles (default: 10)')
    argparser.add_argument(
        '-d', '--delay',
        metavar='D',
        default=2.0,
        type=float,
        help='delay in seconds between spawns (default: 2.0)')
    argparser.add_argument(
        '--safe',
        action='store_true',
        help='avoid spawning vehicles prone to accidents')
    argparser.add_argument(
        '-f', '--recorder-filename',
        metavar='F',
        default="test1.log",
        help='recorder filename (test1.log)')
    argparser.add_argument(
        '-t', '--recorder-time',
        metavar='T',
        default=0,
        type=int,
        help='recorder duration (auto-stop)')
    argparser.add_argument(
        '--spawn-config',
        type=str,
        default="",
        help='Path to spawn config JSON to find ego ID')  # 新增: 读取 JSON 找 ego
    argparser.add_argument(
        '--csv-output',
        type=str,
        default="ego_control.csv",
        help='CSV file to save ego control signals')  # 新增: 保存 CSV

    args = argparser.parse_args()

    actor_list = []
    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)

    try:

        client = carla.Client(args.host, args.port)
        client.set_timeout(10.0)
        world = client.get_world()
        print("Recording on file: %s" % client.start_recorder(args.recorder_filename))        
        print("Recording started on map: " + world.get_map().name)

        expected_vehicles = args.number_of_vehicles  # 默认用参数
        if args.spawn_config:
            with open(args.spawn_config, 'r') as f:
                spawn_config = json.load(f)
            expected_vehicles = len(spawn_config.get('npc_vehicles', [])) + (1 if 'ego' in spawn_config else 0)
            print("Expected vehicles from JSON: {}".format(expected_vehicles))

        # 修改: 等待循环专注检查 ego，0.5s 一次，超时1min 退出
        ego_actor = None
        for _ in range(120):  # 120次 * 0.5s = 60s
            world.wait_for_tick()
            actors = world.get_actors().filter('vehicle.*')
            if args.spawn_config:
                with open(args.spawn_config, 'r') as f:
                    spawn_config = json.load(f)
                if 'ego' in spawn_config and 'spawn_success' in spawn_config['ego'] and not spawn_config['ego']['spawn_success']:
                    print("Warning: Ego spawn failed in JSON, exiting")
                    client.stop_recorder()
                    return
                else:
                    ego_id = spawn_config['ego']['actor_id']
                    ego_actor = world.get_actor(ego_id)
                    if ego_actor:
                        print(f"Ego loaded from JSON: ID {ego_id}")
                        break

            if not ego_actor:
                print(f"Actors found: {[(a.id, a.attributes.get('role_name')) for a in actors]}")  # debug
                for actor in actors:           
                    if actor.attributes.get('role_name') == 'hero':
                        ego_actor = actor
                        print(f"Ego found via role_name: ID {actor.id}")
                        break
                if ego_actor:
                    break
            time.sleep(0.5)
        else:
            print("Timeout 1min waiting for ego vehicle, exiting")
            client.stop_recorder()
            return

        # 修改: ego 找到后，检查 NPC 失败（不阻塞）
        if args.spawn_config:
            failed_npc = [npc for npc in spawn_config.get('npc_vehicles', []) if 'spawn_success' in npc and not npc['spawn_success']]
            if failed_npc:
                print(f"Warning: {len(failed_npc)} NPC spawn failed, recording may be incomplete")

        # 修改: 立即开始 CSV 记录
        if not ego_actor:
            print("Warning: No ego vehicle found, exiting")
            client.stop_recorder()
            return
        else:
            with open(args.csv_output, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(['timestamp', 'steer', 'throttle', 'brake', 'location_x', 'location_y', 'location_z', 'velocity_x', 'velocity_y', 'velocity_z'])

                start_time = time.time()
                while (args.recorder_time > 0 and time.time() - start_time < args.recorder_time) or args.recorder_time == 0:
                    world.wait_for_tick()
                    control = ego_actor.get_control()
                    location = ego_actor.get_location()
                    velocity = ego_actor.get_velocity()
                    timestamp = world.get_snapshot().timestamp.elapsed_seconds
                    writer.writerow([timestamp, control.steer, control.throttle, control.brake, location.x, location.y, location.z, velocity.x, velocity.y, velocity.z])

        # 修改: 可选继续等待所有车辆（日志，不阻塞记录）
        for _ in range(120):  # 额外1min
            world.wait_for_tick()
            actors = world.get_actors().filter('vehicle.*')
            if len(actors) >= expected_vehicles:
                print(f"Found {len(actors)} vehicles (>= {expected_vehicles}), all ready")
                break
            time.sleep(0.5)
        else:
            print("Timeout waiting for all vehicles, but recording continues")

        blueprints = world.get_blueprint_library().filter('vehicle.*')

        # ... (原生成车辆代码保持不变，包括 spawn_points, if args.safe, batch 等)

        print('spawned %d vehicles, press Ctrl+C to exit.' % len(actor_list))

    finally:

        print('\ndestroying %d actors' % len(actor_list))
        client.apply_batch_sync([carla.command.DestroyActor(x) for x in actor_list])

        print("Stop recording")
        client.stop_recorder()


if __name__ == '__main__':

    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        print('\ndone.')
