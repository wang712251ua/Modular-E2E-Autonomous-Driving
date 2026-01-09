#!/usr/bin/env python

# Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

import glob
import os
import sys
import time

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla

import argparse
import logging

def main():
    argparser = argparse.ArgumentParser(
        description='Ego vehicle autopilot control script')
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
        '--tm-port',
        metavar='P',
        default=8000,
        type=int,
        help='Port to communicate with TM (default: 8000)')
    argparser.add_argument(
        '--mode',
        type=str,
        default='autopilot',
        help='Control mode: autopilot or model (default: autopilot)')

    args = argparser.parse_args()

    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(10.0)
        world = client.get_world()

        # 检查并设置同步模式（与generate_traffic一致，避免卡死）
        settings = world.get_settings()
        if not settings.synchronous_mode:
            synchronous_master = True
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 0.05
            world.apply_settings(settings)
        else:
            synchronous_master = False

        # 等待并搜索ego via role_name，调整sleep为0.1s以更快控制
        ego_actor = None
        for _ in range(600):  # 600次 * 0.1s = 60s
            world.wait_for_tick()
            actors = world.get_actors().filter('vehicle.*')
            for actor in actors:
                if actor.attributes.get('role_name') == 'hero':
                    ego_actor = actor
                    print(f"Ego found via role_name: ID {actor.id}")
                    break
            if ego_actor:
                break
            time.sleep(0.1)
        else:
            print("Timeout 1min waiting for ego vehicle, exiting")
            return

        if not ego_actor:
            print("Warning: No ego vehicle found, exiting")
            return

        # 根据mode控制ego
        traffic_manager = client.get_trafficmanager(args.tm_port)
        if args.mode == 'autopilot':
            ego_actor.set_autopilot(True, traffic_manager.get_port())
            print("Autopilot mode enabled for ego")
        elif args.mode == 'model':
            # 预留模型接口占位（未来接入模型预测control）
            print("Model mode: Pre-reserved for model control")
            while True:  # 示例循环，替换为模型逻辑
                if synchronous_master:
                    world.tick()
                else:
                    world.wait_for_tick()
                control = carla.VehicleControl()  # 占位control
                # TODO: control.steer/throttle/brake = model.predict(...)
                ego_actor.apply_control(control)
        else:
            print("Invalid mode, exiting")
            return

        # 保持运行，直到模拟结束
        while ego_actor.is_alive:
            if synchronous_master:
                world.tick()
            else:
                world.wait_for_tick()

    finally:
        # 恢复设置
        if 'synchronous_master' in locals() and synchronous_master:
            settings = world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            world.apply_settings(settings)
        print("Ego control finished")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        print('\ndone.')