#!/bin/bash
# set -e  # 🌟 1. 移除 set -e，防止它在非关键错误（如 df）上退出

# 参数配置
MAP="Town03"
WEATHER="ClearNoon"
MAX_DURATION=120
SAVE_DIR="trajectories_runs"
VEHICLES=30
WALKERS=0
CARLA_IMAGE="carla-custom:0.9.15"


# 创建保存目录
mkdir -p $SAVE_DIR

# 循环生成 1 次 (先测一下，OK 再改 10)
for i in {5..5}; do
    echo "============================================="
    echo "=== 启动运行 (Run $i) ==="
    echo "============================================="
    SEED=$RANDOM

    echo "=== Running simulation $i with seed=$SEED (map/weather controlled by generate_traffic.py) ==="
        #-v /home/ubuntu/Autonomous/trajectories_runs/spawn_result_1.json:/output/spawn_result_1.json \

    docker run --rm --privileged --gpus all --net=host --shm-size=4g \
        -v /home/ubuntu/Autonomous/$SAVE_DIR:/output \
        -v /home/ubuntu/Autonomous/wait_for_carla.py:/scripts/wait_for_carla.py \
        -v /home/ubuntu/Autonomous/carla/PythonAPI/examples/generate_traffic.py:/home/carla/PythonAPI/examples/generate_traffic.py \
        -v /home/ubuntu/Autonomous/carla/PythonAPI/examples/start_recording.py:/home/carla/PythonAPI/examples/start_recording.py \
        $CARLA_IMAGE /bin/bash -c "
        # 🌟 (推荐) 在 Docker 内部使用 set -e，确保内部失败会传递出来
        set -e

        export PYTHONPATH=/home/carla/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg
        pkill -f CarlaUE4 || true

        # 启动 CARLA 服务器（地图/天气由 generate_traffic.py 控制）
        ./CarlaUE4.sh -RenderOffScreen &

        # 等待端口就绪
        for j in {1..120}; do
            sleep 2
            if timeout 1 bash -c 'cat < /dev/null > /dev/tcp/127.0.0.1/2000' 2>/dev/null; then
                echo 'CARLA server port open'
                break
            fi
        done

        # 调用 wait_for_carla.py (挂载在 /output)
        python3 /scripts/wait_for_carla.py

        cd /home/carla/PythonAPI/examples

        # 先 load map/weather (新参数 --load-only)
        # python3 generate_traffic.py --safe --no-rendering --load-only

        # 创建子目录
        mkdir -p /output/run_$i
        
        # 然后 start recorder (等 ego)
        # python3 start_recording.py -f /output/run_$i/trajectory_$i.log -t $((MAX_DURATION + 10)) --csv-output=/output/run_$i/recorder_$i.csv &
        # python3 start_recording.py -f /output/trajectory_${i}_replay.log -t $((MAX_DURATION + 10)) --csv-output=/output/ego_control_${i}_replay.csv &

	export PYTHONIOENCODING=UTF-8

        # 然后 spawn (新参数 --spawn-only, 加 seed/vehicles/save-config)
        python3 generate_traffic.py -n $VEHICLES -w $WALKERS -s $SEED --safe --no-rendering --save-config=/output/run_$i/spawn_result_$i.json --num-frames=1200 --csv-output=/output/run_$i/ego_control_$i.csv --output-dir=/output/run_$i &
        # python3 generate_traffic.py -n $VEHICLES -w $WALKERS -s $SEED --safe --no-rendering --spawn-only --save-config=/output/run_$i/spawn_result_$i.json --num-frames=1200 --csv-output=/output/run_$i/ego_control_$i.csv --output-dir=/output/run_$i &
        # python3 generate_traffic.py -n $VEHICLES -w $WALKERS -s $SEED --safe --no-rendering --spawn-only --save-config=/output/run_$i/spawn_result_$i.json --num-frames=1200 --csv-output=/output/run_$i/ego_control_$i.csv --output-dir=/output/run_$i --manual-control &
        # python3 generate_traffic.py -n $VEHICLES -s $SEED --safe --no-rendering --spawn-only --save-config=/output/spawn_result_$i.json &
        # python3 generate_traffic.py --safe --no-rendering --spawn-only --spawn-config=/output/spawn_result_$i.json &
        wait
        
        # 生成 traffic (后台) - 使用你修改过的 generate_traffic.py
        # python3 generate_traffic.py -n $VEHICLES -s $SEED --safe --no-rendering --save-config=/output/spawn_result_$i.json --recorder-filename=/output/trajectory_$i.log --csv-output=/output/ego_control_$i.csv --recorder-time=$((MAX_DURATION + 10)) &
        # python3 generate_traffic.py --safe --no-rendering --spawn-config=/output/spawn_result_$i.json --recorder-filename=/output/trajectory_${i}_replay.log --csv-output=/output/ego_control_${i}_replay.csv --recorder-time=$((MAX_DURATION + 10)) &
        # python3 generate_traffic.py -n $VEHICLES -s $SEED --safe --no-rendering --save-config=/output/spawn_result_$i.json &
        # python3 generate_traffic.py --safe --no-rendering --spawn-config=/output/spawn_result_1.json &  
        
        # 启动录制器 - 使用你修改过的 start_recording.py
        # python3 start_recording.py -n 0 -f /output/trajectory_$i.log -t $((MAX_DURATION + 10)) --spawn-config=/output/spawn_result_$i.json --csv-output=/output/ego_control_$i.csv &
        # python3 start_recording.py -n 0 -f /output/trajectory_${i}_replay.log -t $((MAX_DURATION + 10)) --spawn-config=/output/spawn_result_1.json --csv-output=/output/ego_control_${i}_replay.csv &

        # wait

       
        echo 'Simulation $i finished'
    "
    # 🌟 3. 关键修复：手动检查 Docker 运行是否成功
    DOCKER_EXIT_CODE=$?
    if [ $DOCKER_EXIT_CODE -ne 0 ]; then
        echo "Error: Docker run for $i failed with exit code $DOCKER_EXIT_CODE. 停止脚本。"
        exit 1 # Docker 失败是致命的，必须停止
    fi

    # 🌟 关键修复：在两次循环之间休眠 5 秒，等待端口释放
    echo "Run $i finished. Waiting 5 seconds for port cleanup..."
    sleep 5
    echo "============================================="
done

echo "All simulations done. Check $SAVE_DIR for .log, env_config.json, and env_check.log files."

