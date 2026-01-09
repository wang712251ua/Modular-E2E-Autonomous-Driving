#!/bin/bash
# Train NeRF (Nerfacto) on nuScenes
nohup ns-train nerfacto \
    --vis viewer+tensorboard \
    nuscenes-data \
    --data scene-0061 \
    --data-dir /workspace/data/nuscenes \
    --cameras FRONT \
    --train-split-fraction 0.9
