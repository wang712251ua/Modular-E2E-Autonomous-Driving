#!/bin/bash
# Train Gaussian Splatting (Splatfacto) on nuScenes
ns-train splatfacto \
    --vis viewer+tensorboard \
    --pipeline.model.num-downscales 2 \
    nuscenes-data \
    --data scene-0061 \
    --data-dir /workspace/data/nuscenes \
    --cameras FRONT \
    --train-split-fraction 0.9
