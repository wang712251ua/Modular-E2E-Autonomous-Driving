#!/bin/bash
# Description: Evaluate both Gaussian Splatting and NeRF models on nuScenes scene-0061
ns-eval --load-config outputs/unnamed/splatfacto/2025-12-21_160325/config.yml --output-path nuscenes_eval.json
ns-eval --load-config outputs/unnamed/nerfacto/2025-12-22_110758/config.yml --output-path nerf_rgb_eval.json
