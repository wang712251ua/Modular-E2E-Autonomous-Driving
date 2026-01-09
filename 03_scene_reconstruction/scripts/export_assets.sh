
#!/bin/bash
# Description: Export assets

# 1. Render GS Image Sequence (Splatfacto)
ns-render dataset \
    --load-config outputs/unnamed/splatfacto/2025-12-21_160325/config.yml \
    --output-path exports/render_sequence_gs \
    --rendered-output-names rgb \
    --split train \
    --image-format png

# 2. Render NeRF Image Sequence (Nerfacto)
ns-render dataset \
    --load-config outputs/unnamed/nerfacto/2025-12-22_110758/config.yml \
    --output-path exports/nerf_rgb_video.mp4 \
    --rendered-output-names rgb \
    --split train

# 3. Export GS Model (.ply for SuperSplat)
ns-export gaussian-splat \
    --load-config outputs/unnamed/splatfacto/2025-12-21_160325/config.yml \
    --output-dir exports/scene_0061_final/

# 4. Export NeRF Point Cloud (.ply for MeshLab)
ns-export pointcloud \
    --load-config outputs/unnamed/nerfacto/2025-12-22_110758/config.yml \
    --output-dir exports/nerf_pc/ \
    --num-points 1000000 \
    --normal-method none
