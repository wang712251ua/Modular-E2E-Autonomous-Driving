# 3D Reconstruction — GS vs. NeRF Evaluation

## 📖 Introduction

This directory implements a comparative study between **Gaussian Splatting (Explicit)** and **Neural Radiance Fields (Implicit)** on real-world autonomous driving data. The project provides a comparative analysis of how these two architectures perform on sparse 2Hz data, highlighting the performance gap between GS (optimized for real-time throughput) and NeRF (optimized for high-fidelity reconstruction).

## 🐳 Environment

This project is developed using the official **Nerfstudio** Docker image:

* **Image**: `ghcr.io/nerfstudio-project/nerfstudio:latest`

**To start the environment:**

```bash
docker run --gpus all -it \
  -v /home/ubuntu/Autonomous/data:/workspace/data \
  ghcr.io/nerfstudio-project/nerfstudio:latest bash

```

## 🚀 Benchmark Results (Scene-0061)

The following metrics were recorded after 30,000 training steps for both models.

* **PSNR**: Peak Signal-to-Noise Ratio
* **SSIM**: Structural Similarity Index Measure

| Metric | Splatfacto (GS) | Nerfacto (NeRF) | Engineering Insight |
| --- | --- | --- | --- |
| **PSNR** | 16.50 | **18.11** | NeRF achieves higher metrics via pixel-averaging (blurring). |
| **SSIM** | 0.61 | **0.65** | High SSIM in NeRF reflects better global lighting consistency. |
| **Rendering FPS** | **11.83** | 0.21 | GS provides a significant throughput advantage (56x faster). |
| **Visual Fidelity** | **Sharp & Realistic** | **Blurry & Foggy** | GS captures crisp structures but struggles with frame alignment. |

#### 🔍 Artifacts Breakdown

* **Gaussian Splatting (GS)**:
* **Appearance**: Provides sharper details and higher visual realism in early frames.

* **Neural Radiance Fields (NeRF)**:
* **Appearance**: Extremely blurry, especially in later frames where view coverage is low.
* **Issues**: Suffering from "Mist-like" artifacts due to the lack of LiDAR depth supervision and sparse views. The model "guesses" missing geometry by outputting semi-transparent volumes, which mathematically inflates PSNR but degrades visual utility.

While my NeRF model achieved a higher PSNR of 18.11, the GS video was visually superior for autonomous driving tasks. This highlights a classic paradox in 3D reconstruction: PSNR often rewards the 'over-smoothing' inherent in implicit representations (NeRF) when data is sparse (2Hz). In contrast, GS maintains sharp object boundaries despite having lower metrics due to minor misalignment across the 2Hz keyframes.


## 📂 Exported Assets

```text
├── 03_scene_reconstruction/
│   ├── scripts/
│   │   ├── train_gs.sh           # Train Gaussian Splatting 
│   │   ├── train_nerf.sh         # Train NeRF
│   │   ├── eval_all.sh           # Evaluate both Gaussian Splatting and NeRF models
│   │   └── export_assets.sh      # Export assets 
│   ├── results/
│   │   ├── metrics/
│   │   │   ├── nuscenes_eval.json       # GS     
│   │   │   └── nerf_rgb_eval.json       # nerf   
│   │   ├── videos/
│   │   │   ├── nuscenes_stable_8s.mp4       # GS
│   │   │   └── nerf_rgb_result.mp4          # nerf
│   │   └── assets/
│   │       ├── splat.ply                # GS Model(Too large to upload to GitHub)
│   │       └── point_cloud.ply          # NeRF Cloud
│   └── README.md                 
```

* **GS Model**: `splat.ply` — High-speed rendering asset compatible with SuperSplat.
* **NeRF Cloud**: `point_cloud.ply` — 1-million point extraction representing the implicit geometry.

## 🛠 Engineering Challenges & Pivot

> **Depth Supervision**: Initial attempts to use `depth-nerfacto` with LiDAR supervision were halted due to a framework-level `TypeError` involving `numpy.int64` and `torch` tensor size compatibility. The project successfully pivoted to a high-fidelity RGB-only baseline to validate core reconstruction capabilities.

---

