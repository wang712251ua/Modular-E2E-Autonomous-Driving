# 🚗 End-to-End Autonomous Driving with ONNX Deployment

## 📖 Introduction

This project implements a complete autonomous driving pipeline within the CARLA simulator. It features a dual-module architecture: **Perception** (YOLOv8) and **End-to-End Planning** (CNN-LSTM). The core achievement of this project is the successful migration of deep learning models from PyTorch to **ONNX Runtime**, ensuring high-performance execution and cross-platform compatibility.

## 🌟 Key Features

* **Neural Pilot**: A ResNet-18 + LSTM architecture that "remembers" the last 5 frames of driving to make smoother steering and throttle decisions.
* **Real-time Perception**: Fine-tuned YOLOv8 capable of identifying vehicles, traffic lights, and signs even in high-speed highway environments.
* **High-Performance ONNX Engine**: Both perception and planning models are deployed via ONNX(Open Neural Network Exchange) Runtime, bypassing the heavy overhead of the PyTorch framework.
* **Tesla-style Visualization**: An integrated UI showing real-time steering angles, throttle/brake intensity, and object detection labels.

## 🚀 Performance & Results

* **Scenario**: Tested in **CARLA Town04** (High-speed highway).
* **Success Metric**: Successfully completed a continuous 1500-frame run, including **3 consecutive high-speed obstacle avoidances** without manual intervention.
* **Latency**: Optimized for real-time inference, significantly reducing the computational load on the CPU/GPU compared to raw training environments.

## 📂 Repository Structure

```text
├── 05_deployment_onnx/
│   ├── scripts/
│   │   ├── export_e2e_onnx.py          # Model conversion & verification script
│   │   ├── run_onnx_closed_loop.py     # Real-time CARLA integration
│   │   └── generate_offline_demo.py    # Video synthesis & UI rendering
│   ├── weights/
│   │   ├── yolov8n_best.onnx           # Optimized Perception Model
│   │   └── best_e2e_final.onnx         # Optimized Planning Model
│   ├── results/
│   │   └── tesla_fsd_offline_demo.mp4     
│   └── README.md

```

---

