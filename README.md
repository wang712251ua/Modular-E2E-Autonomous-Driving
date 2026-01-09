# 🚗 Modular E2E Autonomous Driving: Perception to Real-Time Deployment

## 📺 Project Demos

* **End-to-End Driving (CARLA Town04 - ONNX Deployment)**: [Watch on YouTube](https://youtu.be/byKwLJ3D9kA)
* **3D Scene Reconstruction (nuScenes - Gaussian Splatting)**: [Watch on YouTube](https://youtu.be/9xpev3JiXX4)

---

## 📖 Project Overview

This project constructs an End-to-End (E2E) autonomous driving prototype designed to navigate complex traffic flows.  The core technical highlights include:

* **E2E Imitation Learning**: A ResNet-18 + LSTM architecture that utilizes temporal awareness (5-frame sequence) for smooth steering and throttle decisions. 


* **Robust Perception**: A fine-tuned YOLOv8 model that identifies vehicles, traffic lights, and signs, trained on curated data to eliminate "Ghost Box" occlusion artifacts. 


* **High-Performance Deployment**: Complete migration from PyTorch to **ONNX Runtime** for inference, reducing model latency and eliminating training framework dependencies for lightweight deployment.


* **3D Scene Reconstruction**: A comparative study between Gaussian Splatting (GS) and Neural Radiance Fields (NeRF) regarding scene reconstruction from sparse real-world data. 


---

## 📂 System Architecture

### 1. Data Pipeline

* **Perception Data**: Adapted from the Danielkjo dataset, filtered for occlusion to ensure visual consistency. 


* **E2E Expert Data**: 100% self-collected in CARLA Town04, utilizing a 3-camera setup (Left/Center/Right) to teach the model lane recovery and improve robustness. 



### 2. Perception Module

* **Model**: Fine-tuned YOLOv8n. 


* **Metrics**: Achieved **82.5% mAP@50** on an NVIDIA T4. 



### 3. 3D Reconstruction (GS vs. NeRF)

* **Benchmark**: Conducted on the nuScenes `scene-0061` dataset. 


* **Findings**: Gaussian Splatting provided a **56x throughput advantage** (11.83 FPS vs. 0.21 FPS) and superior visual sharpness compared to the "mist-like" artifacts found in sparse-view NeRF reconstructions. 



### 4. E2E Planning & Safety

* **Temporal Logic**: LSTM integration effectively reduced control oscillation by learning vehicle momentum. 


* **Engineering Guardrail**: Implemented a **Map-Based Shield** using CARLA’s API to act as a spatial filter, ensuring **safety** by preventing off-road excursions or wall collisions. 


### 5. ONNX Deployment & Closed-Loop Integration

* **Model Export**: Converted YOLO (detection) and E2E (planning) models from PyTorch to ONNX format.


* **Real-Time System**: Integrated ONNX Runtime for closed-loop autonomous driving in CARLA.


* **Live Dashboard**: Tesla-style UI displaying detection boxes, steering visualization, and control metrics in real-time.

---

## 🚀 Key Performance Results

| Metric | Result | Environment / Hardware |
| --- | --- | --- |
| **Perception mAP@50** | **82.5%** | CARLA / NVIDIA T4  |
| **Autonomous Duration** | **~75 Seconds** | Town04 Highway Loop (1500 frames)  |
| **Overtaking Success** | **3 Successful Passes** | Town04 Dynamic Obstacles  |
| **3D Rendering Speed** | **11.83 FPS** | Gaussian Splatting (Splatfacto)  |

---

## 🛠️ Technical Stack

* **Simulator**: CARLA 0.9.14 


* **Frameworks**: PyTorch, ONNX Runtime, Ultralytics, Nerfstudio 


* **Models**: YOLOv8, ResNet18, LSTM, Gaussian Splatting (GS), NeRF 


* **Infrastructure**: Docker, AWS EC2 (G4dn), Linux 

