# Perception Module for Autonomous-Driving(YOLOv8)

## 📖 Introduction
This repository contains the **Perception Layer** for autonomous driving system in CARLA. It utilizes a fine-tuned **YOLOv8** model to provide real-time environmental semantics (vehicles, traffic lights, signs) to downstream planning modules.

Unlike standard implementations that rely on raw CARLA ground truth, this module is trained on a **curated dataset** to eliminate occlusion noise ("Ghost Boxes"), ensuring high robustness in complex urban scenarios (Town03/04/05).

## 📂 Repository directory structure
```text
├── 02_perception_2d/           # [YOLO]
│   ├── scripts/
│   │   ├── split_yolo_data.py  # Split dataset into train/val
│   │   ├── test_inference.py   # Test inference on images
│   │   ├── train_yolo.py       # Fine-tuning script
│   │   └── train_yolo_v0.py    # Initial training script                
│   ├── weights/
│   │   └── yolov8n_best.pt     # Best trained weights        
│   ├── results/
│   │   ├──pred_result_0.jpg    # Sample inference results
│   │   └── ...
│   ├── configs/
│   │   └── dataset_split.yaml 
│   ├── dl_model_env.yml        # Environment               
│   └── README.md             
```

## 🚀 Key Performance Metrics

The following metrics were obtained from local training and evaluation runs and are provided for reference.

| Metric | Value | Hardware |
| :--- | :--- | :--- |
| **mAP@50** | **82.5%** | NVIDIA T4 |
| **Vehicle Acc.** | ~97% | - |
| **Traffic Light Acc.**| ~84% | - |


---
