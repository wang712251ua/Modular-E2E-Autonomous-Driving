# End-to-End Autonomous Driving (ResNet + LSTM)

## 📖 Introduction

This repository implements an **End-to-End (E2E) Imitation Learning** system focused on Highway Overtaking scenarios in CARLA (Town04).

Unlike modular pipelines, this model maps raw visual inputs (RGB) directly to control commands. It addresses the challenge of **temporal consistency** using an LSTM architecture and ensures safety through a hybrid **Map-Based Guardrail**.

## 🌟 Key Features

* **Visual Encoder**: **ResNet18** backbone to extract features from 3-camera inputs.
* **Temporal Logic**: **LSTM** (Sequence Length = 5) to learn the vehicle's momentum and steering intent, reducing control oscillation.
* **Engineering Safety Layer**:
* **Map-Based Shield**: Implemented a spatial filter using CARLA's Map API to prevent the model from driving into walls or off-road.

## 📂 Repository directory structure

```text
├── 04_planning_e2e/
│   ├── scripts/
│   │   ├── train_final.py                # Training script (ResNet+LSTM)
│   │   └── run_demo_final_aggressive.py  # Demo script
│   ├── weights/
│   │   └── model_epoch06_best.pth        # Best performing weights
│   ├── results/
│   │   └── demo_success_1500.mp4         # 1-minute continuous autonomous driving
│   └── README.md

```

## 🚀 Train result & Demo Performance

Train result:
Train Loss(Mean Squared Error (MSE)): 0.00261 | Val Loss: 0.00279

The system was evaluated on the **Town04** Highway Loop.

| Metric | Result | Description |
| --- | --- | --- |
| **Duration** | **~75 Seconds** | Continuous driving without intervention (1500 frames @ 20FPS) |
| **Overtaking** | **3 Successful Passes** | Successfully navigated around dynamic obstacles |
| **Stability** | **High** | Reduced steering wobble using LSTM temporal smoothing |
| **Safety** | **100%** | Zero collisions with walls (Protected by Map Shield) |


---