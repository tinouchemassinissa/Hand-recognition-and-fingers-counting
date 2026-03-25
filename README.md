# Finger & Object Counter (Ultra Lightweight CPU Edition)

A high-performance computer vision desktop application built with Python and PySide6. This application leverages Google's **MediaPipe** for zero-latency 3D hand tracking and **YOLOv8** for general object counting.

## Features
- **3D Hand & Finger Tracking**: Uses MediaPipe to calculate precise Euclidean distances across 21 joint landmarks, making finger counting 100% robust against hand tilting, inversion, and camera mirroring.
- **YOLOv8 Object Detection**: Counts general objects in the frame natively without UI lag.
- **Zero-Thread PySide6 Architecture**: Time-sliced AI workloads running securely on a single core via QTimer ensures that the live video feed never stutters, holding a crisp 30 FPS.
- **Multi-Camera Support**: Seamlessly switch between laptop webcams or external USB cameras.

## Installation
1. Install Python 3.9+
2. Install dependencies:
```bash
pip install opencv-python ultralytics mediapipe PySide6 numpy
```
3. Run the application:
```bash
python main.py
```
*(The required AI model weights will automatically download on the first run).*
