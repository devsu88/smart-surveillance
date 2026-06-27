# Smart Surveillance & Line Crossing Engine 🚀

A production-ready, modular computer vision system designed for real-time object detection, tracking, and business analytics. The engine uses PyTorch (Faster R-CNN) for detection and the SORT algorithm for tracking. It features an advanced geometric engine to track crossing events across a virtual boundary, categorized dynamically by object class (e.g., Cars, Persons).

## 📸 Demo
![Line Crossing Demo](outputs/screenshot_20260627-130246.png)

## ✨ Features
* **Real-Time Object Detection**: Uses a pre-trained `FasterRCNN_ResNet50_FPN` model to detect objects with high accuracy.
* **Persistent Tracking (SORT)**: Implements the Simple Online and Realtime Tracking algorithm using Kalman Filters and the Hungarian Algorithm to assign persistent IDs to objects across frames.
* **Anti-Flickering Buffer**: A spatial-temporal memory buffer robust against short-term occlusions and tracker ID-switches.
* **Granular Business Analytics**: Geometrically tracks object centroids to calculate exact line-crossing events. Counts are dynamically split per COCO class (e.g., Cars, Persons, Trucks).
* **Asynchronous Data Export**: Non-blocking background thread that logs structured JSON line-crossing events into `outputs/crossings.jsonl` for downstream business intelligence.
* **Resource Monitoring**: Tracks CPU, VRAM, and FPS metrics, seamlessly integrated with TensorBoard.
* **GPU Acceleration First**: Automatically detects and leverages NVIDIA CUDA for massive performance gains, falling back to CPU if no GPU is available.
* **100% Reproducible**: Fully Dockerized using official PyTorch CUDA runtime images.
* **Clean OOP Architecture**: Designed with maintainability in mind. Configuration, Detection, Tracking, and Analytics are completely decoupled.

## 📁 Architecture Overview
* `config.yaml`: Centralized configuration for model thresholds, class selection, and line coordinates.
* `detection.py`: Wrapper around PyTorch torchvision models.
* `tracking.py`: Implementation of the SORT tracking algorithm.
* `analytics.py`: Geometric calculations using algebraic line equations to validate crossing events.
* `app.py`: The main orchestrator handling the video stream loop and OpenCV rendering.

## 🛠️ Installation

This project uses `uv` as the ultra-fast Python package manager.

1. Ensure you have `uv` installed.
2. Clone the repository and navigate to the project root.
3. Install the dependencies (automatically manages PyTorch with CUDA 12.1 support):
```bash
uv sync
```

## 🚀 Usage

Run the main application passing the video source via the command line interface:

```bash
# To run on a local video file
uv run app.py --source samples/13039992_640_360_30fps.mp4

# To run using your primary webcam
uv run app.py --source 0
```

### Controls
* Press **`q`** while the video window is focused to exit the stream gracefully.

## ⚙️ Configuration
All behavioral parameters are externalized in `config.yaml`. 

* **To move the red crossing line:** Adjust the `analytics.line_crossing` (x1, y1, x2, y2) coordinates to fit your camera's perspective and resolution.
* **To track different objects:** Modify the `tracking.classes` array using standard COCO Dataset IDs (e.g., 1 for Person, 3 for Car).
* **To improve accuracy/reduce noise:** Adjust the `model.confidence_threshold` (default is 0.6).

---

## 📊 MLOps Integration

### TensorBoard Monitoring
The application automatically logs system resources (CPU, GPU VRAM) and pipeline performance (FPS). To view the dashboards in real-time, run:
```bash
uv run tensorboard --logdir runs/
```
Then navigate to `http://localhost:6006` in your browser.

### Asynchronous Export
Check `outputs/crossings.jsonl` to see real-time crossing events being appended continuously without impacting video rendering performance.

### Docker
To build and run the containerized application (requires NVIDIA Container Toolkit for GPU acceleration):
```bash
# Build the image
docker build -t smart-surveillance .

# Run the container with GPU support and X11 forwarding (Linux)
docker run --gpus all -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix smart-surveillance
```