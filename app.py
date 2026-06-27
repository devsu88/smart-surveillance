import cv2
import yaml
import time
import argparse
import numpy as np
import os
import psutil
import torch
from torch.utils.tensorboard import SummaryWriter
from detection import ObjectDetector
from tracking import SortTracker
from analytics import LineCrossingAnalytics

def load_config(path='config.yaml'):
    """
    Loads configuration parameters from a YAML file.
    
    Args:
        path (str): The file path to the YAML configuration.
        
    Returns:
        dict: A dictionary containing all configuration settings.
    """
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    """
    Main orchestrator function. Sets up the video capture, initializes 
    the deep learning models and tracking algorithms, and runs the 
    real-time video processing loop.
    """
    # Parse command-line arguments to allow flexible video inputs
    parser = argparse.ArgumentParser(description="Smart Surveillance & Line Crossing Engine")
    parser.add_argument('--source', type=str, default='0', help="Path to video file or '0' for webcam")
    args = parser.parse_args()

    print("[App] Loading configuration...")
    config = load_config()
    
    print("[App] Initializing modules...")
    # Initialize the three main pillars of the pipeline
    detector = ObjectDetector(config)
    tracker = SortTracker(max_age=5, min_hits=3, iou_threshold=0.3)
    analytics = LineCrossingAnalytics(config)
    
    print(f"[App] Starting Video Capture from {args.source}...")
    
    # If the source string is a digit (like '0'), treat it as an integer for webcam capture.
    # Otherwise, treat it as a file path.
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[Error] Could not open video source: {args.source}")
        return

    # Extract virtual line coordinates from the config for UI rendering
    line_cfg = config['analytics']['line_crossing']
    pt1 = (line_cfg['x1'], line_cfg['y1'])
    pt2 = (line_cfg['x2'], line_cfg['y2'])
    
    # Mapping standard COCO dataset class IDs to human-readable labels
    coco_names = {1: 'Person', 2: 'Bicycle', 3: 'Car', 4: 'Motorcycle', 6: 'Bus', 8: 'Truck'}
    
    # Variables for calculating real-time Frames Per Second (FPS)
    fps_time = time.time()
    fps_count = 0
    fps = 0
    
    # TensorBoard writer setup
    print("[App] Initializing TensorBoard...")
    writer = SummaryWriter(log_dir="runs/smart_surveillance")
    frame_idx = 0

    print("[App] Entering main loop. Press 'q' to quit.")
    
    # Main video processing loop
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Warning] Failed to grab frame. End of video stream.")
            break
            
        # ---------------------------------------------------------
        # 1. Object Detection (Deep Learning)
        # ---------------------------------------------------------
        # The detector returns a NumPy array with format:
        # [[x1, y1, x2, y2, confidence_score, class_id], ...]
        detections = detector.detect(frame)
        
        # ---------------------------------------------------------
        # 2. Object Tracking (SORT Algorithm)
        # ---------------------------------------------------------
        # We pass the first 6 elements of each detection to the tracker.
        # If no objects are detected, we pass an empty array with the expected shape (0, 6)
        # to prevent broadcasting errors in the IoU matrix calculation.
        tracks = tracker.update(detections[:, :6] if len(detections) > 0 else np.empty((0, 6)))
        
        # ---------------------------------------------------------
        # 3. Analytics (Line Crossing Logic)
        # ---------------------------------------------------------
        # The tracker returns the updated bounding boxes along with a persistent object ID.
        # Format: [[x1, y1, x2, y2, object_id, class_id], ...]
        # We process these tracks to determine if anyone crossed the virtual line.
        class_counts = analytics.process(tracks, coco_names=coco_names)
        
        # ---------------------------------------------------------
        # 4. Rendering & Visualization
        # ---------------------------------------------------------
        # Draw the virtual boundary line in red
        cv2.line(frame, pt1, pt2, (0, 0, 255), 2)
        
        for trk in tracks:
            # Safely unpack the tracking data depending on whether class_id was returned
            if len(trk) == 6:
                x1, y1, x2, y2, obj_id, class_id = [int(v) for v in trk]
            else:
                x1, y1, x2, y2, obj_id = [int(v) for v in trk[:5]]
                class_id = -1
                
            # Get the category label, fallback to 'Object' if unknown
            label = coco_names.get(class_id, str(class_id)) if class_id != -1 else 'Object'
            
            # Draw the bounding box around the object
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Overlay the label (without the ID)
            text = f"{label}"
            cv2.putText(frame, text, (x1, max(y1 - 10, 0)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Draw a dot at the bottom-center of the box (the point used for line-crossing checks)
            x_c = int((x1 + x2) / 2)
            cv2.circle(frame, (x_c, y2), 4, (255, 0, 0), -1)

        # Update the FPS counter every second
        fps_count += 1
        if time.time() - fps_time >= 1.0:
            fps = fps_count
            fps_count = 0
            fps_time = time.time()
            
        # Log resources and metrics to TensorBoard every 30 frames
        frame_idx += 1
        if frame_idx % 30 == 0:
            cpu_usage = psutil.cpu_percent()
            vram_usage = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
            
            writer.add_scalar("Performance/FPS", fps, frame_idx)
            writer.add_scalar("Performance/CPU_Usage_Percent", cpu_usage, frame_idx)
            writer.add_scalar("Performance/VRAM_Usage_MB", vram_usage, frame_idx)
            
        # Display performance metrics and the total business count on screen
        cv2.putText(frame, f"FPS: {fps}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        
        # Render individual counters for each detected class
        y_offset = 70
        for c_id, cnt in class_counts.items():
            # Try to get the real name, fallback to generic if unknown
            class_name = coco_names.get(c_id, f"Class {c_id}") if c_id != -1 else 'Unknown'
            # Format: 'Cars: 5' or 'Persons: 2'
            text = f"{class_name}s: {cnt}"
            cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            y_offset += 30

        # Render the fully annotated frame to the screen
        cv2.imshow("Smart Surveillance", frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save screenshot to outputs folder
            os.makedirs("outputs", exist_ok=True)
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            filename = f"outputs/screenshot_{timestamp}.png"
            cv2.imwrite(filename, frame)
            print(f"[App] Screenshot saved to {filename}")

    # Release hardware resources and close all GUI windows
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
