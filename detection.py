import torch
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
import numpy as np
import cv2

class ObjectDetector:
    """
    A wrapper class for the PyTorch torchvision Faster R-CNN object detection model.
    It handles model initialization, device allocation (CPU/GPU), image preprocessing,
    and inference execution, returning filtered bounding boxes.
    """
    def __init__(self, config):
        """
        Initializes the ObjectDetector with the provided configuration.
        
        Args:
            config (dict): A dictionary loaded from config.yaml containing model parameters.
        """
        # Automatically select CUDA if available and specified in config, otherwise fallback to CPU
        self.device = torch.device(config['model']['device'] if torch.cuda.is_available() else 'cpu')
        
        # Minimum confidence score required to accept a detection
        self.confidence_threshold = config['model']['confidence_threshold']
        
        # A list of COCO class IDs that we want to track (e.g., 1 for person, 3 for car)
        self.target_classes = config['tracking']['classes']
        
        print(f"[Detection] Loading model on {self.device}...")
        
        # Load the default pre-trained weights for Faster R-CNN with a ResNet-50 backbone
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
        
        # Move the model to the target device (GPU or CPU)
        self.model.to(self.device)
        
        # Set the model to evaluation mode. This disables layers like Dropout and BatchNorm 
        # that behave differently during training.
        self.model.eval()

    def detect(self, frame_bgr):
        """
        Executes object detection on a single BGR image frame from OpenCV.
        
        Args:
            frame_bgr (numpy.ndarray): The raw video frame in BGR format.
            
        Returns:
            numpy.ndarray: An array of detections with shape (N, 6).
                           Each row contains [x1, y1, x2, y2, confidence_score, class_id].
        """
        # OpenCV reads images in BGR format, but PyTorch models expect RGB format
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        # Convert the NumPy array (H, W, C) to a PyTorch tensor (C, H, W)
        # We also normalize the pixel values from the range [0, 255] to [0.0, 1.0]
        tensor_img = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
        
        # Transfer the tensor to the allocated device (VRAM if using GPU)
        tensor_img = tensor_img.to(self.device)
        
        # Disable gradient calculation to save memory and speed up inference
        with torch.no_grad():
            # The model expects a list of tensors. We pass our single frame and extract the first result.
            predictions = self.model([tensor_img])[0]
            
        # Move prediction tensors back to CPU memory and convert them to NumPy arrays
        boxes = predictions['boxes'].cpu().numpy()
        scores = predictions['scores'].cpu().numpy()
        labels = predictions['labels'].cpu().numpy()
        
        detections = []
        
        # Iterate over all proposed detections
        for box, score, label in zip(boxes, scores, labels):
            # Filter out detections that have low confidence or belong to an unwanted class
            if score >= self.confidence_threshold and label in self.target_classes:
                x1, y1, x2, y2 = box
                # Append the filtered detection in the format expected by the tracking algorithm
                detections.append([x1, y1, x2, y2, score, label])
                
        return np.array(detections)

