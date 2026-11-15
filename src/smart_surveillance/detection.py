"""Object detectors. Every backend returns the same thing: an (N, 6) array of
[x1, y1, x2, y2, confidence, coco_class_id] for the configured classes, with COCO ids in the
91-slot numbering used by torchvision (person=1, car=3, ...), so config and tracker never change.

torch is imported lazily, so the tracker and analytics can be used (and tested) without it.
"""

import cv2
import numpy as np

# COCO 80-class index (0..79) -> COCO category id (1..90, with gaps). RT-DETR predicts the 80-class index.
COCO91_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]

RTDETR_CHECKPOINTS = {"rtdetr_r18vd": "PekingU/rtdetr_r18vd", "rtdetr_r50vd": "PekingU/rtdetr_r50vd"}
TORCHVISION_MODELS = ("fasterrcnn_resnet50_fpn", "fasterrcnn_mobilenet_v3_large_fpn")


def _resolve_device(config):
    import torch

    wanted = config["model"].get("device", "cpu")
    return torch.device(wanted if torch.cuda.is_available() else "cpu")


def check_rtdetr_labels(id2label):
    """RT-DETR predicts the 80-class COCO index; fail loudly if a checkpoint uses another label set."""
    if len(id2label) != 80 or id2label[0] != "person" or id2label[2] != "car":
        raise RuntimeError("Unexpected RT-DETR label set: expected the 80 COCO classes in order.")


class _Detector:
    """Shared parsing of the config and of the output filter (no torch needed)."""

    def __init__(self, config):
        self.confidence_threshold = config["model"]["confidence_threshold"]
        self.target_classes = set(config["tracking"]["classes"])

    def _filter(self, boxes, scores, class_ids):
        keep = (scores >= self.confidence_threshold) & np.isin(class_ids, list(self.target_classes))
        if not keep.any():
            return np.empty((0, 6))
        return np.column_stack([boxes[keep], scores[keep], class_ids[keep]])

    def detect(self, frame_bgr):
        raise NotImplementedError


class TorchvisionDetector(_Detector):
    """Faster R-CNN from torchvision (ResNet-50 FPN: accurate but slow; MobileNetV3 FPN: lighter)."""

    def __init__(self, config):
        super().__init__(config)
        import torchvision

        self.device = _resolve_device(config)
        name = config["model"]["name"].lower()
        print(f"[Detection] Loading {name} on {self.device}...")
        if name == "fasterrcnn_resnet50_fpn":
            weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
        else:
            weights = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            self.model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
        self.model.to(self.device).eval()

    def detect(self, frame_bgr):
        import torch

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        with torch.no_grad():
            out = self.model([tensor])[0]
        return self._filter(out["boxes"].cpu().numpy(), out["scores"].cpu().numpy(), out["labels"].cpu().numpy())


class RTDetrDetector(_Detector):
    """RT-DETR (real-time detection transformer) through Hugging Face transformers, Apache-2.0."""

    def __init__(self, config):
        super().__init__(config)
        from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

        self.device = _resolve_device(config)
        name = config["model"]["name"].lower()
        checkpoint = RTDETR_CHECKPOINTS[name]
        print(f"[Detection] Loading {checkpoint} on {self.device}...")
        self.processor = RTDetrImageProcessor.from_pretrained(checkpoint)
        self.model = RTDetrForObjectDetection.from_pretrained(checkpoint).to(self.device).eval()
        check_rtdetr_labels(self.model.config.id2label)

    def detect(self, frame_bgr):
        import torch

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs, target_sizes=torch.tensor([[height, width]]), threshold=self.confidence_threshold
        )[0]
        labels = np.array([COCO91_IDS[i] for i in result["labels"].cpu().numpy()], dtype=int)
        return self._filter(result["boxes"].cpu().numpy(), result["scores"].cpu().numpy(), labels)


def build_detector(config):
    """Create the detector named in ``config['model']['name']``."""
    name = config["model"]["name"].lower()
    if name in TORCHVISION_MODELS:
        return TorchvisionDetector(config)
    if name in RTDETR_CHECKPOINTS:
        return RTDetrDetector(config)
    options = ", ".join(sorted((*TORCHVISION_MODELS, *RTDETR_CHECKPOINTS)))
    raise ValueError(f"Unknown model '{config['model']['name']}'. Available: {options}")
