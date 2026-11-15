"""One frame in, tracks and counters out: detection -> tracking -> line-crossing analytics."""

from dataclasses import dataclass, field

import numpy as np

from .analytics import BackgroundExporter, LineCrossingAnalytics
from .config import COCO_NAMES
from .detection import build_detector
from .tracking import SortTracker


@dataclass
class FrameResult:
    detections: np.ndarray  # [x1, y1, x2, y2, score, class_id]
    tracks: np.ndarray  # [x1, y1, x2, y2, track_id, class_id]
    counts: dict = field(default_factory=dict)  # class_id -> crossings so far


class Pipeline:
    def __init__(self, detector, tracker, analytics, names=None):
        self.detector = detector
        self.tracker = tracker
        self.analytics = analytics
        self.names = COCO_NAMES if names is None else names

    @classmethod
    def from_config(cls, config, events_path=None):
        exporter = BackgroundExporter(events_path) if events_path else None
        return cls(
            build_detector(config),
            SortTracker(max_age=5, min_hits=3, iou_threshold=0.3),
            LineCrossingAnalytics.from_config(config, exporter=exporter),
        )

    def process(self, frame_bgr, timestamp):
        """Run one frame. ``timestamp`` is the video time in seconds (frame index / fps)."""
        detections = self.detector.detect(frame_bgr)
        tracks = self.tracker.update(detections if len(detections) else np.empty((0, 6)))
        counts = self.analytics.process(tracks, coco_names=self.names, timestamp=timestamp)
        return FrameResult(detections, tracks, dict(counts))

    def close(self):
        if self.analytics.exporter is not None:
            self.analytics.exporter.close()
