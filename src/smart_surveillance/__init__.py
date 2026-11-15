"""Real-time object detection, tracking and line-crossing analytics.

The detector and tracker are reusable on their own (``build_detector``, ``SortTracker``); the
analytics and the pipeline add the line-crossing counters used by the ``smart-surveillance`` CLI.
"""

from .analytics import BackgroundExporter, LineCrossingAnalytics
from .config import load_config
from .detection import build_detector
from .pipeline import FrameResult, Pipeline
from .tracking import SortTracker

__all__ = [
    "BackgroundExporter",
    "FrameResult",
    "LineCrossingAnalytics",
    "Pipeline",
    "SortTracker",
    "build_detector",
    "load_config",
]
