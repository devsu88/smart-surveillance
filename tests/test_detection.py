"""Detector plumbing that needs no neural network (and no torch)."""

import numpy as np
import pytest

from smart_surveillance import load_config
from smart_surveillance.detection import (
    COCO91_IDS,
    _Detector,
    build_detector,
    check_rtdetr_labels,
)

CONFIG = {"model": {"name": "x", "confidence_threshold": 0.5}, "tracking": {"classes": [1, 3]}}


def test_only_confident_detections_of_the_tracked_classes_are_kept():
    d = _Detector(CONFIG)
    boxes = np.array([[0, 0, 10, 10], [0, 0, 20, 20], [0, 0, 30, 30], [0, 0, 40, 40]], dtype=float)
    scores = np.array([0.9, 0.4, 0.8, 0.95])
    classes = np.array([1, 1, 3, 17])  # a person, a weak person, a car, a cat
    kept = d._filter(boxes, scores, classes)
    assert kept.shape == (2, 6)
    assert kept[:, 5].tolist() == [1, 3]


def test_no_detection_gives_an_empty_array_with_six_columns():
    d = _Detector(CONFIG)
    assert d._filter(np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)).shape == (0, 6)


def test_coco_ids_map_the_80_class_index_to_the_91_slot_numbering():
    assert len(COCO91_IDS) == 80 and COCO91_IDS == sorted(set(COCO91_IDS))
    assert [COCO91_IDS[i] for i in (0, 1, 2, 3, 5, 7)] == [1, 2, 3, 4, 6, 8]  # person, bicycle, car, motorcycle, bus, truck


def test_the_rtdetr_label_check_accepts_coco80_and_rejects_anything_else():
    good = {i: "person" if i == 0 else "car" if i == 2 else "other" for i in range(80)}
    check_rtdetr_labels(good)
    with pytest.raises(RuntimeError):
        check_rtdetr_labels({i: "x" for i in range(91)})


def test_an_unknown_model_name_lists_the_options():
    config = {**CONFIG, "model": {**CONFIG["model"], "name": "yolo-9000"}}
    with pytest.raises(ValueError, match="rtdetr_r18vd"):
        build_detector(config)


def test_the_packaged_default_config_is_complete():
    config = load_config()
    assert {"model", "tracking", "analytics"} <= set(config)
    assert config["analytics"]["line_crossing"].keys() == {"x1", "y1", "x2", "y2"}


def test_the_benchmark_reports_time_and_detections_per_frame():
    import time

    from smart_surveillance.benchmark import benchmark

    class Slow:
        def detect(self, frame):
            time.sleep(0.01)
            return np.zeros((2, 6))

    result = benchmark(Slow(), [np.zeros((4, 4, 3), dtype=np.uint8)] * 5, warmup=1)
    assert result["detections_per_frame"] == 2.0
    assert 9 <= result["ms_per_frame"] <= 40
    assert result["fps"] == pytest.approx(1000 / result["ms_per_frame"], rel=0.05)
