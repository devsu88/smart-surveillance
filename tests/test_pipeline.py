"""Pipeline and CLI end to end, with a scripted detector in place of the neural network."""

import json
from argparse import Namespace

import cv2
import numpy as np

from smart_surveillance.analytics import BackgroundExporter, LineCrossingAnalytics
from smart_surveillance.cli import run
from smart_surveillance.pipeline import Pipeline
from smart_surveillance.tracking import SortTracker

LINE = (0, 250, 640, 250)


class WalkingPerson:
    """Detector stand-in: one person walking down through the line at x=300, one frame per call."""

    def __init__(self, start_bottom=150, step=6):
        self.calls = 0
        self.start_bottom, self.step = start_bottom, step

    def detect(self, frame):
        bottom = self.start_bottom + self.step * self.calls
        self.calls += 1
        return np.array([[280, bottom - 80, 320, bottom, 0.9, 1]], dtype=float)


def make_pipeline(detector, exporter=None):
    return Pipeline(detector, SortTracker(max_age=5, min_hits=3), LineCrossingAnalytics(LINE, exporter=exporter))


def test_a_person_walking_through_the_line_is_counted_once():
    pipeline = make_pipeline(WalkingPerson())
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    result = None
    for i in range(40):
        result = pipeline.process(frame, timestamp=i / 30)
    assert result.counts == {1: 1}
    assert result.tracks.shape[1] == 6


def test_a_frame_without_detections_is_handled():
    class Nothing:
        def detect(self, frame):
            return np.empty((0, 6))

    result = make_pipeline(Nothing()).process(np.zeros((360, 640, 3), dtype=np.uint8), timestamp=0)
    assert result.counts == {} and len(result.tracks) == 0


def write_video(path, frames=40, size=(640, 360), fps=30):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    writer.release()


def test_the_cli_writes_an_annotated_video_events_and_a_summary(tmp_path):
    video, annotated, events = tmp_path / "in.mp4", tmp_path / "out.mp4", tmp_path / "events.jsonl"
    write_video(video)
    pipeline = make_pipeline(WalkingPerson(), exporter=BackgroundExporter(str(events)))
    args = Namespace(source=str(video), config=None, output=str(annotated), events=None, display=False, max_frames=None, tensorboard=None)

    summary = run(args, pipeline=pipeline)

    assert summary["frames"] == 40
    assert summary["counts"] == {"Person": 1}
    out = cv2.VideoCapture(str(annotated))
    assert int(out.get(cv2.CAP_PROP_FRAME_COUNT)) == 40
    out.release()
    (event,) = [json.loads(line) for line in events.read_text().splitlines()]
    assert event["class"] == "Person" and event["direction"] == "down"


def test_max_frames_stops_early(tmp_path):
    video = tmp_path / "in.mp4"
    write_video(video)
    args = Namespace(source=str(video), config=None, output=None, events=None, display=False, max_frames=10, tensorboard=None)
    assert run(args, pipeline=make_pipeline(WalkingPerson()))["frames"] == 10
