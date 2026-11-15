"""Time the detector backends on the same frames: ``smart-surveillance-benchmark --source video.mp4``."""

import argparse
import json
import time

import cv2

from .config import load_config
from .detection import RTDETR_CHECKPOINTS, TORCHVISION_MODELS, build_detector


def benchmark(detector, frames, warmup=3):
    """Average detection time over ``frames`` (after ``warmup`` untimed runs) for one detector."""
    for frame in frames[:warmup]:
        detector.detect(frame)
    detections = 0
    started = time.perf_counter()
    for frame in frames:
        detections += len(detector.detect(frame))
    elapsed = time.perf_counter() - started
    ms = 1000.0 * elapsed / len(frames)
    return {"ms_per_frame": round(ms, 1), "fps": round(1000.0 / ms, 1), "detections_per_frame": round(detections / len(frames), 2)}


def read_frames(source, count):
    cap = cv2.VideoCapture(source)
    frames = []
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f"Could not read any frame from {source}")
    return frames


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare detector speed on the same video frames.")
    parser.add_argument("--source", required=True, help="video file")
    parser.add_argument("--models", nargs="+", default=[*TORCHVISION_MODELS, *RTDETR_CHECKPOINTS], help="backends to time")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--device", default="cuda:0", help="falls back to cpu when CUDA is not available")
    args = parser.parse_args(argv)

    frames = read_frames(args.source, args.frames)
    results = {}
    for name in args.models:
        config = load_config()
        config["model"].update({"name": name, "device": args.device})
        try:
            results[name] = benchmark(build_detector(config), frames)
        except ImportError as exc:
            results[name] = {"skipped": f"missing dependency: {exc.name}"}
    print(f"{len(frames)} frames of {frames[0].shape[1]}x{frames[0].shape[0]} from {args.source}, device {args.device}\n")
    print("| model | ms/frame | FPS | detections/frame |\n|---|---|---|---|")
    for name, r in results.items():
        print(f"| {name} | {r.get('ms_per_frame', '-')} | {r.get('fps', '-')} | {r.get('detections_per_frame', r.get('skipped', '-'))} |")
    print("\n" + json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
