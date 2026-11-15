"""Command line entry point: ``smart-surveillance --source video.mp4 --output annotated.mp4``."""

import argparse
import json
import time

import cv2

from .config import COCO_NAMES, load_config
from .pipeline import Pipeline
from .render import annotate


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Detect, track and count objects crossing a virtual line.")
    parser.add_argument("--source", default="0", help="video file, or a camera index such as 0")
    parser.add_argument("--config", help="YAML config (default: the packaged one)")
    parser.add_argument("--output", help="write the annotated video to this file (mp4)")
    parser.add_argument("--events", help="append one JSON line per counted crossing to this file")
    parser.add_argument("--display", action="store_true", help="show a live window (press q to quit)")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--tensorboard", metavar="DIR", help="log FPS, CPU and VRAM to TensorBoard (needs the 'monitoring' extra)")
    return parser.parse_args(argv)


def _metrics_writer(log_dir):
    if not log_dir:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise SystemExit("--tensorboard needs the 'monitoring' extra: uv sync --extra monitoring") from exc
    return SummaryWriter(log_dir=log_dir)


def run(args, pipeline=None):
    """Process the source and return a summary dict. ``pipeline`` can be injected (used by the tests)."""
    config = load_config(args.config)
    pipeline = pipeline or Pipeline.from_config(config, events_path=args.events)
    line_cfg = config["analytics"]["line_crossing"]
    line = (line_cfg["x1"], line_cfg["y1"], line_cfg["x2"], line_cfg["y2"])

    source = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), source_fps, size) if args.output else None
    metrics = _metrics_writer(args.tensorboard)

    frames, counts, started = 0, {}, time.time()
    try:
        while args.max_frames is None or frames < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            result = pipeline.process(frame, timestamp=frames / source_fps)
            counts = result.counts
            frames += 1
            fps = frames / max(time.time() - started, 1e-9)
            if writer or args.display:
                annotate(frame, result, line, fps=fps, names=COCO_NAMES)
            if writer:
                writer.write(frame)
            if metrics and frames % 30 == 0:
                metrics.add_scalar("Performance/FPS", fps, frames)
            if args.display:
                cv2.imshow("Smart Surveillance", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        if metrics:
            metrics.close()
        if args.display:
            cv2.destroyAllWindows()
        pipeline.close()

    elapsed = time.time() - started
    return {
        "frames": frames,
        "seconds": round(elapsed, 2),
        "fps": round(frames / elapsed, 1) if elapsed else 0.0,
        "counts": {COCO_NAMES.get(class_id, str(class_id)): n for class_id, n in counts.items()},
    }


def main(argv=None):
    summary = run(parse_args(argv))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
