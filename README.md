# Smart Surveillance

Detects people and vehicles in a video, tracks each one with a persistent ID, and counts how many cross a virtual
line, split by class (cars, persons, trucks…). It runs on files and cameras, writes an annotated video and a JSON-lines
log of every crossing, and its detector and tracker can be reused as a library.

![Line-crossing demo](docs/demo.png)

## How it works

```mermaid
flowchart LR
    V[Video frame] --> D[Detector]
    D -- boxes, class, score --> T[SORT tracker]
    T -- boxes with persistent IDs --> A[Line-crossing analytics]
    A --> C[Counters per class]
    A --> E[(events.jsonl)]
    T --> R[Renderer]
    C --> R
    R --> O[Annotated video]
```

- **Detector** (`detection.py`): returns `[x1, y1, x2, y2, score, class_id]` for the configured COCO classes. Backends:

  | Backend (`model.name`) | Library | Licence | Notes |
  |---|---|---|---|
  | `fasterrcnn_resnet50_fpn` (default) | torchvision | BSD | accurate, slow |
  | `fasterrcnn_mobilenet_v3_large_fpn` | torchvision | BSD | lighter, for CPU or weak GPUs |
  | `rtdetr_r18vd`, `rtdetr_r50vd` | Hugging Face transformers | Apache-2.0 | real-time transformer detector |

  YOLO was left out on purpose: the common implementation is AGPL-licensed, which would carry over to any project
  that builds on this one.
- **Tracker** (`tracking.py`): SORT, a Kalman filter per object plus Hungarian assignment on box overlap. IDs restart
  for every tracker instance.
- **Analytics** (`analytics.py`): remembers on which side of the line each object was last seen. A crossing counts when
  it appears on the other side **and** its path cuts the line *segment* (not the infinite line through it). Each object
  counts once. An anti-flicker rule ignores a same-class crossing shortly after and near another one, which is
  how a tracker ID switch looks. That window runs on **video time**, so results do not depend on processing speed.
- **Events**: each counted crossing is appended to a JSONL file by a background thread, so disk I/O never slows the video loop.

## Install

```bash
uv sync                       # tracker, analytics, CLI (no neural network)
uv sync --extra torchvision   # + Faster R-CNN backends (installs torch)
uv sync --extra rtdetr        # + RT-DETR backends (installs torch and transformers)
```

The detector backends are extras on purpose: torch is several gigabytes, and the tracker, the analytics and the tests
do not need it.

## Use

```bash
# annotated video + summary, no display needed
uv run smart-surveillance --source road.mp4 --output annotated.mp4 --events crossings.jsonl

# live window from the webcam (press q to quit)
uv run smart-surveillance --source 0 --display
```

It prints a summary such as `{"frames": 900, "fps": 24.1, "counts": {"Car": 7, "Person": 3}}`. Other options:
`--config my.yaml`, `--max-frames N`, `--tensorboard DIR` (FPS to TensorBoard; needs `uv sync --extra monitoring`).

### Configuration

The defaults ship with the package (`src/smart_surveillance/default_config.yaml`); pass your own file with `--config`.

- `model.name`, `model.confidence_threshold`, `model.device` (falls back to CPU without CUDA)
- `tracking.classes`: COCO ids to follow (1 person, 2 bicycle, 3 car, 4 motorcycle, 6 bus, 8 truck)
- `analytics.line_crossing`: the line `x1, y1, x2, y2` in pixels. **Set it for your camera and resolution.**

### As a library

```python
from smart_surveillance import Pipeline, load_config

pipeline = Pipeline.from_config(load_config(), events_path="crossings.jsonl")
result = pipeline.process(frame_bgr, timestamp=seconds_into_video)
result.tracks   # [x1, y1, x2, y2, track_id, class_id]
result.counts   # {class_id: crossings so far}
pipeline.close()
```

## Compare detectors on your hardware

```bash
uv run smart-surveillance-benchmark --source road.mp4 --frames 100
```

prints milliseconds per frame and FPS for each backend on the same frames. No numbers are published here because the
speed depends heavily on the GPU; run it before choosing a backend.

## Tests

```bash
uv run pytest
```

38 tests, none of which need torch or a GPU: the tracker on synthetic boxes, the line geometry (segment limits,
points exactly on the line, diagonal lines, anti-flicker, event export), the whole pipeline and the CLI on a generated
video with a scripted detector. CI runs lint and tests on every push.

## Docker

```bash
docker build -t smart-surveillance .
docker run --gpus all -v "$PWD/videos:/data" smart-surveillance --source /data/in.mp4 --output /data/out.mp4
```

The image is headless: it writes the annotated video instead of opening a window.

## Limitations

- **The detector backends are not covered by automated tests**, since they need torch. The Faster R-CNN code is the
  original; the RT-DETR backend and the benchmark were added without being run on a GPU yet.
- SORT uses box overlap only (no appearance features), so IDs can switch when objects cross or are hidden for long.
- Each object is counted once, in whichever direction it first crosses.
- The line is fixed per camera and not calibrated automatically; perspective is not corrected.
- No sample video is included (the one in the first version was third-party footage). Use any video.
