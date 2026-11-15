import json
import os
import queue
import threading
import time
from collections import deque


class BackgroundExporter:
    """
    Asynchronous data exporter. Runs a daemon thread that pulls line crossing events
    from a queue and appends them to a JSON Lines (JSONL) file, so disk I/O never blocks
    the video loop. Call ``close()`` to flush the queue before exiting.
    """

    def __init__(self, output_file):
        self.output_file = output_file
        directory = os.path.dirname(self.output_file)
        if directory:
            os.makedirs(directory, exist_ok=True)
        self.queue = queue.Queue()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _run(self):
        while True:
            event = self.queue.get()
            if event is None:
                self.queue.task_done()
                break
            try:
                with open(self.output_file, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event) + "\n")
            except OSError as exc:
                print(f"[Exporter Error] {exc}")
            finally:
                self.queue.task_done()

    def log_crossing(self, object_id, class_name, direction, video_time):
        self.queue.put(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "video_time": round(float(video_time), 2),
                "object_id": object_id,
                "class": class_name,
                "direction": direction,
            }
        )

    def close(self):
        """Write everything still queued, then stop the worker."""
        self.queue.put(None)
        self.worker.join()


def _sign(value):
    return int(value > 0) - int(value < 0)


def _orientation(ax, ay, bx, by, px, py):
    """Cross product of (b - a) and (p - a): positive on one side of the line a->b, negative on the other."""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


class LineCrossingAnalytics:
    """
    Counts objects crossing a virtual line segment.

    For every tracked object it remembers the side of the line it was last seen on. When the object
    shows up on the other side, the straight path between the two positions must cut the *segment*
    (not just the infinite line through it) for the crossing to count. Each object is counted once.

    Two details make it robust:
    - a point sitting exactly on the line is ignored until it leaves it, so it cannot hide a crossing;
    - the anti-flicker window uses video time, not wall-clock time, so results do not depend on how
      fast the video is processed.
    """

    def __init__(self, line, exporter=None, flicker_seconds=3.0, flicker_pixels=100.0, forget_after=30):
        """
        Args:
            line: (x1, y1, x2, y2) end points of the virtual line segment, in pixels.
            exporter: optional BackgroundExporter that receives one event per counted crossing.
            flicker_seconds: a same-class crossing closer than this (in time) and within
                ``flicker_pixels`` horizontally of a previous one is treated as a tracker ID switch.
            forget_after: frames an object may stay untracked before its history is dropped.
        """
        self.x1, self.y1, self.x2, self.y2 = line
        # Line equation A*x + B*y + C = 0, so the sign of A*x + B*y + C tells which side a point is on.
        self.A = self.y2 - self.y1
        self.B = -(self.x2 - self.x1)
        self.C = (self.x2 * self.y1) - (self.x1 * self.y2)

        self.exporter = exporter
        self.flicker_time_threshold = flicker_seconds
        self.flicker_dist_threshold = flicker_pixels
        self.forget_after = forget_after

        self.class_counts = {}
        self.counted_ids = set()
        self.recent_crossings = deque(maxlen=30)  # (timestamp, class_id, x_center)
        self._state = {}  # object_id -> [last_side, last_point, frames_since_seen]

    @classmethod
    def from_config(cls, config, exporter=None):
        line = config["analytics"]["line_crossing"]
        return cls((line["x1"], line["y1"], line["x2"], line["y2"]), exporter=exporter)

    def evaluate_point(self, x, y):
        """Signed distance-like value of a point from the line: > 0 on one side, < 0 on the other."""
        return (self.A * x) + (self.B * y) + self.C

    def _path_cuts_segment(self, p, q):
        """True if the straight path p -> q intersects the line segment (touching an end point counts)."""
        d3 = _orientation(p[0], p[1], q[0], q[1], self.x1, self.y1)
        d4 = _orientation(p[0], p[1], q[0], q[1], self.x2, self.y2)
        return d3 * d4 <= 0

    def process(self, tracks, coco_names=None, timestamp=None):
        """
        Update the counters with the tracks of the current frame.

        Args:
            tracks: rows of [x1, y1, x2, y2, object_id, (optional) class_id].
            coco_names: optional {class_id: name} used for the exported events.
            timestamp: video time of this frame, in seconds. Defaults to the wall clock.

        Returns:
            dict: crossing counts per class id.
        """
        now = time.time() if timestamp is None else timestamp
        seen = set()

        for trk in tracks:
            if len(trk) < 5:
                continue
            x1, _, x2, y2, obj_id = trk[:5]
            class_id = int(trk[5]) if len(trk) >= 6 else -1
            obj_id = int(obj_id)
            seen.add(obj_id)

            # Bottom-centre of the box: where a person's feet or a vehicle's wheels touch the ground.
            point = ((x1 + x2) / 2.0, y2)
            side = _sign(self.evaluate_point(*point))

            state = self._state.get(obj_id)
            if side == 0:
                if state is not None:
                    state[2] = 0
                continue
            if state is None:
                self._state[obj_id] = [side, point, 0]
                continue

            last_side, last_point, _ = state
            state[2] = 0
            if side == last_side:
                state[1] = point
                continue

            # Opposite side from where it was last seen: a candidate crossing.
            state[0], state[1] = side, point
            if obj_id in self.counted_ids or not self._path_cuts_segment(last_point, point):
                continue
            self.counted_ids.add(obj_id)
            if self._is_flicker(now, class_id, point[0]):
                continue

            self.class_counts[class_id] = self.class_counts.get(class_id, 0) + 1
            self.recent_crossings.append((now, class_id, point[0]))
            if self.exporter is not None:
                name = (coco_names or {}).get(class_id, "Unknown") if class_id != -1 else "Unknown"
                self.exporter.log_crossing(obj_id, name, self._direction(last_point, point), now)

        self._forget_stale(seen)
        return self.class_counts

    def _direction(self, last_point, point):
        """Direction of travel on screen. Objects cross a mostly horizontal line vertically (down/up)
        and a mostly vertical line horizontally (right/left)."""
        if abs(self.x2 - self.x1) >= abs(self.y2 - self.y1):
            return "down" if point[1] > last_point[1] else "up"
        return "right" if point[0] > last_point[0] else "left"

    def _is_flicker(self, now, class_id, x_center):
        return any(
            (now - t) < self.flicker_time_threshold and c_id == class_id and abs(x_center - x_c) < self.flicker_dist_threshold
            for t, c_id, x_c in self.recent_crossings
        )

    def _forget_stale(self, seen):
        for obj_id in list(self._state):
            if obj_id in seen:
                continue
            self._state[obj_id][2] += 1
            if self._state[obj_id][2] > self.forget_after:
                del self._state[obj_id]
