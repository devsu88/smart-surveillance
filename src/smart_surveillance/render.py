"""Drawing of the results on a frame (boxes, counting line, counters)."""

import cv2

from .config import COCO_NAMES


def annotate(frame, result, line, fps=None, names=None):
    """Draw the tracks, the counting line and the per-class counters on ``frame`` (in place)."""
    names = COCO_NAMES if names is None else names
    x1, y1, x2, y2 = line
    cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)

    for track in result.tracks:
        bx1, by1, bx2, by2, _, class_id = (int(v) for v in track[:6])
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
        cv2.putText(frame, names.get(class_id, "Object"), (bx1, max(by1 - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        # The dot is the point used for the line-crossing test: bottom centre of the box.
        cv2.circle(frame, ((bx1 + bx2) // 2, by2), 4, (255, 0, 0), -1)

    y = 30
    if fps is not None:
        cv2.putText(frame, f"FPS: {fps:.0f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        y += 40
    for class_id, count in result.counts.items():
        cv2.putText(frame, f"{names.get(class_id, f'Class {class_id}')}s: {count}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        y += 30
    return frame
