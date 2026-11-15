import numpy as np
import pytest


def track(x, bottom, obj_id=1, class_id=3, width=40, height=60):
    """One tracker row: [x1, y1, x2, y2, id, class] with the box's bottom-centre at (x, bottom)."""
    return np.array([x - width / 2, bottom - height, x + width / 2, bottom, obj_id, class_id], dtype=float)


@pytest.fixture
def make_track():
    return track
