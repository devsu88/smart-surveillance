"""SORT tracker behaviour on synthetic boxes."""

import numpy as np

from smart_surveillance.tracking import SortTracker


def det(x, y, class_id=3, w=40, h=60, score=0.9):
    return [x, y, x + w, y + h, score, class_id]


def run(tracker, frames):
    return [tracker.update(np.array(f, dtype=float).reshape(-1, 6)) for f in frames]


def test_a_moving_object_keeps_the_same_id():
    t = SortTracker(max_age=5, min_hits=3)
    out = run(t, [[det(100 + 5 * i, 100)] for i in range(12)])
    ids = {int(r[0][4]) for r in out if len(r)}
    assert len(ids) == 1


def test_ids_start_at_one_for_every_tracker():
    first = run(SortTracker(), [[det(100, 100)]])[0]
    second = run(SortTracker(), [[det(100, 100)]])[0]
    assert int(first[0][4]) == int(second[0][4]) == 1


def test_two_separate_objects_get_different_ids():
    t = SortTracker(min_hits=1)
    out = run(t, [[det(50 + 3 * i, 100), det(400 + 3 * i, 200)] for i in range(6)])
    assert len({int(r[4]) for r in out[-1]}) == 2


def test_the_class_id_is_kept():
    t = SortTracker()
    result = run(t, [[det(100, 100, class_id=1)]])[0]
    assert int(result[0][5]) == 1


def test_a_new_object_is_reported_only_after_min_hits_confirmations():
    # SORT does not count the frame that creates a track as a hit, so with min_hits=3 the
    # newcomer shows up on its fourth frame.
    t = SortTracker(max_age=5, min_hits=3)
    run(t, [[det(100, 100)] for _ in range(6)])  # the start-up grace period is over
    appeared = [len(t.update(np.array([det(100, 100), det(400, 200)], dtype=float))) for _ in range(4)]
    assert appeared == [1, 1, 1, 2]


def test_an_object_that_disappears_is_dropped_after_max_age_frames():
    t = SortTracker(max_age=3, min_hits=1)
    run(t, [[det(100, 100)] for _ in range(4)])
    run(t, [[] for _ in range(5)])
    assert t.trackers == []


def test_a_short_gap_does_not_change_the_id():
    t = SortTracker(max_age=5, min_hits=1)
    before = run(t, [[det(100 + 2 * i, 100)] for i in range(5)])[-1]
    run(t, [[], []])
    after = run(t, [[det(116, 100)]])[-1]
    assert int(before[0][4]) == int(after[0][4])


def test_no_detections_gives_an_empty_result():
    assert SortTracker().update(np.empty((0, 6))).shape == (0, 6)
