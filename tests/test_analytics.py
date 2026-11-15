"""Line-crossing geometry and counting rules. The counting line is horizontal at y=250 unless stated."""

import json

import pytest

from smart_surveillance.analytics import BackgroundExporter, LineCrossingAnalytics
from tests.conftest import track

LINE = (0, 250, 640, 250)


def walk(analytics, positions, obj_id=1, class_id=3, start=0.0, step=1 / 30):
    """Feed one object's successive bottom-centre positions; returns the counts after the last one."""
    counts = {}
    for i, (x, y) in enumerate(positions):
        counts = analytics.process([track(x, y, obj_id, class_id)], timestamp=start + i * step)
    return counts


def test_an_object_crossing_the_line_is_counted_once():
    a = LineCrossingAnalytics(LINE)
    assert walk(a, [(300, 200), (300, 230), (300, 270), (300, 300)]) == {3: 1}


def test_an_object_that_stays_on_one_side_is_not_counted():
    a = LineCrossingAnalytics(LINE)
    assert walk(a, [(300, 100), (300, 150), (300, 200)]) == {}


def test_crossing_back_and_forth_counts_the_object_only_once():
    a = LineCrossingAnalytics(LINE)
    assert walk(a, [(300, 200), (300, 300), (300, 200), (300, 300)]) == {3: 1}


def test_crossing_the_infinite_line_outside_the_segment_is_ignored():
    a = LineCrossingAnalytics((200, 250, 400, 250))
    assert walk(a, [(50, 200), (50, 300)]) == {}
    assert walk(a, [(300, 200), (300, 300)], obj_id=2) == {3: 1}


def test_an_object_sitting_exactly_on_the_line_does_not_hide_the_crossing():
    a = LineCrossingAnalytics(LINE)
    assert walk(a, [(300, 200), (300, 250), (300, 300)]) == {3: 1}


def test_a_diagonal_line_counts_crossings_from_either_side():
    a = LineCrossingAnalytics((0, 0, 400, 400))
    assert walk(a, [(300, 100), (100, 300)]) == {3: 1}


def test_counts_are_kept_per_class():
    a = LineCrossingAnalytics(LINE)
    a.process([track(100, 200, 1, 3), track(400, 200, 2, 1)], timestamp=0)
    counts = a.process([track(100, 300, 1, 3), track(400, 300, 2, 1)], timestamp=0.1)
    assert counts == {3: 1, 1: 1}


# --- anti-flicker: a tracker ID switch must not count the same object twice ---

def cross(a, obj_id, x, t, class_id=3):
    walk(a, [(x, 200), (x, 300)], obj_id=obj_id, class_id=class_id, start=t, step=0.05)


def test_a_second_crossing_just_after_and_nearby_is_treated_as_an_id_switch():
    a = LineCrossingAnalytics(LINE)
    cross(a, 1, 300, 0.0)
    cross(a, 2, 330, 1.0)
    assert a.class_counts == {3: 1}


@pytest.mark.parametrize(
    "second_id_x, second_t, class_id",
    [(330, 4.0, 3), (600, 1.0, 3), (330, 1.0, 1)],
    ids=["later than the window", "far away", "different class"],
)
def test_crossings_outside_the_flicker_rule_are_counted(second_id_x, second_t, class_id):
    a = LineCrossingAnalytics(LINE)
    cross(a, 1, 300, 0.0)
    cross(a, 2, second_id_x, second_t, class_id)
    assert sum(a.class_counts.values()) == 2


def test_the_flicker_window_uses_video_time_not_wall_clock_time():
    # Both crossings are processed within milliseconds of real time but are 10 s apart in the video.
    a = LineCrossingAnalytics(LINE)
    cross(a, 1, 300, 0.0)
    cross(a, 2, 310, 10.0)
    assert a.class_counts == {3: 2}


# --- memory of past positions ---

def test_an_object_missing_for_a_few_frames_still_counts_when_it_reappears():
    a = LineCrossingAnalytics(LINE)
    a.process([track(300, 200)], timestamp=0)
    for i in range(5):
        a.process([], timestamp=0.1 * (i + 1))
    assert a.process([track(300, 300)], timestamp=1.0) == {3: 1}


def test_an_object_missing_for_too_long_is_forgotten():
    a = LineCrossingAnalytics(LINE, forget_after=10)
    a.process([track(300, 200)], timestamp=0)
    for i in range(11):
        a.process([], timestamp=0.1 * (i + 1))
    assert a.process([track(300, 300)], timestamp=2.0) == {}
    assert len(a._state) == 1


def test_rows_without_an_id_are_ignored():
    a = LineCrossingAnalytics(LINE)
    assert a.process([[1, 2, 3, 4]], timestamp=0) == {}


# --- event export ---

def test_each_counted_crossing_is_exported_with_direction_and_video_time(tmp_path):
    out = tmp_path / "events" / "crossings.jsonl"
    exporter = BackgroundExporter(str(out))
    a = LineCrossingAnalytics(LINE, exporter=exporter)
    walk(a, [(300, 200), (300, 300)], obj_id=7, start=2.0, step=0.5)
    walk(a, [(500, 300), (500, 200)], obj_id=8, start=9.0, step=0.5)
    exporter.close()

    events = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(e["object_id"], e["direction"], e["video_time"]) for e in events] == [(7, "down", 2.5), (8, "up", 9.5)]


def test_flicker_crossings_are_not_exported(tmp_path):
    out = tmp_path / "crossings.jsonl"
    exporter = BackgroundExporter(str(out))
    a = LineCrossingAnalytics(LINE, exporter=exporter)
    cross(a, 1, 300, 0.0)
    cross(a, 2, 310, 0.5)
    exporter.close()
    assert len(out.read_text().splitlines()) == 1


def test_from_config_reads_the_line():
    a = LineCrossingAnalytics.from_config({"analytics": {"line_crossing": {"x1": 1, "y1": 2, "x2": 3, "y2": 4}}})
    assert (a.x1, a.y1, a.x2, a.y2) == (1, 2, 3, 4)


def test_vertical_lines_report_horizontal_directions():
    a = LineCrossingAnalytics((300, 0, 300, 360))
    assert a._direction((200, 100), (400, 100)) == "right"
    assert a._direction((400, 100), (200, 100)) == "left"
