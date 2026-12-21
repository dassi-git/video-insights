"""Tests for the object detector integration. The YOLO model is replaced with a fake one,
so the tests need no PyTorch, no weights and no network."""

import numpy as np

import video_insights.detect as detect
import video_insights.image as image_module
from test_image import SAMPLE, image_path  # noqa: F401  # fixture
from test_pipeline import FakeClient
from video_insights.detect import Detection, count_by_name, detect_objects, draw_detections
from video_insights.image import analyze_image, build_image_content

BOTTLES = [Detection("bottle", 0.9, (10, 10, 40, 90)) for _ in range(3)] + [Detection("cup", 0.8, (60, 10, 90, 40))]


class FakeBoxes:
    def __init__(self):
        self.cls = [0, 0, 1]
        self.conf = [0.91, 0.87, 0.55]
        self.xyxy = [[1.2, 2.0, 30.7, 40.0], [35, 2, 60, 40], [70, 5, 90, 25]]


class FakeResult:
    names = {0: "bottle", 1: "cup"}
    boxes = FakeBoxes()


class FakeYOLO:
    def __init__(self):
        self.kwargs = None

    def __call__(self, image, **kwargs):
        self.kwargs = kwargs
        return [FakeResult()]


def test_detect_objects_reads_names_confidence_and_boxes(monkeypatch):
    fake = FakeYOLO()
    monkeypatch.setattr(detect, "_load", lambda weights: fake)
    found = detect_objects(np.zeros((100, 100, 3), np.uint8), min_confidence=0.5)
    assert [d.name for d in found] == ["bottle", "bottle", "cup"]
    assert found[0] == Detection("bottle", 0.91, (1, 2, 30, 40))
    assert fake.kwargs["conf"] == 0.5


def test_count_by_name_most_common_first():
    assert count_by_name(BOTTLES) == {"bottle": 3, "cup": 1}
    assert count_by_name([]) == {}


def test_draw_detections_returns_a_new_image():
    blank = np.zeros((100, 100, 3), np.uint8)
    drawn = draw_detections(blank, BOTTLES)
    assert drawn.shape == blank.shape
    assert drawn.any() and not blank.any()  # boxes drawn on the copy only


def test_counts_are_added_to_the_instructions(image_path):  # noqa: F811
    image = image_module.load_image(image_path)
    without = build_image_content(image, "English")[1]["text"]
    with_counts = build_image_content(image, "English", {"bottle": 3, "cup": 1})[1]["text"]
    assert "detector" not in without
    assert "bottle: 3, cup: 1" in with_counts


def test_analyze_image_with_detector_passes_counts_to_the_model(image_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(image_module, "detect_objects", lambda image: BOTTLES)
    client = FakeClient(SAMPLE)
    report, _, detections = analyze_image(image_path, client=client, use_detector=True)
    assert detections == BOTTLES
    prompt = client.last_request["messages"][0]["content"][1]["text"]
    assert "bottle: 3, cup: 1" in prompt
    assert report == SAMPLE
