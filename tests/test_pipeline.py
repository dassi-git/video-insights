"""Tests that run without an API key: a synthetic video with three colored scenes."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from video_insights.analyze import AnalysisRefused, VideoReport, analyze_frames, build_content
from video_insights.frames import extract_frames, read_video_info, select_key_frames

FPS = 10
COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # red, green, blue scenes (BGR), 2 seconds each


@pytest.fixture
def video_path(tmp_path):
    path = str(tmp_path / "scenes.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (160, 120))
    for color in COLORS:
        for _ in range(2 * FPS):
            frame = np.full((120, 160, 3), color, dtype=np.uint8)
            writer.write(frame)
    writer.release()
    return path


def test_video_info(video_path):
    fps, duration = read_video_info(video_path)
    assert fps == pytest.approx(FPS)
    assert duration == pytest.approx(6.0)


def test_samples_one_frame_per_interval(video_path):
    frames = extract_frames(video_path, every_seconds=1.0)
    assert [f.timestamp for f in frames] == pytest.approx([0, 1, 2, 3, 4, 5])


def test_detects_scene_changes(video_path):
    frames = extract_frames(video_path, every_seconds=1.0)
    starts = [f.timestamp for f in frames if f.scene_start]
    assert starts == pytest.approx([0, 2, 4])


def test_key_frames_are_scene_starts_and_ends(video_path):
    key = select_key_frames(extract_frames(video_path, every_seconds=0.5))
    assert [f.timestamp for f in key] == pytest.approx([0, 1.5, 2, 3.5, 4, 5.5])


@pytest.fixture
def light_video_path(tmp_path):
    """Three 3-second scenes; in the middle of the second one a small light flashes at 4.0s."""
    path = str(tmp_path / "light.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (160, 120))
    for second in range(9):
        for _ in range(FPS):
            color = COLORS[second // 3]
            frame = np.full((120, 160, 3), color, dtype=np.uint8)
            if second == 4:
                cv2.circle(frame, (80, 60), 12, (255, 255, 255), -1)  # one-second flash
            writer.write(frame)
    writer.release()
    return path


def test_change_inside_scene_is_measured(light_video_path):
    frames = extract_frames(light_video_path, every_seconds=1.0)
    changes = {f.timestamp: f.change for f in frames if not f.scene_start}
    assert changes[4.0] > 0.005  # the light turns on
    assert changes[1.0] == pytest.approx(0, abs=0.0005)  # nothing happened


def test_change_frames_are_selected(light_video_path):
    key = select_key_frames(extract_frames(light_video_path, every_seconds=1.0))
    times = [f.timestamp for f in key]
    assert 4.0 in times  # the flash, in the middle of the second scene
    assert 1.0 not in times  # a quiet frame is skipped


def test_scene_frames_win_over_changes_when_budget_is_small(light_video_path):
    key = select_key_frames(extract_frames(light_video_path, every_seconds=1.0), max_frames=6)
    # 6 frames fit exactly the start and end of each scene, so the flash is left out.
    assert [f.timestamp for f in key] == pytest.approx([0, 2, 3, 5, 6, 8])


def test_key_frames_capped(video_path):
    frames = extract_frames(video_path, every_seconds=0.5)
    for f in frames:
        f.scene_start = True
    key = select_key_frames(frames, max_frames=4)
    assert len(key) == 4
    assert key[0].timestamp == 0 and key[-1].timestamp == frames[-1].timestamp


def test_bad_file_raises(tmp_path):
    bad = tmp_path / "not_a_video.mp4"
    bad.write_text("hello")
    with pytest.raises(ValueError):
        read_video_info(str(bad))


def test_request_has_timestamp_before_each_image(video_path):
    key = select_key_frames(extract_frames(video_path))
    content = build_content(key, 6.0, "English")
    assert [c["type"] for c in content] == ["text", "image_url"] * 6 + ["text"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[0]["text"] == "Frame at 0.0s (scene start)"
    assert content[2]["text"] == "Frame at 1.0s (inside a scene)"
    assert "in English" in content[-1]["text"]


class FakeClient:
    """Stands in for openai.OpenAI so the test needs no network."""

    def __init__(self, parsed, refusal=None):
        self.last_request = None

        def parse(**kwargs):
            self.last_request = kwargs
            message = SimpleNamespace(parsed=parsed, refusal=refusal)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=parse))


SAMPLE = VideoReport.model_validate(json.loads("""{
  "summary": "Three solid colors in turn.",
  "scenes": [{"start_seconds": 0, "end_seconds": 2, "description": "red"}],
  "objects": [],
  "key_moments": [{"seconds": 2, "what_happens": "red turns green"}],
  "text_on_screen": []
}"""))


def test_analyze_returns_report(video_path):
    client = FakeClient(SAMPLE)
    key = select_key_frames(extract_frames(video_path))
    report = analyze_frames(key, 6.0, client=client)
    assert report.summary.startswith("Three")
    assert client.last_request["response_format"] is VideoReport


def test_analyze_refusal(video_path):
    client = FakeClient(None, refusal="I can't help with that.")
    key = select_key_frames(extract_frames(video_path))
    with pytest.raises(AnalysisRefused):
        analyze_frames(key, 6.0, client=client)


def test_schema_is_strict():
    schema = VideoReport.model_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"summary", "scenes", "objects", "key_moments", "text_on_screen"}
