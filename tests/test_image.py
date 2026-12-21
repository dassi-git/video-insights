"""Tests for single-image analysis. The API call is replaced with a fake client."""

import cv2
import numpy as np
import pytest

from test_pipeline import FakeClient
from video_insights.analyze import AnalysisRefused
from video_insights.image import ImageReport, analyze_image, build_image_content, load_image

SAMPLE = ImageReport(
    summary="A red square on a white background.",
    objects=[{"name": "red square", "count": 1, "where": "center"}],
    text_in_image=["OPEN"],
    insights=["The sign says the place is open."],
)


@pytest.fixture
def image_path(tmp_path):
    # A folder with a Hebrew name: cv2.imread fails on such paths on Windows.
    folder = tmp_path / "תמונות"
    folder.mkdir()
    image = np.full((2000, 1000, 3), 255, np.uint8)
    cv2.rectangle(image, (300, 800), (700, 1200), (0, 0, 255), -1)
    path = folder / "square.png"
    ok, data = cv2.imencode(".png", image)
    data.tofile(str(path))
    return str(path)


def test_load_image_works_with_hebrew_path_and_resizes(image_path):
    image = load_image(image_path)
    assert image.shape == (1536, 768, 3)


def test_bad_image_raises(tmp_path):
    bad = tmp_path / "not_an_image.jpg"
    bad.write_text("hello")
    with pytest.raises(ValueError):
        load_image(str(bad))
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ValueError):
        load_image(str(empty))


def test_image_request_has_one_image_then_instructions(image_path):
    content = build_image_content(load_image(image_path), "English")
    assert [c["type"] for c in content] == ["image_url", "text"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[0]["image_url"]["detail"] == "high"
    assert "in English" in content[1]["text"]


def test_analyze_image_returns_report(image_path):
    client = FakeClient(SAMPLE)
    report, image, detections = analyze_image(image_path, client=client)
    assert report.text_in_image == ["OPEN"]
    assert client.last_request["response_format"] is ImageReport
    assert image.shape[0] == 1536
    assert detections == []  # the detector is off by default


def test_analyze_image_refusal(image_path):
    with pytest.raises(AnalysisRefused):
        analyze_image(image_path, client=FakeClient(None, refusal="no"))


def test_image_schema_is_strict():
    schema = ImageReport.model_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"summary", "objects", "text_in_image", "insights"}
