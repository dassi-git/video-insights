"""Insights from a single image: load it with OpenCV and ask the vision model for a structured report."""

import base64

import cv2
import numpy as np
import openai
from pydantic import BaseModel, ConfigDict, Field

from .analyze import ask_model
from .detect import Detection, count_by_name, detect_objects
from .frames import resize_to_max, to_jpeg

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ImageObject(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    count: int = Field(description="How many of this object are visible")
    where: str = Field(description="Where in the image, e.g. 'top left', 'center'")


class ImageReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(description="2-3 sentences on what the image shows")
    objects: list[ImageObject]
    text_in_image: list[str] = Field(description="Each distinct readable text, once")
    insights: list[str] = Field(description="Observations worth acting on: state, activity, anything unusual")


INSTRUCTIONS = """Build a report of this image:
- summary: what the image shows overall.
- objects: the main people, objects and places, how many of each, and where they are \
in the image. Describe people only by role or action (e.g. "a person typing"), never by identity.
- text_in_image: each distinct text you can read, once; an empty list if there is none.
- insights: short observations someone could act on. First compare similar things \
with each other (rows, groups, repeated items: count them and check their spacing), \
then report where the pattern breaks: an empty or missing spot, an item out of place, \
something damaged, blocked or unsafe, or anything else unusual. Say where it is.

Report only what is visible. Write all text fields in {language}."""

COUNTS_NOTE = """

An object detector counted these objects exactly: {counts}. For these object types, \
use these numbers in objects and insights instead of counting yourself. \
Count other objects yourself."""


def load_image(path: str, max_side: int = 1536) -> np.ndarray:
    """Read an image as BGR. np.fromfile + imdecode also works with non-English paths on Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Cannot open image: {path}")
    return resize_to_max(image, max_side)


def build_image_content(image: np.ndarray, language: str, counts: dict[str, int] | None = None) -> list[dict]:
    data = base64.standard_b64encode(to_jpeg(image)).decode("utf-8")
    text = INSTRUCTIONS.format(language=language)
    if counts:
        text += COUNTS_NOTE.format(counts=", ".join(f"{name}: {n}" for name, n in counts.items()))
    return [
        # One image, so "high" detail is affordable and lets the model read small text.
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}", "detail": "high"}},
        {"type": "text", "text": text},
    ]


def analyze_image(
    path: str,
    language: str = "Hebrew",
    client: openai.OpenAI | None = None,
    use_detector: bool = False,
) -> tuple[ImageReport, np.ndarray, list[Detection]]:
    """Analyze one image. With use_detector, a local YOLO model counts the objects first
    and the vision model is told to use its counts. Returns the report, the loaded image
    and the detections (empty without the detector)."""
    image = load_image(path)
    detections = detect_objects(image) if use_detector else []
    content = build_image_content(image, language, count_by_name(detections))
    return ask_model(content, ImageReport, client), image, detections
