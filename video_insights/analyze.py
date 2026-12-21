"""Send key frames to an OpenAI vision model and get back a structured report (validated JSON)."""

import base64
import os

import openai
from pydantic import BaseModel, ConfigDict, Field

from .frames import Frame, to_jpeg

# Any OpenAI model that accepts images and supports structured outputs.
DEFAULT_MODEL = "gpt-4o"


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_seconds: float
    end_seconds: float
    description: str


class DetectedObject(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    first_seen_seconds: float


class KeyMoment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seconds: float
    what_happens: str


class VideoReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(description="2-4 sentences on what the video shows")
    scenes: list[Scene]
    objects: list[DetectedObject]
    key_moments: list[KeyMoment]
    text_on_screen: list[str] = Field(description="Readable text that appears in the frames")


INSTRUCTIONS = """You are given frames sampled from one video, in order. Each frame is \
preceded by its timestamp and why it was picked: the start or end of a scene, or a \
change inside a scene. Compare consecutive frames to tell what moved or changed.

Build a report of the video:
- summary: what the video shows overall.
- scenes: consecutive stretches that look alike; a scene ends where the next starts \
(the last one ends at {duration:.1f}s).
- objects: the main people, objects and places, with the first time each is seen. \
Describe people only by role or action (e.g. "a person typing"), never by identity.
- key_moments: changes worth noting, including changes inside a scene \
(something moving, a light or number changing). Use the time of the first frame \
where the change is visible.
- text_on_screen: text you can read in the frames; an empty list if there is none.

Report only what is visible in the frames. Write all text fields in {language}."""


class AnalysisRefused(Exception):
    pass


def frame_label(frame: Frame) -> str:
    reason = "scene start" if frame.scene_start else "inside a scene"
    return f"Frame at {frame.timestamp:.1f}s ({reason})"


def build_content(frames: list[Frame], duration: float, language: str) -> list[dict]:
    content: list[dict] = []
    for frame in frames:
        data = base64.standard_b64encode(to_jpeg(frame.image)).decode("utf-8")
        content.append({"type": "text", "text": frame_label(frame)})
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{data}", "detail": "low"},
        })
    content.append({"type": "text", "text": INSTRUCTIONS.format(duration=duration, language=language)})
    return content


def ask_model(content: list[dict], schema: type[BaseModel], client: openai.OpenAI | None = None):
    """Send one request with images and get back an instance of `schema` (structured outputs)."""
    client = client or openai.OpenAI()  # reads OPENAI_API_KEY from the environment
    try:
        completion = client.chat.completions.parse(
            model=os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL,
            max_completion_tokens=8000,
            messages=[{"role": "user", "content": content}],
            response_format=schema,
        )
    except openai.LengthFinishReasonError:
        raise RuntimeError("The report was cut off; try a smaller input")
    message = completion.choices[0].message
    if message.refusal:
        raise AnalysisRefused(f"The model declined to analyze this: {message.refusal}")
    return message.parsed


def analyze_frames(
    frames: list[Frame],
    duration: float,
    language: str = "Hebrew",
    client: openai.OpenAI | None = None,
) -> VideoReport:
    return ask_model(build_content(frames, duration, language), VideoReport, client)
