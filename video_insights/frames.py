"""Frame extraction and scene-change detection with OpenCV.

The video is sampled at a fixed interval. Each sampled frame is compared with
the previous one by color histogram; a large difference marks a new scene.
Only the first and last frame of each scene are sent to the model, which keeps
the request small while still showing what changes inside each scene.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frame:
    timestamp: float  # seconds from the start of the video
    image: np.ndarray  # BGR image, as OpenCV returns it
    scene_start: bool  # True if this frame starts a new scene


def read_video_info(path: str) -> tuple[float, float]:
    """Return (frames per second, duration in seconds)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    if fps <= 0:
        raise ValueError("Video has no frame rate; the file may be damaged")
    return fps, count / fps


def color_histogram(image: np.ndarray) -> np.ndarray:
    """Normalized hue-saturation histogram: a compact color fingerprint of a frame."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def scene_difference(a: np.ndarray, b: np.ndarray) -> float:
    """0 means identical colors, values near 1 mean a different scene."""
    return cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)


def resize_to_max(image: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return image
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def extract_frames(
    path: str,
    every_seconds: float = 1.0,
    scene_threshold: float = 0.4,
    max_side: int = 768,
) -> list[Frame]:
    """Sample one frame every `every_seconds` and mark where scenes change."""
    if every_seconds <= 0:
        raise ValueError("every_seconds must be positive")
    fps, _ = read_video_info(path)
    step = max(1, round(fps * every_seconds))

    cap = cv2.VideoCapture(path)
    frames: list[Frame] = []
    previous_hist = None
    index = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if index % step == 0:
            hist = color_histogram(image)
            is_new_scene = (
                previous_hist is None
                or scene_difference(previous_hist, hist) > scene_threshold
            )
            frames.append(Frame(index / fps, resize_to_max(image, max_side), is_new_scene))
            previous_hist = hist
        index += 1
    cap.release()
    if not frames:
        raise ValueError("No frames could be read from the video")
    return frames


def select_key_frames(frames: list[Frame], max_frames: int = 20) -> list[Frame]:
    """Keep the first and last frame of every scene, so changes inside a scene are visible.

    If there are too many, thin them out evenly.
    """
    starts = [i for i, f in enumerate(frames) if f.scene_start]
    if len(starts) < 3:
        # Few scene changes (e.g. one long shot): fall back to evenly spaced frames.
        key = frames
    else:
        ends = [s - 1 for s in starts[1:]] + [len(frames) - 1]
        indexes = sorted(set(starts) | set(ends))
        key = [frames[i] for i in indexes]
    if len(key) <= max_frames:
        return key
    positions = np.linspace(0, len(key) - 1, max_frames).round().astype(int)
    return [key[i] for i in positions]


def to_jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buffer.tobytes()
