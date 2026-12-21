"""Frame extraction and scene-change detection with OpenCV.

The video is sampled at a fixed interval and each sampled frame is compared with
the previous one in two ways:
- color histogram: a large difference marks a new scene (the colors changed);
- pixel difference: the share of pixels that changed catches smaller changes
  inside a scene, such as something moving or a light switching on, which keep
  the same colors and so barely move the histogram.
The model gets the first and last frame of each scene plus the frames where
something changed, so it can tell when each change happened.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frame:
    timestamp: float  # seconds from the start of the video
    image: np.ndarray  # BGR image, as OpenCV returns it
    scene_start: bool  # True if this frame starts a new scene
    change: float = 0.0  # share of pixels that changed since the previous sampled frame (0-1)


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


def change_fingerprint(image: np.ndarray, width: int = 320) -> np.ndarray:
    """Small, blurred grayscale copy: blurring hides compression noise, so only real changes count."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = cv2.resize(gray, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def changed_share(a: np.ndarray, b: np.ndarray, pixel_threshold: int = 25) -> float:
    """Share of pixels whose brightness changed by more than `pixel_threshold` (0-255)."""
    return float((cv2.absdiff(a, b) > pixel_threshold).mean())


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
    previous_print = None
    index = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if index % step == 0:
            hist = color_histogram(image)
            fingerprint = change_fingerprint(image)
            is_new_scene = (
                previous_hist is None
                or scene_difference(previous_hist, hist) > scene_threshold
            )
            change = 0.0 if previous_print is None else changed_share(previous_print, fingerprint)
            frames.append(Frame(index / fps, resize_to_max(image, max_side), is_new_scene, change))
            previous_hist, previous_print = hist, fingerprint
        index += 1
    cap.release()
    if not frames:
        raise ValueError("No frames could be read from the video")
    return frames


def select_key_frames(
    frames: list[Frame],
    max_frames: int = 20,
    change_threshold: float = 0.0005,
) -> list[Frame]:
    """Choose the frames to send to the model, in time order.

    1. The first and last frame of every scene (always, thinned evenly if over budget).
    2. Frames inside a scene where more than `change_threshold` of the pixels changed,
       largest changes first, while there is room. The default (0.05%) catches even a
       changing digit on a sign; raise it for videos with a moving camera.
    """
    starts = [i for i, f in enumerate(frames) if f.scene_start]
    if len(starts) < 3:
        # Few scene changes (e.g. one long shot): fall back to evenly spaced frames.
        chosen = list(range(len(frames)))
        if len(chosen) > max_frames:
            positions = np.linspace(0, len(chosen) - 1, max_frames).round().astype(int)
            chosen = [chosen[i] for i in positions]
        return [frames[i] for i in chosen]

    ends = [s - 1 for s in starts[1:]] + [len(frames) - 1]
    base = sorted(set(starts) | set(ends))
    if len(base) > max_frames:
        positions = np.linspace(0, len(base) - 1, max_frames).round().astype(int)
        return [frames[base[i]] for i in positions]

    taken = set(base)
    changes = sorted(
        (i for i, f in enumerate(frames) if i not in taken and f.change >= change_threshold),
        key=lambda i: frames[i].change,
        reverse=True,
    )
    chosen = base + changes[: max_frames - len(base)]
    return [frames[i] for i in sorted(chosen)]


def to_jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buffer.tobytes()
