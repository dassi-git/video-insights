from .analyze import VideoReport, analyze_frames
from .frames import extract_frames, read_video_info, select_key_frames
from .detect import Detection, count_by_name, detect_objects, draw_detections
from .image import IMAGE_EXTENSIONS, ImageReport, analyze_image


def analyze_video(path: str, every_seconds: float = 1.0, max_frames: int = 20, language: str = "Hebrew") -> tuple[VideoReport, list]:
    """Full pipeline: sample frames, pick the key frames, ask the model for a report."""
    _, duration = read_video_info(path)
    frames = extract_frames(path, every_seconds=every_seconds)
    key_frames = select_key_frames(frames, max_frames=max_frames)
    report = analyze_frames(key_frames, duration, language=language)
    return report, key_frames


__all__ = [
    "IMAGE_EXTENSIONS", "Detection", "ImageReport", "VideoReport",
    "analyze_frames", "analyze_image", "analyze_video", "count_by_name", "detect_objects",
    "draw_detections", "extract_frames", "select_key_frames",
]
