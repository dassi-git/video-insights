"""Exact object counts with a local YOLO detector, to complement the vision model.

The vision model understands the scene but its counts are not always exact. A detector
finds each object separately, so its counts are reliable for the object types it was
trained on (the 80 COCO classes: bottle, cup, chair, car, ...). The counts are passed
to the vision model, which uses them instead of counting by itself.
"""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_WEIGHTS = "yolo11n.pt"  # pretrained on COCO; downloaded on first use (~5.6 MB)


@dataclass
class Detection:
    name: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


_models: dict = {}


def _load(weights: str):
    # Imported here so the rest of the package (and the tests) work without PyTorch installed.
    from ultralytics import YOLO

    if weights not in _models:
        _models[weights] = YOLO(weights)
    return _models[weights]


def detect_objects(image: np.ndarray, weights: str = DEFAULT_WEIGHTS, min_confidence: float = 0.4) -> list[Detection]:
    """Run the detector on a BGR image and return the objects it is confident about."""
    result = _load(weights)(image, conf=min_confidence, verbose=False)[0]
    return [
        Detection(
            name=result.names[int(cls)],
            confidence=round(float(conf), 2),
            box=tuple(int(v) for v in xyxy),
        )
        for cls, conf, xyxy in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy)
    ]


def count_by_name(detections: list[Detection]) -> dict[str, int]:
    """{'bottle': 7, 'cup': 5}, most common first."""
    return dict(Counter(d.name for d in detections).most_common())


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """A copy of the image with a labeled box around each detected object."""
    out = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 500))
    for d in detections:
        x1, y1, x2, y2 = d.box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), thickness)
        label = f"{d.name} {d.confidence:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - h - 6)), (x1 + w + 4, y1), (0, 200, 0), -1)
        cv2.putText(out, label, (x1 + 2, max(h, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return out
