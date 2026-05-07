"""
detection/objects.py — Object detection & classification using YOLOv8.

Uses the ultralytics YOLOv8 model to detect and classify objects in each
frame.  Draws bounding boxes with class labels and confidence scores.
The model weights are downloaded automatically on first run.

Public API
----------
detect_objects(frame) -> (annotated_frame: np.ndarray, labels: list[str])
"""

import cv2
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.logger import logger
import config

# ---------------------------------------------------------------------------
# Optional import — ultralytics package may not be present
# ---------------------------------------------------------------------------
_YOLO_AVAILABLE = False
_model = None

try:
    from ultralytics import YOLO
    _model = YOLO(config.YOLO_MODEL)
    _YOLO_AVAILABLE = True
    logger.info("Object detection: YOLOv8 model '%s' loaded.", config.YOLO_MODEL)
except ImportError:
    logger.warning(
        "Object detection: ultralytics package is not installed. "
        "Object detection will be disabled. "
        "Install with:  pip install ultralytics"
    )
except Exception as exc:
    logger.warning("Object detection: failed to load YOLO model: %s", exc)


# ---------------------------------------------------------------------------
# Colour palette for bounding boxes (one per class, cycled)
# ---------------------------------------------------------------------------
_COLORS = [
    (0, 255, 0),    # green
    (255, 0, 0),    # blue
    (0, 255, 255),  # yellow
    (255, 0, 255),  # magenta
    (0, 165, 255),  # orange
    (255, 255, 0),  # cyan
    (128, 0, 255),  # purple
    (0, 128, 255),  # dark orange
]


def detect_objects(frame: np.ndarray):
    """
    Detect and classify objects in a BGR frame using YOLOv8.

    Parameters
    ----------
    frame : np.ndarray
        BGR image (e.g. from cv2.VideoCapture).

    Returns
    -------
    annotated_frame : np.ndarray
        Frame with bounding boxes and class labels drawn.
        Returns the original frame if YOLO is unavailable or fails.
    labels : list[str]
        Lowercase list of detected object/person labels
        (e.g. ["person", "chair", "table"]).
        Empty list if unavailable or nothing detected.
    """
    if not _YOLO_AVAILABLE or _model is None:
        return frame, []

    try:
        results = _model(frame, conf=config.YOLO_CONFIDENCE, verbose=False)
        annotated = frame.copy()
        labels = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                # Extract detection info
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = _model.names[cls_id]

                labels.append(class_name.lower())

                # Draw bounding box
                color = _COLORS[cls_id % len(_COLORS)]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                # Draw label background + text
                label_text = f"{class_name} {conf:.0%}"
                (tw, th), _ = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
                )
                cv2.rectangle(
                    annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1
                )
                cv2.putText(
                    annotated,
                    label_text,
                    (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        return annotated, labels

    except Exception as exc:
        logger.error("Object detection failed on frame: %s", exc)
        return frame, []
