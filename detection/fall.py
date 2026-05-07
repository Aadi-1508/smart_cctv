"""
detection/fall.py — Fall detection for elderly care monitoring.

Primary method   — MediaPipe Pose (33 body landmarks).
Fallback method  — Contour aspect-ratio heuristic (used when MediaPipe is absent).

The primary method combines three independent heuristics and fires only when
at least 2 of 3 agree, which keeps false-positive rates low in practice:

  H1 — Aspect ratio: bounding box of all visible landmarks is wider than tall.
  H2 — Hip-shoulder vertical alignment: hips are at (or above) shoulder level.
  H3 — Vertical velocity: hip midpoint drops sharply over the last N frames.

Public API
----------
detect_fall(frame, fg_mask=None)
    -> (fall_detected: bool, confidence: float, annotated_frame: np.ndarray)
"""

from __future__ import annotations

import collections
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.logger import logger

# ---------------------------------------------------------------------------
# Optional import — MediaPipe may not be installed
# ---------------------------------------------------------------------------
_MEDIAPIPE_AVAILABLE = False

try:
    import mediapipe as mp
    _mp_pose = mp.solutions.pose
    _mp_draw = mp.solutions.drawing_utils
    _pose = _mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    _MEDIAPIPE_AVAILABLE = True
    logger.info("Fall detection: MediaPipe Pose loaded — using primary pose-based method.")
except Exception:
    logger.warning(
        "Fall detection: MediaPipe is not installed or failed to initialise. "
        "Falling back to contour aspect-ratio heuristic. "
        "Install with:  pip install mediapipe"
    )

# ---------------------------------------------------------------------------
# Rolling buffer for velocity computation (last N hip-Y positions)
# ---------------------------------------------------------------------------
_HIP_BUFFER_SIZE = 10
_hip_y_buffer: collections.deque[float] = collections.deque(maxlen=_HIP_BUFFER_SIZE)

# Velocity threshold: fraction of frame height dropped per frame window
_VELOCITY_THRESHOLD = 0.05   # 5 % of frame height


# ===========================================================================
# Primary method — MediaPipe Pose
# ===========================================================================

def _pose_fall_detection(frame: np.ndarray):
    """
    Run MediaPipe Pose and apply three heuristics to detect a fall.

    Returns
    -------
    fall_detected : bool
    confidence    : float  (0.0 – 1.0)
    annotated     : np.ndarray  (frame with landmarks drawn)
    """
    import cv2

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = _pose.process(rgb)

    annotated = frame.copy()

    if not results.pose_landmarks:
        # No person visible — cannot decide
        return False, 0.0, annotated

    # Draw landmarks for visual debugging
    _mp_draw.draw_landmarks(
        annotated,
        results.pose_landmarks,
        _mp_pose.POSE_CONNECTIONS,
        _mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
        _mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2),
    )

    lm = results.pose_landmarks.landmark
    PL = _mp_pose.PoseLandmark

    # --- Collect visible landmark coordinates (normalised 0-1) ---
    visible_xs = [l.x for l in lm if l.visibility > 0.3]
    visible_ys = [l.y for l in lm if l.visibility > 0.3]

    if len(visible_ys) < 4:
        return False, 0.0, annotated

    # ---------------------------------------------------------------
    # H1 — Aspect ratio of the landmark bounding box
    # ---------------------------------------------------------------
    bbox_w = max(visible_xs) - min(visible_xs)
    bbox_h = max(visible_ys) - min(visible_ys)
    h1 = (bbox_w > bbox_h) if bbox_h > 0 else False

    # ---------------------------------------------------------------
    # H2 — Hip-to-shoulder vertical alignment
    #       In an upright person, hips (y larger) are BELOW shoulders (y smaller).
    #       After a fall the person is horizontal, so y values converge.
    # ---------------------------------------------------------------
    try:
        left_hip_y  = lm[PL.LEFT_HIP.value].y
        right_hip_y = lm[PL.RIGHT_HIP.value].y
        left_sho_y  = lm[PL.LEFT_SHOULDER.value].y
        right_sho_y = lm[PL.RIGHT_SHOULDER.value].y

        hip_mid_y = (left_hip_y + right_hip_y) / 2
        sho_mid_y = (left_sho_y + right_sho_y) / 2

        # Normal standing: hip_mid_y > sho_mid_y (hips lower on screen).
        # Fallen: gap is small or reversed.
        vertical_gap = hip_mid_y - sho_mid_y          # positive = upright
        h2 = vertical_gap < 0.10                       # hips at or above shoulders
    except Exception:
        hip_mid_y = sum(visible_ys) / len(visible_ys)
        h2 = False

    # ---------------------------------------------------------------
    # H3 — Vertical velocity of hip midpoint
    # ---------------------------------------------------------------
    _hip_y_buffer.append(hip_mid_y)

    h3 = False
    if len(_hip_y_buffer) >= 3:
        # Compare oldest and newest y in the buffer (drop = increasing y in image coords)
        delta = _hip_y_buffer[-1] - _hip_y_buffer[0]
        h3 = delta > _VELOCITY_THRESHOLD

    # ---------------------------------------------------------------
    # Confidence score — count how many heuristics fired
    # ---------------------------------------------------------------
    fired = sum([h1, h2, h3])
    confidence = fired / 3.0

    # Require at least 2 out of 3 to avoid false positives
    fall_detected = fired >= 2

    return fall_detected, confidence, annotated


# ===========================================================================
# Fallback method — Contour aspect-ratio heuristic
# ===========================================================================

def _contour_fall_detection(frame: np.ndarray, fg_mask: np.ndarray):
    """
    Simple fallback: find the largest foreground contour and check whether
    its bounding rectangle is landscape-oriented (wider than tall).

    Returns
    -------
    fall_detected : bool
    confidence    : float  (capped at 0.55 to distinguish from primary method)
    annotated     : np.ndarray
    """
    import cv2

    annotated = frame.copy()

    if fg_mask is None:
        return False, 0.0, annotated

    contours, _ = cv2.findContours(
        fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return False, 0.0, annotated

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 500:
        return False, 0.0, annotated

    x, y, cw, ch = cv2.boundingRect(largest)
    cv2.rectangle(annotated, (x, y), (x + cw, y + ch), (0, 165, 255), 2)

    aspect_ratio = cw / ch if ch > 0 else 0
    fall_detected = aspect_ratio > 1.5
    # Confidence scaled to [0, 0.55] — always below the MediaPipe ceiling
    confidence = min(0.55, aspect_ratio / 3.0) if fall_detected else 0.0

    return fall_detected, confidence, annotated


# ===========================================================================
# Public entry point
# ===========================================================================

def detect_fall(frame: np.ndarray, fg_mask: np.ndarray | None = None):
    """
    Detect whether a person has fallen in the given frame.

    Parameters
    ----------
    frame   : np.ndarray
        BGR image from the camera.
    fg_mask : np.ndarray or None
        Binary foreground mask from motion detection.  Required by the
        fallback contour method; ignored by the primary MediaPipe method.

    Returns
    -------
    fall_detected : bool
    confidence    : float  (0.0 – 1.0)
    annotated     : np.ndarray
        Frame with pose landmarks or bounding rectangles drawn.
    """
    try:
        if _MEDIAPIPE_AVAILABLE:
            return _pose_fall_detection(frame)
        else:
            return _contour_fall_detection(frame, fg_mask)
    except Exception as exc:
        logger.error("Fall detection encountered an unexpected error: %s", exc)
        return False, 0.0, frame
