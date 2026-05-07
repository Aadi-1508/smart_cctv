"""
detection/motion.py — Background-subtraction motion detection.

Uses OpenCV's MOG2 background subtractor to produce a foreground mask,
cleans the mask with morphological opening, and analyses connected
components to decide whether significant motion is present.

Public API
----------
detect_motion(frame) -> (motion_detected: bool, clean_mask: np.ndarray, frame: np.ndarray)
"""

import cv2
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import config
from utils.logger import logger

# ---------------------------------------------------------------------------
# Background subtractor — created once, persists across calls
# ---------------------------------------------------------------------------
_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=50,
    detectShadows=True,          # Shadows are labeled 127; we threshold them out
)

# Structuring element for morphological opening (noise removal)
_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def detect_motion(frame: np.ndarray):
    """
    Analyse a single BGR frame for motion.

    Parameters
    ----------
    frame : np.ndarray
        BGR image as returned by cv2.VideoCapture.read().

    Returns
    -------
    motion_detected : bool
        True if at least one foreground blob larger than MIN_BLOB_SIZE exists.
    clean_mask : np.ndarray
        Binary foreground mask after morphological cleaning (0 or 255).
    frame : np.ndarray
        The original frame (pass-through, unchanged).
    """
    # 1. Apply background subtraction
    raw_mask = _subtractor.apply(frame)

    # 2. Threshold: keep only definite foreground (value 255); discard shadows (127)
    _, binary_mask = cv2.threshold(raw_mask, 200, 255, cv2.THRESH_BINARY)

    # 3. Morphological opening — removes small noise specks
    clean_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, _kernel, iterations=2)

    # 4. Connected components analysis
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        clean_mask, connectivity=8
    )

    motion_detected = False

    # Label 0 is the background — start from 1
    for i in range(1, num_labels):
        blob_area = stats[i, cv2.CC_STAT_AREA]
        if blob_area >= config.MIN_BLOB_SIZE:
            motion_detected = True
            break   # One large blob is enough to declare motion

    return motion_detected, clean_mask, frame
