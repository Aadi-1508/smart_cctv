"""
main.py — Entry point for the Smart CCTV elderly care monitoring system.

Pipeline (per frame)
--------------------
1. Capture and resize frame.
2. Run motion detection.
3. If motion:
   a. On rising edge: open a VideoWriter for the clip + create a frame directory.
   b. Write the frame immediately to the clip (streaming — not buffered).
   c. Save the raw frame as a JPEG to the per-session frames directory.
   d. Run object detection every N motion frames.
   e. Run fall detection only when a person is visible (guards false positives).
   f. Send motion/fall email alerts with appropriate cooldowns.
4. If no motion and we were previously recording: finalise and close the clip.
5. Compose and display a side-by-side view (colour | foreground mask).
6. ESC exits cleanly.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

import config
from utils.logger import logger
from detection.motion import detect_motion
from alerts.email_alert import send_alert

if config.ENABLE_FALL_DETECTION:
    from detection.fall import detect_fall
if config.ENABLE_OBJECT_DETECTION:
    from detection.objects import detect_objects

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _open_camera(source, retries: int = 3, wait_secs: int = 5) -> cv2.VideoCapture:
    """Attempt to open the camera, retrying up to `retries` times."""
    for attempt in range(1, retries + 1):
        backend = cv2.CAP_DSHOW if isinstance(source, int) else cv2.CAP_ANY
        cap = cv2.VideoCapture(source, backend)
        if cap.isOpened():
            logger.info("Camera opened: source=%s  attempt=%d", source, attempt)
            return cap
        logger.warning(
            "Camera not available (attempt %d/%d). Retrying in %ds …",
            attempt, retries, wait_secs,
        )
        cap.release()
        time.sleep(wait_secs)

    raise RuntimeError(
        f"Failed to open camera after {retries} attempts. "
        f"Check CAMERA_SOURCE in config.py (current value: {source!r})."
    )


def _open_writer(clip_id: int) -> tuple[cv2.VideoWriter, str, str]:
    """
    Create output directories, open a VideoWriter for the new motion session,
    and return (writer, clip_path, frames_dir).
    """
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.FRAMES_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clip_path = os.path.join(config.OUTPUT_DIR, f"clip_{clip_id:04d}_{timestamp}.mp4")
    frames_dir = os.path.join(config.FRAMES_DIR, f"session_{clip_id:04d}_{timestamp}")
    os.makedirs(frames_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        clip_path, fourcc, config.FPS, (config.FRAME_WIDTH, config.FRAME_HEIGHT)
    )
    logger.info("Motion session %d started  clip=%s  frames=%s", clip_id, clip_path, frames_dir)
    return writer, clip_path, frames_dir


def _overlay_text(
    frame: np.ndarray,
    text: str,
    position: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.9,
    thickness: int = 2,
) -> None:
    """Draw text with a dark shadow for legibility on any background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = position
    cv2.putText(frame, text, (x + 1, y + 1), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    """Start the Smart CCTV monitoring system and run until ESC is pressed."""

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.FRAMES_DIR, exist_ok=True)
    logger.info("Smart CCTV system starting …")
    logger.info(
        "Config: fall_detection=%s  object_detection=%s  camera=%s",
        config.ENABLE_FALL_DETECTION,
        config.ENABLE_OBJECT_DETECTION,
        config.CAMERA_SOURCE,
    )

    cap = _open_camera(config.CAMERA_SOURCE)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    in_motion: bool = False
    video_writer: cv2.VideoWriter | None = None
    frames_dir: str | None = None
    frame_counter: int = 0          # frames saved in current session
    clip_id: int = 0
    object_frame_counter: int = 0
    last_labels: list[str] = []

    # ------------------------------------------------------------------
    # Warm-up: let the camera auto-exposure stabilise and prime MOG2
    # so the very first real frame is not treated as full-frame motion.
    # ------------------------------------------------------------------
    logger.info("Warming up camera and background model …")
    for _ in range(config.WARMUP_FRAMES):
        ret, raw = cap.read()
        if ret:
            f = cv2.resize(raw, (config.FRAME_WIDTH, config.FRAME_HEIGHT),
                           interpolation=cv2.INTER_AREA)
            detect_motion(f)   # feed frames to MOG2 without acting on results

    logger.info("Monitoring started. Press ESC in the display window to stop.")

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            logger.warning("Frame read failed — skipping.")
            time.sleep(0.05)
            continue

        try:
            frame = cv2.resize(
                raw_frame,
                (config.FRAME_WIDTH, config.FRAME_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )

            motion_detected, fg_mask, _ = detect_motion(frame)

            fall_this_frame = False
            fall_confidence = 0.0
            display_frame = frame.copy()

            # ----------------------------------------------------------------
            # Motion branch
            # ----------------------------------------------------------------
            if motion_detected:

                # --- Rising edge: open writer + frame directory ---------------
                if not in_motion:
                    video_writer, _, frames_dir = _open_writer(clip_id)
                    frame_counter = 0
                    send_alert(frame, event_type="motion")

                in_motion = True

                # --- Stream frame to clip immediately -------------------------
                if video_writer:
                    video_writer.write(frame)

                # --- Save individual frame to disk ----------------------------
                if frames_dir:
                    frame_path = os.path.join(frames_dir, f"frame_{frame_counter:06d}.jpg")
                    cv2.imwrite(frame_path, frame)
                    frame_counter += 1

                # --- Object detection (every N motion frames) -----------------
                if config.ENABLE_OBJECT_DETECTION:
                    object_frame_counter += 1
                    if object_frame_counter % config.OBJECT_DETECTION_INTERVAL == 0:
                        display_frame, last_labels = detect_objects(display_frame)
                        if last_labels:
                            logger.info("Objects detected: %s", ", ".join(last_labels))

                # --- Fall detection (only when a person is visible) -----------
                # Guard prevents false positives on non-human motion.
                # If object detection is disabled we allow fall detection to run
                # unconditionally (MediaPipe itself requires a visible pose).
                person_visible = (
                    not config.ENABLE_OBJECT_DETECTION
                ) or ("person" in last_labels)

                if config.ENABLE_FALL_DETECTION and person_visible:
                    fall_this_frame, fall_confidence, display_frame = detect_fall(
                        frame, fg_mask
                    )
                    if fall_this_frame and fall_confidence >= config.FALL_CONFIDENCE_THRESHOLD:
                        logger.warning("FALL DETECTED  confidence=%.2f", fall_confidence)
                        send_alert(frame, event_type="fall")

            # ----------------------------------------------------------------
            # No-motion branch — finalise clip if we were recording
            # ----------------------------------------------------------------
            else:
                if in_motion:
                    if video_writer:
                        video_writer.release()
                        video_writer = None
                    logger.info(
                        "Motion session %d ended  frames_saved=%d", clip_id, frame_counter
                    )
                    clip_id += 1
                    frames_dir = None
                    frame_counter = 0
                    last_labels.clear()

                in_motion = False
                object_frame_counter = 0

            # ----------------------------------------------------------------
            # Compose display
            # ----------------------------------------------------------------
            if motion_detected:
                _overlay_text(display_frame, "MOTION", (10, 30), (0, 255, 255))

            if fall_this_frame and fall_confidence >= config.FALL_CONFIDENCE_THRESHOLD:
                _overlay_text(
                    display_frame,
                    f"FALL DETECTED ({fall_confidence:.0%})",
                    (10, 65),
                    (0, 0, 255),
                )

            # Object labels are already drawn by detect_objects onto display_frame;
            # overlay any labels from the last detection pass that weren't just drawn.
            mask_bgr = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
            combined = np.hstack([display_frame, mask_bgr])
            cv2.imshow("Smart CCTV — [colour | foreground mask]", combined)

            if cv2.waitKey(1) & 0xFF == 27:
                logger.info("ESC pressed — shutting down …")
                break

        except Exception as exc:
            logger.error("Unhandled error on frame — continuing: %s", exc, exc_info=True)
            continue

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    if video_writer:
        video_writer.release()
        logger.info("Final clip closed  frames_saved=%d", frame_counter)

    cap.release()
    cv2.destroyAllWindows()
    logger.info("System stopped cleanly.")


if __name__ == "__main__":
    main()
