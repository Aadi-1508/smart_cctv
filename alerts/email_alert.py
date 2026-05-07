"""
alerts/email_alert.py — Email alerting with JPEG snapshot attachment.

Features
--------
* Gmail SMTP_SSL sending (port 465).
* Event-type-aware subjects:
    Motion → "Motion Detected — <timestamp>"
    Fall   → "⚠️ FALL DETECTED — IMMEDIATE ATTENTION NEEDED — <timestamp>"
* Per-event-type cooldown so fall alerts and motion alerts have independent timers.
* All SMTP work runs in a daemon thread — the main capture loop is never blocked.
* Graceful error handling: SMTP failures are logged but never crash the process.

Public API
----------
send_alert(frame, event_type="motion")
    event_type: "motion" | "fall"
"""

from __future__ import annotations

import io
import smtplib
import ssl
import threading
import time
from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formatdate

import cv2
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import config
from utils.logger import logger

# ---------------------------------------------------------------------------
# Per-event-type cooldown tracking
# ---------------------------------------------------------------------------
_last_alert_time: dict[str, float] = {
    "motion": 0.0,
    "fall":   0.0,
}

_COOLDOWNS: dict[str, float] = {
    "motion": float(config.ALERT_COOLDOWN_SECONDS),
    "fall":   float(config.FALL_ALERT_COOLDOWN_SECONDS),
}

# Thread-safety lock for the timestamp dict
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_message(frame: np.ndarray, event_type: str, timestamp: str) -> MIMEMultipart:
    """
    Construct a MIME email with the snapshot frame attached as a JPEG.
    """
    if event_type == "fall":
        subject = f"\u26a0\ufe0f FALL DETECTED \u2014 IMMEDIATE ATTENTION NEEDED \u2014 {timestamp}"
        body = (
            f"A potential fall has been detected at {timestamp}.\n\n"
            "Please check on the resident immediately.\n\n"
            "A snapshot from the camera is attached."
        )
    else:
        subject = f"Motion Detected \u2014 {timestamp}"
        body = (
            f"Motion was detected at {timestamp}.\n\n"
            "A snapshot from the camera is attached."
        )

    msg = MIMEMultipart()
    msg["From"] = config.SENDER_EMAIL
    msg["To"] = config.ALERT_EMAIL
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=True)

    msg.attach(MIMEText(body, "plain"))

    # Encode frame as JPEG in-memory
    success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if success:
        img_bytes = buffer.tobytes()
        image_part = MIMEImage(img_bytes, name=f"snapshot_{timestamp}.jpg")
        image_part.add_header(
            "Content-Disposition",
            "attachment",
            filename=f"snapshot_{timestamp}.jpg",
        )
        msg.attach(image_part)
    else:
        logger.warning("Email alert: could not encode snapshot frame as JPEG.")

    return msg


def _send_in_background(frame: np.ndarray, event_type: str) -> None:
    """
    Blocking SMTP send — intended to run inside a daemon thread.
    """
    if not config.SENDER_EMAIL or not config.ALERT_EMAIL or not config.SENDER_PASSWORD:
        logger.warning(
            "Email alert skipped: SENDER_EMAIL, ALERT_EMAIL, or SENDER_PASSWORD "
            "is not set in config.py."
        )
        return

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        msg = _build_message(frame, event_type, timestamp)
        context = ssl.create_default_context()

        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
            server.login(config.SENDER_EMAIL, config.SENDER_PASSWORD)
            server.sendmail(
                config.SENDER_EMAIL,
                config.ALERT_EMAIL,
                msg.as_string(),
            )

        logger.info(
            "Email alert sent  event=%s  to=%s  at=%s",
            event_type.upper(),
            config.ALERT_EMAIL,
            timestamp,
        )

    except smtplib.SMTPAuthenticationError:
        logger.error(
            "Email alert failed: SMTP authentication error. "
            "Check SENDER_EMAIL and SENDER_PASSWORD in config.py. "
            "Make sure you are using a Gmail App Password, not your account password."
        )
    except smtplib.SMTPException as exc:
        logger.error("Email alert failed: SMTP error — %s", exc)
    except OSError as exc:
        logger.error("Email alert failed: network error — %s", exc)
    except Exception as exc:
        logger.error("Email alert failed: unexpected error — %s", exc)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def send_alert(frame: np.ndarray, event_type: str = "motion") -> None:
    """
    Fire an email alert for the given event type if the cooldown has elapsed.

    This function returns immediately; the actual SMTP work is done on a
    background daemon thread so the capture loop is never blocked.

    Parameters
    ----------
    frame      : np.ndarray
        BGR frame to attach as a snapshot.
    event_type : str
        "motion" or "fall".  Defaults to "motion".
    """
    event_type = event_type.lower()
    if event_type not in _COOLDOWNS:
        logger.warning("send_alert: unknown event_type '%s', defaulting to 'motion'.", event_type)
        event_type = "motion"

    now = time.time()
    cooldown = _COOLDOWNS[event_type]

    with _lock:
        elapsed = now - _last_alert_time.get(event_type, 0.0)
        if elapsed < cooldown:
            logger.debug(
                "Email alert suppressed (cooldown): event=%s  remaining=%.1fs",
                event_type,
                cooldown - elapsed,
            )
            return
        _last_alert_time[event_type] = now

    # Snapshot the frame so the thread always has a stable copy
    frame_copy = frame.copy()
    thread = threading.Thread(
        target=_send_in_background,
        args=(frame_copy, event_type),
        daemon=True,
        name=f"email-alert-{event_type}",
    )
    thread.start()
    logger.info("Email alert queued  event=%s", event_type.upper())
