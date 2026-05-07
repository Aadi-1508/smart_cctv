# Smart CCTV — Elderly Care Home Monitoring System

A real-time Python-based CCTV monitoring system with motion detection,
pose-based fall detection, object detection, and automated email alerting.

---

## Project Structure

```
smart_cctv/
├── main.py                 ← Entry point
├── config.py               ← All settings (edit this first)
├── requirements.txt
├── detection/
│   ├── motion.py           ← MOG2 background subtraction
│   ├── objects.py          ← YOLOv3 object detection (cvlib)
│   └── fall.py             ← MediaPipe Pose fall detection + contour fallback
├── alerts/
│   └── email_alert.py      ← SMTP email alerts with snapshot attachments
├── utils/
│   └── logger.py           ← Shared logger (file + console)
├── output_clips/           ← Auto-created; holds recorded .mp4 clips
└── cctv.log                ← Auto-created; full system log
```

---

## Requirements

- Python 3.9 or later
- A webcam **or** an IP camera with an RTSP stream
- A Gmail account with an App Password (for email alerts)

---

## Installation

### 1. Clone / download the project

```bash
git clone <repo-url>
cd smart_cctv
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note — TensorFlow / cvlib on Apple Silicon:**
> If you are on an M-series Mac, install `tensorflow-macos` instead of `tensorflow`.
> Object detection can be disabled in `config.py` if TensorFlow installation is
> problematic — the rest of the system will still work.

---

## Configuration

Open `config.py` and adjust the settings for your environment:

| Setting | Description |
|---|---|
| `CAMERA_SOURCE` | `0` = default webcam; or an RTSP URL string for IP cameras |
| `FRAME_WIDTH / FRAME_HEIGHT` | Processing resolution (lower = faster) |
| `FPS` | Frames per second for saved clips |
| `OUTPUT_DIR` | Directory for saved .mp4 clips |
| `MIN_FRAMES_TO_SAVE` | Minimum clip length before saving |
| `MIN_BLOB_SIZE` | Foreground blob size threshold for motion |
| `ENABLE_FALL_DETECTION` | `True` / `False` |
| `FALL_CONFIDENCE_THRESHOLD` | 0.0–1.0 — lower = more sensitive |
| `ENABLE_OBJECT_DETECTION` | `True` / `False` |
| `ALERT_EMAIL` | Recipient email (care-home staff) |
| `SENDER_EMAIL` | Your Gmail address |
| `SENDER_PASSWORD` | Your Gmail App Password (see below) |
| `ALERT_COOLDOWN_SECONDS` | Seconds between motion alert emails |
| `FALL_ALERT_COOLDOWN_SECONDS` | Seconds between fall alert emails (default 10) |

---

## Setting up Gmail App Passwords

Google requires an **App Password** (not your regular password) for
programmatic email sending when 2-Step Verification is enabled.

1. Sign in to your Google Account at https://myaccount.google.com/
2. Navigate to **Security** → **2-Step Verification** (enable it if not already on).
3. Under **2-Step Verification**, scroll to the bottom and click **App passwords**.
4. Select app: **Mail** → device: **Other (custom name)** → type `SmartCCTV` → click **Generate**.
5. Copy the 16-character password shown.
6. Paste it into `config.py` as `SENDER_PASSWORD`.

> Keep `SENDER_PASSWORD` private. Never commit it to version control.
> Consider using an environment variable instead:
> ```python
> import os
> SENDER_PASSWORD = os.environ.get("CCTV_EMAIL_PASSWORD", "")
> ```

---

## Connecting an IP Camera via RTSP

Most IP cameras and NVRs expose an RTSP stream. Set `CAMERA_SOURCE` in
`config.py` to the full RTSP URL, for example:

```python
# Generic format
CAMERA_SOURCE = "rtsp://username:password@192.168.1.100:554/stream1"

# Hikvision (common in care homes)
CAMERA_SOURCE = "rtsp://admin:password@192.168.1.64:554/Streaming/Channels/101"

# Dahua
CAMERA_SOURCE = "rtsp://admin:password@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0"

# Reolink
CAMERA_SOURCE = "rtsp://admin:password@192.168.1.50:554/h264Preview_01_main"
```

Find the correct URL for your camera model by searching:
`<camera brand> RTSP URL format`

---

## Running the System

```bash
cd smart_cctv
python main.py
```

A window titled **"Smart CCTV — [colour | foreground mask]"** will open
showing the live feed on the left and the foreground mask on the right.

| Overlay | Meaning |
|---|---|
| Yellow **MOTION** text | Significant motion detected |
| Red **FALL DETECTED** text | Fall heuristics triggered |
| White labels (top-left) | Objects identified by YOLOv3 |

Press **ESC** to stop cleanly (any buffered clip is saved first).

---

## Feature Toggles

Both optional detectors can be disabled without touching any code other
than `config.py`:

```python
ENABLE_FALL_DETECTION = False      # Disable pose-based fall detection
ENABLE_OBJECT_DETECTION = False    # Disable YOLOv3 object detection
```

This is useful on low-power hardware where running all three pipelines
simultaneously may be too slow.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Camera not opening | Check `CAMERA_SOURCE`; ensure no other app holds the camera |
| `ModuleNotFoundError: mediapipe` | `pip install mediapipe` — fall detection falls back to contour method automatically |
| `ModuleNotFoundError: cvlib` | `pip install cvlib tensorflow` — object detection auto-disables |
| Email not sending | Verify `SENDER_EMAIL`, `SENDER_PASSWORD` (App Password), and `ALERT_EMAIL` |
| SMTP auth error | Re-generate App Password; check that 2FA is enabled on the Google account |
| High CPU usage | Lower `FRAME_WIDTH`/`FRAME_HEIGHT`; set `ENABLE_OBJECT_DETECTION = False` |
| Too many false fall alerts | Increase `FALL_CONFIDENCE_THRESHOLD` (e.g. 0.75) |

---

## License

MIT — free for personal and commercial use.
