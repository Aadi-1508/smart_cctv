"""
config.py — Central configuration for the Smart CCTV system.

All runtime settings live here. Change values in this file only;
no other module contains hard-coded paths or tuning parameters.
"""

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
# Integer → local webcam index (0 = default).
# String  → RTSP URL for IP cameras, e.g. "rtsp://user:pass@192.168.1.10:554/stream"
CAMERA_SOURCE = 0

# Output frame dimensions (pixels)
FRAME_WIDTH = 600
FRAME_HEIGHT = 400

# Target capture frame-rate (used when writing saved clips)
FPS = 15

# Warm-up frames read before monitoring begins.
# Allows the camera auto-exposure to settle and primes the MOG2
# background model so the first real frame is not treated as motion.
WARMUP_FRAMES = 60   # ~4 s at 15 fps

# ---------------------------------------------------------------------------
# Clip recording
# ---------------------------------------------------------------------------
OUTPUT_DIR = "output_clips"        # Directory for saved .mp4 clips
FRAMES_DIR = "output_frames"       # Directory for per-session JPEG frames
MIN_FRAMES_TO_SAVE = 5             # Minimum frames before a clip is considered valid (informational)

# ---------------------------------------------------------------------------
# Motion detection
# ---------------------------------------------------------------------------
MIN_BLOB_SIZE = 1000               # Ignore foreground blobs smaller than this (px²)

# ---------------------------------------------------------------------------
# Fall detection
# ---------------------------------------------------------------------------
ENABLE_FALL_DETECTION = True
FALL_CONFIDENCE_THRESHOLD = 0.6   # Minimum confidence score to trigger a fall alert

# ---------------------------------------------------------------------------
# Object detection (YOLOv8)
# ---------------------------------------------------------------------------
ENABLE_OBJECT_DETECTION = True    # Toggle YOLOv8 object detection
OBJECT_DETECTION_INTERVAL = 5    # Run object detection every N motion frames
YOLO_MODEL = "yolov8n.pt"        # Model variant: yolov8n/s/m/l/x (.pt auto-downloads)
YOLO_CONFIDENCE = 0.45           # Minimum confidence threshold for detections

# ---------------------------------------------------------------------------
# Email alerts
# ---------------------------------------------------------------------------
ALERT_EMAIL = "khandelwalk574@gmail.com"                  # Recipient address (care-home staff)
SENDER_EMAIL = "jainkrtin28@gmail.com"                 # Gmail sender address
SENDER_PASSWORD = "rmag tkga fwqq jahm"              # Gmail App Password (NOT your normal password)

# Per-event-type cooldowns (seconds) — independent timers
ALERT_COOLDOWN_SECONDS = 60       # Motion alerts
FALL_ALERT_COOLDOWN_SECONDS = 10  # Fall alerts (critical — shorter cooldown)
