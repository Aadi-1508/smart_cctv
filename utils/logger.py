"""
utils/logger.py — Shared logging configuration for the Smart CCTV system.

Creates a single `logger` instance that writes to both:
  - stdout (console)
  - cctv.log (rotating file next to the project root)

Import and use this logger in every other module:
    from utils.logger import logger
"""

import logging
import os
import sys

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LOG_FILE = "cctv.log"
LOG_FORMAT = "%(asctime)s  %(levelname)-8s  %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ---------------------------------------------------------------------------
# Build the shared logger
# ---------------------------------------------------------------------------
logger = logging.getLogger("smart_cctv")
logger.setLevel(logging.INFO)

# Prevent duplicate handlers when the module is re-imported (e.g. in tests)
if not logger.handlers:
    _formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # Console handler
    _console_handler = logging.StreamHandler(sys.stdout)
    _console_handler.setLevel(logging.INFO)
    _console_handler.setFormatter(_formatter)
    logger.addHandler(_console_handler)

    # File handler — writes to cctv.log in the current working directory
    _file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    _file_handler.setLevel(logging.INFO)
    _file_handler.setFormatter(_formatter)
    logger.addHandler(_file_handler)
