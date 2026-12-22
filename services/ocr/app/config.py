from __future__ import annotations

import os
from pathlib import Path

SEED = 2026
SAMPLE_SIZE = 300
DEV_SIZE = 120
TEST_SIZE = 180
MIN_TEST_BOTH_READABLE = 120
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 40_000_000
NOT_RECOGNIZED = "не распознано"

# targets of ТЗ 2.3
TARGET_PAIR_ACCURACY = 0.70
TARGET_CER = 0.20
TARGET_P95_SECONDS = 30.0

MODES = ("baseline", "prepared")
# TrOCR row reader (weights in the weights volume, folder LINES_MODEL): free reading, no word lists
# "pipeline": region + rotation + heat/sheet rectangle detectors + TrOCR; "lines": rows and patterns + TrOCR
LINES_MODES = ("pipeline", "lines")
LINES_MODEL = "lines-ann2"
READ_BEAMS = int(os.getenv("READ_BEAMS", "1"))  # beam width of the pipeline reader: 1 = greedy (same accuracy on the test, 2x faster than 3)
LANGUAGES = ["ru", "en"]
# EasyOCR files needed at run time; they are fetched at delivery preparation, never on request
REQUIRED_WEIGHTS = ("craft_mlt_25k.pth", "cyrillic_g2.pth")


def data_dir() -> Path:
    """Read-only volume with the source photographs."""
    return Path(os.getenv("DATA_DIR", "/data"))


def artifacts_dir() -> Path:
    """Writable volume: samples, labels, reports, saved operator records."""
    return Path(os.getenv("ARTIFACTS_DIR", "/artifacts"))


def weights_dir() -> Path:
    """Read-only volume with EasyOCR weights."""
    return Path(os.getenv("WEIGHTS_DIR", "/weights"))


def image_version() -> str:
    return os.getenv("IMAGE_VERSION", "dev")
