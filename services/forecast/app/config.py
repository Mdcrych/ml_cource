from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

SEED = 2026
TARGETS = ("P_in", "P_out")
STEP = pd.Timedelta(hours=2)
STEPS_PER_DAY = 12  # 00:00 ... 22:00 of the target day
HISTORY_STEPS = 7 * STEPS_PER_DAY  # seven days of history before the release moment
MAX_FILL = 2  # last known value may be carried over at most two consecutive steps

TRAIN_LAST_DAY = pd.Timestamp("2023-10-31")  # training: target dates up to and including
VALID_DAYS = (pd.Timestamp("2023-11-01"), pd.Timestamp("2023-11-30"))  # setting selection
TEST_DAYS = (pd.Timestamp("2023-12-01"), pd.Timestamp("2023-12-31"))  # closed final test

MAPE_LIMIT = 5.0
MIN_COVERAGE = 0.95
EXPECTED_POINTS_DECEMBER = 31 * STEPS_PER_DAY  # 372


def day_split(day: pd.Timestamp) -> str:
    """Which part of the experiment a target day belongs to: train, valid or test."""
    if day <= TRAIN_LAST_DAY:
        return "train"
    return "valid" if day <= VALID_DAYS[1] else "test"


def data_dir() -> Path:
    """Read-only volume with the station CSV files."""
    return Path(os.getenv("DATA_DIR", "/data"))


def artifacts_dir() -> Path:
    """Writable volume: audit, models, reports, saved forecasts."""
    return Path(os.getenv("ARTIFACTS_DIR", "/artifacts"))


def image_version() -> str:
    return os.getenv("IMAGE_VERSION", "dev")
