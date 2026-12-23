from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402
from app.core import (  # noqa: E402
    InsufficientHistory,
    StationData,
    actuals_for_day,
    canonical_station,
    day_features,
    features_for_release,
    load_station,
    mape,
)


def synthetic(days: int = 30, holes: dict[int, int] | None = None) -> StationData:
    index = pd.date_range("2023-01-01 00:00", periods=days * 12, freq="2h")
    t = np.arange(len(index))
    raw = np.column_stack([40 + 2 * np.sin(t / 12 * 2 * np.pi), 46 + 2 * np.cos(t / 12 * 2 * np.pi)])
    for start, length in (holes or {}).items():
        raw[start : start + length] = np.nan
    filled = pd.DataFrame(raw).ffill(limit=config.MAX_FILL).to_numpy()
    return StationData("КС-00", index, raw, filled)


def test_features_do_not_depend_on_future_rows():
    sd = synthetic()
    day = pd.Timestamp("2023-01-20")
    x1, b1 = day_features(sd, day)
    changed = synthetic()
    r = changed.position(day - config.STEP)
    changed.filled[r + 1 :] = 999.0  # corrupt everything after the release moment
    x2, b2 = day_features(changed, day)
    assert np.array_equal(x1, x2) and np.array_equal(b1, b2)


def test_baseline_is_same_hour_of_previous_day():
    sd = synthetic()
    day = pd.Timestamp("2023-01-20")
    _, base = day_features(sd, day)
    r = sd.position(day - config.STEP)
    expected = sd.filled[r - 11 : r + 1]  # the 12 points of the previous day
    assert np.array_equal(base, expected)
    assert base.shape == (12, 2)


def test_short_gap_is_carried_over_but_long_gap_refuses_with_reason():
    day = pd.Timestamp("2023-01-20")
    r = synthetic().position(day - config.STEP)
    ok = synthetic(holes={r - 30: config.MAX_FILL})
    day_features(ok, day)  # two missing steps: allowed
    long_gap = synthetic(holes={r - 30: config.MAX_FILL + 1})
    with pytest.raises(InsufficientHistory) as error:
        day_features(long_gap, day)
    assert "пропуск" in str(error.value)


def test_not_enough_history_is_reported():
    with pytest.raises(InsufficientHistory):
        features_for_release(np.ones((10, 2)), pd.Timestamp("2023-01-02 22:00"))


def test_actuals_are_separate_from_features():
    sd = synthetic()
    day = pd.Timestamp("2023-01-20")
    actual = actuals_for_day(sd, day)
    assert actual.shape == (12, 2) and not np.isnan(actual).any()


def test_mape_ignores_non_positive_facts():
    assert mape(np.array([100.0, 0.0, -1.0]), np.array([110.0, 5.0, 5.0])) == pytest.approx(10.0)


def test_station_name_accepts_latin_lookalikes():
    assert canonical_station("KC-15") == canonical_station("кс-15") == "КС-15"


def test_loader_marks_invalid_pressure_and_builds_grid(tmp_path):
    path = tmp_path / "КС-01P_in_out.csv"
    path.write_text(
        "ObjectID;DateTime;P_in;P_out\n"
        "1;2023-01-01 02:00:00;38,9;46,2\n"
        "1;2023-01-01 04:00:00;0;46,4\n"
        "1;2023-01-01 06:00:00;NULL;46,5\n"
        "1;2023-01-01 06:00:00;NULL;46,5\n",
        encoding="utf-8",
    )
    sd = load_station(path)
    assert sd.audit["duplicate_rows"] == 2 and sd.audit["nonpositive_P_in"] == 1
    assert np.isnan(sd.raw[2, 0]) and np.isnan(sd.raw[3, 0])  # invalid values are not restored
    assert sd.raw[1, 0] == 38.9


def test_day_split_borders():
    borders = {"2021-01-09": "train", "2023-10-31": "train", "2023-11-01": "valid", "2023-11-30": "valid", "2023-12-01": "test"}
    assert {d: config.day_split(pd.Timestamp(d)) for d in borders} == borders


def test_every_day_with_full_history_is_available():
    sd = synthetic(days=20)
    for day in pd.date_range(sd.earliest_day(), sd.last_day):
        x, _ = day_features(sd, day)
        assert np.isfinite(x).all()
