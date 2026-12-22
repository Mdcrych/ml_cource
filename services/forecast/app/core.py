"""Data loading/audit, leakage-safe features and the forecasting function."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

FILE_RE = re.compile(r"^(КС-\d+)P_in_out\.csv$")
_LATIN_TO_CYR = str.maketrans("KCkc", "КСКС")


class ForecastError(Exception):
    """User-facing problem: unknown station, bad file, not enough history..."""

    status = 400


class UnknownStation(ForecastError):
    status = 404


class InsufficientHistory(ForecastError):
    status = 422


class ModelMissing(ForecastError):
    status = 503


def canonical_station(name: str) -> str:
    return str(name).strip().translate(_LATIN_TO_CYR).upper()


@dataclass
class StationData:
    station: str
    index: pd.DatetimeIndex  # complete two-hour grid
    raw: np.ndarray  # (n, 2) measured P_in, P_out; NaN where missing/invalid
    filled: np.ndarray  # raw with the last value carried over <= MAX_FILL steps (causal)
    audit: dict = field(default_factory=dict)

    @property
    def first_day(self) -> pd.Timestamp:
        return self.index[0].normalize()

    @property
    def last_day(self) -> pd.Timestamp:
        return self.index[-1].normalize()

    def position(self, ts: pd.Timestamp) -> int:
        offset = (ts - self.index[0]) / config.STEP
        if offset < 0 or offset != int(offset) or int(offset) >= len(self.index):
            raise InsufficientHistory(f"Момент {ts} вне сетки данных станции {self.station}")
        return int(offset)

    def earliest_day(self) -> pd.Timestamp:
        """First target day with a full seven-day history in the file."""
        return (self.index[0] + config.HISTORY_STEPS * config.STEP).normalize() + pd.Timedelta(days=1)


def load_station(path: Path) -> StationData:
    match = FILE_RE.match(path.name)
    if not match:
        raise ForecastError(f"Неожиданное имя файла: {path.name}")
    try:
        frame = pd.read_csv(
            path, sep=";", decimal=",", na_values=["NULL"],
            usecols=["DateTime", *config.TARGETS], encoding="utf-8-sig",
        )  # fmt: skip
        frame["DateTime"] = pd.to_datetime(frame["DateTime"])
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
        raise ForecastError(f"Не удалось прочитать файл {path.name}: {error}") from error

    audit: dict = {"source_rows": len(frame)}
    frame = frame.sort_values("DateTime", kind="stable")
    audit["was_sorted"] = bool(frame["DateTime"].is_monotonic_increasing and True)

    dup = frame["DateTime"].duplicated(keep=False)
    audit["duplicate_rows"] = int(dup.sum())
    log: list[str] = []
    if dup.any():
        merged = []
        for ts, part in frame[dup].groupby("DateTime"):
            if len(part.drop_duplicates()) == 1:
                merged.append(part.iloc[:1])
                log.append(f"{ts}: одинаковые повторы объединены")
            else:  # contradicting measurements are not guessed: the point is left empty
                log.append(f"{ts}: противоречащие повторы, значение исключено")
        frame = pd.concat([frame[~dup], *merged]).sort_values("DateTime")

    on_grid = (frame["DateTime"].dt.hour % 2 == 0) & (frame["DateTime"].dt.minute == 0)
    audit["off_grid_rows_excluded"] = int((~on_grid).sum())
    frame = frame[on_grid]

    for target in config.TARGETS:
        audit[f"null_{target}"] = int(frame[target].isna().sum())
        audit[f"nonpositive_{target}"] = int((frame[target] <= 0).sum())
        frame.loc[frame[target] <= 0, target] = np.nan  # non-positive pressure is invalid

    start = frame["DateTime"].min().normalize()
    end = frame["DateTime"].max().normalize() + pd.Timedelta(hours=22)
    grid = pd.date_range(start, end, freq=config.STEP)
    values = frame.set_index("DateTime")[list(config.TARGETS)].reindex(grid)
    raw = values.to_numpy(dtype=float)
    filled = pd.DataFrame(raw).ffill(limit=config.MAX_FILL).to_numpy()
    audit.update(
        first=str(frame["DateTime"].min()), last=str(frame["DateTime"].max()),
        grid_points=len(grid),
        missing_points={t: int(np.isnan(raw[:, i]).sum()) for i, t in enumerate(config.TARGETS)},
        missing_share={t: round(float(np.isnan(raw[:, i]).mean()), 5) for i, t in enumerate(config.TARGETS)},
        log=log,
    )  # fmt: skip
    return StationData(match.group(1), grid, raw, filled, audit)


def load_all(data_dir: Path) -> dict[str, StationData]:
    files = sorted(p for p in data_dir.glob("КС-*P_in_out.csv") if FILE_RE.match(p.name))
    if not files:
        raise ForecastError(f"В каталоге {data_dir} нет файлов КС-*P_in_out.csv")
    stations = [load_station(p) for p in files]
    return {s.station: s for s in stations}


# ------------------------------------------------------------------ features
FEATURE_NAMES = (
    [f"{t}_lag{k}" for t in ("in", "out") for k in range(12)]
    + [f"{t}_{s}" for s in ("mean24", "std24", "mean7d") for t in ("in", "out")]
    + ["daily_in", "daily_out", "weekly_in", "weekly_out"]
    + ["hour", "weekday", "month", "doy_sin", "doy_cos", "horizon"]
)  # fmt: skip


def release_time(day: pd.Timestamp) -> pd.Timestamp:
    """Measurements up to 22:00 of the previous day are the only allowed input."""
    return day.normalize() - config.STEP


def features_for_release(history: np.ndarray, release: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """Features for the 12 target points of the day after `release`.

    `history` must END at the release moment (index -1 == release): the function
    cannot see anything later, which is how future leakage is excluded by construction.
    Returns (X[12, F], baseline[12, 2]) where baseline is the same hour of the previous day.
    """
    n = config.HISTORY_STEPS
    if len(history) < n:
        raise InsufficientHistory(
            f"Недостаточно истории до {release}: нужно {n} измерений (7 суток), есть {len(history)}"
        )
    window = history[-n:]
    bad = np.isnan(window).any(axis=1)
    if bad.any():
        first = release - (n - 1 - int(np.argmax(bad))) * config.STEP
        raise InsufficientHistory(
            f"Недостаточно истории до {release}: пропуск длиннее {config.MAX_FILL} шагов "
            f"в окне 7 суток (первая недопустимая точка {first})"
        )
    lags = window[-config.STEPS_PER_DAY :][::-1]  # lag0 .. lag11
    base = np.concatenate(
        [lags[:, 0], lags[:, 1], lags.mean(0), lags.std(0), window.mean(0)]
    )  # in/out blocks, then mean24, std24, mean7d (in, out)
    rows, baseline = [], []
    for j in range(1, config.STEPS_PER_DAY + 1):
        ts = release + j * config.STEP
        daily = window[n - 1 + j - config.STEPS_PER_DAY]  # same hour, previous day
        weekly = window[n - 1 + j - n]  # same hour, 7 days earlier
        doy = 2 * np.pi * ts.dayofyear / 365.25
        calendar = [ts.hour, ts.dayofweek, ts.month, np.sin(doy), np.cos(doy), j]
        rows.append(np.concatenate([base, daily, weekly, calendar]))
        baseline.append(daily)
    return np.asarray(rows, dtype=float), np.asarray(baseline, dtype=float)


def release_position_for(sd: StationData, day: pd.Timestamp) -> int:
    return sd.position(release_time(day))


def day_features(sd: StationData, day: pd.Timestamp):
    """Features for `day` using ONLY filled[:release+1]."""
    r = release_position_for(sd, day)
    return features_for_release(sd.filled[: r + 1], release_time(day))


def actuals_for_day(sd: StationData, day: pd.Timestamp) -> np.ndarray:
    """Measured values of the target day, (12, 2) with NaN where absent; never a model input."""
    r = release_position_for(sd, day)
    out = np.full((config.STEPS_PER_DAY, 2), np.nan)
    chunk = sd.raw[r + 1 : r + 1 + config.STEPS_PER_DAY]
    out[: len(chunk)] = chunk
    return out


def mape(actual: np.ndarray, forecast: np.ndarray) -> float:
    ok = actual > 0
    return float(100 * np.mean(np.abs(actual[ok] - forecast[ok]) / actual[ok])) if ok.any() else float("nan")
