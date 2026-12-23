"""Training (one series = station x target), selection on November, prediction."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .core import (
    FEATURE_NAMES,
    InsufficientHistory,
    ModelMissing,
    StationData,
    actuals_for_day,
    day_features,
    mape,
)

RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0)
CATBOOST_DEPTHS = (4, 6)


def _make(kind: str, param: float):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=param))  # scaler sees train data only
    return CatBoostRegressor(
        depth=int(param), iterations=300, learning_rate=0.05, l2_leaf_reg=3.0,
        loss_function="RMSE", random_seed=config.SEED, verbose=False,
        allow_writing_files=False, thread_count=1,
    )  # fmt: skip


def days_between(start: pd.Timestamp, end: pd.Timestamp):
    return pd.date_range(start, end, freq="D")


def build_dataset(sd: StationData, days) -> dict:
    """Stack all valid (day, horizon) rows: features, baseline, fact for both targets."""
    xs, base, fact, meta = [], [], [], []
    skipped: dict[str, int] = {}
    for day in days:
        try:
            x, b = day_features(sd, day)
        except InsufficientHistory:
            skipped["insufficient_history_days"] = skipped.get("insufficient_history_days", 0) + 1
            continue
        xs.append(x)
        base.append(b)
        fact.append(actuals_for_day(sd, day))
        meta.extend((day, j) for j in range(config.STEPS_PER_DAY))
    if not xs:
        return {"X": np.empty((0, len(FEATURE_NAMES))), "base": np.empty((0, 2)),
                "fact": np.empty((0, 2)), "meta": [], "skipped": skipped}  # fmt: skip
    return {
        "X": np.vstack(xs), "base": np.vstack(base), "fact": np.vstack(fact),
        "meta": meta, "skipped": skipped,
    }  # fmt: skip


def _fit(kind: str, param: float, data: dict, col: int):
    ok = data["fact"][:, col] > 0
    delta = data["fact"][ok, col] - data["base"][ok, col]  # learn the change vs. «same hour yesterday»
    return _make(kind, param).fit(data["X"][ok], delta), int(ok.sum())


def _predict(model, data: dict, col: int) -> np.ndarray:
    return data["base"][:, col] + model.predict(data["X"])


def _month_mape(model, data: dict, col: int) -> float:
    return mape(data["fact"][:, col], _predict(model, data, col))


@dataclass
class SeriesModel:
    station: str
    target: str
    kind: str
    param: float
    model: object

    def predict(self, x: np.ndarray, base: np.ndarray) -> np.ndarray:
        col = config.TARGETS.index(self.target)
        return base[:, col] + self.model.predict(x)


def train_all(stations: dict[str, StationData], out_dir: Path) -> dict:
    """Fit on target days <= 2023-10-31, choose model/settings per series by November MAPE.

    The test month (December) is never read here. Models are NOT refitted on November.
    """
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "seed": config.SEED,
        "train_target_days": ["start", str(config.TRAIN_LAST_DAY.date())],
        "selection_days": [str(d.date()) for d in config.VALID_DAYS],
        "series": {},
    }
    started = time.perf_counter()
    for name, sd in sorted(stations.items()):
        train = build_dataset(sd, days_between(sd.earliest_day(), config.TRAIN_LAST_DAY))
        valid = build_dataset(sd, days_between(*config.VALID_DAYS))
        for col, target in enumerate(config.TARGETS):
            candidates = {}
            fitted = {}
            for kind, grid in (("ridge", RIDGE_ALPHAS), ("catboost", CATBOOST_DEPTHS)):
                for param in grid:
                    model, n_train = _fit(kind, param, train, col)
                    candidates[f"{kind}:{param:g}"] = round(_month_mape(model, valid, col), 4)
                    fitted[f"{kind}:{param:g}"] = (kind, param, model)
            baseline_mape = mape(valid["fact"][:, col], valid["base"][:, col])
            best = min(candidates, key=candidates.get)  # minimal November MAPE
            kind, param, model = fitted[best]
            joblib.dump(
                SeriesModel(name, target, kind, param, model), models_dir / f"{name}_{target}.joblib"
            )
            report["series"][f"{name}/{target}"] = {
                "train_rows": n_train,
                "selected": best,
                "november_mape_candidates": candidates,
                "november_mape_selected": candidates[best],
                "november_mape_baseline": round(baseline_mape, 4),
                "skipped": train["skipped"],
            }
    report["train_seconds"] = round(time.perf_counter() - started, 1)
    (out_dir / "models" / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def load_models(out_dir: Path, stations: dict[str, StationData]) -> dict[tuple[str, str], SeriesModel]:
    models = {}
    for name in stations:
        for target in config.TARGETS:
            path = out_dir / "models" / f"{name}_{target}.joblib"
            if not path.exists():
                raise ModelMissing(
                    f"Нет модели {path.name}. Выполните обучение: `train` (см. руководство)"
                )
            try:
                models[(name, target)] = joblib.load(path)
            except Exception as error:  # noqa: BLE001
                raise ModelMissing(f"Модель {path.name} повреждена: {error}") from error
    return models


def forecast_day(sd: StationData, models: dict, day: pd.Timestamp) -> dict:
    """Forecast for 12 points of `day` with measurements up to 22:00 of the previous day."""
    day = pd.Timestamp(day).normalize()
    x, base = day_features(sd, day)  # raises InsufficientHistory with the reason
    preds = {t: models[(sd.station, t)].predict(x, base) for t in config.TARGETS}
    actual = actuals_for_day(sd, day)
    issued = day - config.STEP
    rows = []
    for j in range(config.STEPS_PER_DAY):
        ts = day + j * config.STEP
        row = {
            "time": ts.isoformat(),
            "P_in": round(float(preds["P_in"][j]), 3),
            "P_out": round(float(preds["P_out"][j]), 3),
            "baseline_P_in": round(float(base[j, 0]), 3),
            "baseline_P_out": round(float(base[j, 1]), 3),
        }
        rows.append(row)
    return {
        "station": sd.station,
        "target_date": str(day.date()),
        "issued_at": issued.isoformat(),
        "split": config.day_split(day),
        "rows": rows,
        # shown for historical comparison only; never an input of the model
        "actuals": [
            {
                "time": (day + j * config.STEP).isoformat(),
                "P_in": None if np.isnan(actual[j, 0]) else float(actual[j, 0]),
                "P_out": None if np.isnan(actual[j, 1]) else float(actual[j, 1]),
            }
            for j in range(config.STEPS_PER_DAY)
        ],
    }
