"""Audit report, daily December run (31 releases) and API timing."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, config
from .core import InsufficientHistory, StationData, load_all, mape
from .model import build_dataset, days_between, forecast_day, load_models


def audit(stations: dict[str, StationData], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        name: {k: v for k, v in sd.audit.items() if k != "log"} | {"exceptions_log": sd.audit["log"]}
        for name, sd in sorted(stations.items())
    }
    (out_dir / "data_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def environment_info() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "cpu": cpu, "cpu_count": os.cpu_count(), "image_version": config.image_version(),
        "app_version": __version__, "python": platform.python_version(),
    }  # fmt: skip


def evaluate_december(data_dir: Path, out_dir: Path, force: bool = False) -> dict:
    """31 daily releases of December for four stations: model vs. «same hour yesterday»."""
    report_path = out_dir / "reports" / "december_metrics.json"
    if report_path.exists() and not force:
        raise RuntimeError(
            "Итоговый тест декабря уже выполнялся; повторный прогон делает его зависимым "
            "(используйте --force и зафиксируйте это в отчёте)"
        )
    stations = load_all(data_dir)
    models = load_models(out_dir, stations)
    rows, per_series, skipped_days = [], {}, {}
    for name, sd in sorted(stations.items()):
        for day in days_between(*config.TEST_DAYS):
            try:
                result = forecast_day(sd, models, day)
            except InsufficientHistory as error:
                skipped_days.setdefault(name, []).append({"date": str(day.date()), "reason": str(error)})
                continue
            for j, row in enumerate(result["rows"]):
                act = result["actuals"][j]
                rows.append({
                    "station": name, "target_date": result["target_date"], "issued_at": result["issued_at"],
                    "time": row["time"],
                    "fact_P_in": act["P_in"], "fact_P_out": act["P_out"],
                    "model_P_in": row["P_in"], "model_P_out": row["P_out"],
                    "baseline_P_in": row["baseline_P_in"], "baseline_P_out": row["baseline_P_out"],
                })  # fmt: skip
    frame = pd.DataFrame(rows)
    out = out_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "december_predictions.csv", index=False)

    for name in sorted(stations):
        part = frame[frame["station"] == name]
        for target in config.TARGETS:
            fact = pd.to_numeric(part[f"fact_{target}"]).to_numpy(dtype=float)
            model = part[f"model_{target}"].to_numpy(dtype=float)
            base = part[f"baseline_{target}"].to_numpy(dtype=float)
            valid = (fact > 0) & ~np.isnan(model) & ~np.isnan(base)  # the same points for both
            expected = config.EXPECTED_POINTS_DECEMBER
            per_series[f"{name}/{target}"] = {
                "expected_points": expected,
                "evaluated_points": int(valid.sum()),
                "coverage": round(float(valid.sum()) / expected, 4),
                "excluded_missing_or_invalid_fact": int((~(fact > 0)).sum()),
                "excluded_no_forecast_days": len(skipped_days.get(name, [])),
                "MAPE_model_%": round(mape(fact[valid], model[valid]), 4),
                "MAPE_baseline_%": round(mape(fact[valid], base[valid]), 4),
                "MAE_model": round(float(np.mean(np.abs(fact[valid] - model[valid]))), 4),
                "MAE_baseline": round(float(np.mean(np.abs(fact[valid] - base[valid]))), 4),
            }
    mean_model = float(np.mean([v["MAPE_model_%"] for v in per_series.values()]))
    mean_base = float(np.mean([v["MAPE_baseline_%"] for v in per_series.values()]))
    technical_refusals = {k: v for k, v in skipped_days.items()}
    criteria = {
        "MAPE <= 5% for every series": all(v["MAPE_model_%"] <= config.MAPE_LIMIT for v in per_series.values()),
        "mean MAPE(model) <= mean MAPE(baseline)": mean_model <= mean_base,
        "coverage >= 95% for every series": all(v["coverage"] >= config.MIN_COVERAGE for v in per_series.values()),
        "no technical refusals": not technical_refusals,
    }  # fmt: skip
    report = {
        "test_days": [str(d.date()) for d in config.TEST_DAYS],
        "series": per_series,
        "mean_MAPE_model_%": round(mean_model, 4),
        "mean_MAPE_baseline_%": round(mean_base, 4),
        "refused_days": technical_refusals,
        "criteria": criteria,
        "environment": environment_info(),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def benchmark(data_dir: Path, out_dir: Path) -> dict:
    """124 API requests: 4 stations x 31 December days, p95 per request (models already loaded)."""
    from fastapi.testclient import TestClient

    from .api import create_app

    client = TestClient(create_app(data_dir, out_dir))
    stations = client.get("/v1/stations").json()
    seconds = []
    for item in stations:
        for day in days_between(*config.TEST_DAYS):
            started = time.perf_counter()
            response = client.get("/v1/forecast", params={"station": item["station"], "date": str(day.date())})
            seconds.append(time.perf_counter() - started)
            response.raise_for_status()
    ordered = sorted(seconds)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    report = {
        "requests": len(seconds), "p95_s": p95, "max_s": ordered[-1],
        "mean_s": float(np.mean(seconds)), "p95_under_10s": p95 <= 10.0,
        "environment": environment_info(),
    }  # fmt: skip
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    (out_dir / "reports" / "benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


__all__ = ["audit", "evaluate_december", "benchmark", "build_dataset"]
