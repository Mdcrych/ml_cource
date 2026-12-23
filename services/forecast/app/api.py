"""HTTP API + web UI of the pressure forecast service."""

from __future__ import annotations

import csv
import io
import json
import logging
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse, Response

from . import __version__, config
from .core import (
    ForecastError,
    StationData,
    UnknownStation,
    canonical_station,
    load_all,
)
from .model import forecast_day, load_models

log = logging.getLogger("pforecast")


def load_quality(out_dir: Path) -> dict:
    """Global error of the model on the December sample, from the evaluate report."""
    try:
        report = json.loads((out_dir / "reports" / "december_metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False}
    quality = {
        "available": True,
        "sample": report["test_days"],
        "overall_mape": report["mean_MAPE_model_%"],
        "stations": {},
    }
    for name in sorted({key.split("/")[0] for key in report["series"]}):
        values = {t: report["series"][f"{name}/{t}"]["MAPE_model_%"] for t in config.TARGETS}
        quality["stations"][name] = values | {"mean": round(sum(values.values()) / len(values), 4)}
    return quality


def create_app(data_dir: Path | None = None, out_dir: Path | None = None) -> FastAPI:
    data_dir, out_dir = data_dir or config.data_dir(), out_dir or config.artifacts_dir()
    app = FastAPI(title="Прогноз давления", version=__version__)
    state: dict = {"stations": {}, "models": {}, "error": None, "quality": load_quality(out_dir)}
    try:
        state["stations"] = load_all(data_dir)
        state["models"] = load_models(out_dir, state["stations"])
        log.info("Loaded %d stations and %d models", len(state["stations"]), len(state["models"]))
    except ForecastError as error:
        state["error"] = str(error)
        log.error("Service is NOT ready: %s", error)

    @app.exception_handler(ForecastError)
    async def handle(_, error: ForecastError) -> JSONResponse:
        log.warning("%s", error)
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    def station_data(name: str) -> StationData:
        if state["error"]:
            raise ForecastError(state["error"])
        found = state["stations"].get(canonical_station(name))
        if found is None:
            raise UnknownStation(
                f"Неизвестная станция «{name}». Доступны: {', '.join(sorted(state['stations']))}"
            )
        return found

    def parse_day(value: str) -> pd.Timestamp:
        try:
            return pd.Timestamp(value).normalize()
        except (ValueError, TypeError) as error:
            raise ForecastError(f"Некорректная дата «{value}», ожидается ГГГГ-ММ-ДД") from error

    def compute(station: str, date: str) -> dict:
        sd = station_data(station)
        day = parse_day(date)
        if not (sd.earliest_day() <= day <= sd.last_day):
            raise ForecastError(
                f"Дата вне доступного периода: {sd.earliest_day().date()} … {sd.last_day.date()}"
            )
        return forecast_day(sd, state["models"], day)

    @app.get("/health")
    def health():
        if state["error"]:
            return JSONResponse({"detail": state["error"]}, status_code=503)
        return {"status": "ok", "stations": sorted(state["stations"]), "models": len(state["models"]),
                "version": __version__}  # fmt: skip

    @app.get("/v1/stations")
    def stations():
        if state["error"]:
            raise ForecastError(state["error"])
        return [
            {
                "station": name,
                "min_date": str(sd.earliest_day().date()),
                "max_date": str(sd.last_day.date()),
                # dates up to this one (inclusive) were seen by training: the page marks their error as not independent
                "train_end_date": str(config.TRAIN_LAST_DAY.date()),
            }
            for name, sd in sorted(state["stations"].items())
        ]

    @app.get("/v1/quality")
    def quality():
        """Model error over the whole evaluation sample (December, all points), not for one day."""
        if state["error"]:
            raise ForecastError(state["error"])
        return state["quality"]

    @app.get("/v1/forecast")
    def forecast(station: str = Query(...), date: str = Query(...)):
        return compute(station, date)

    @app.get("/v1/forecast.csv")
    def forecast_csv(station: str = Query(...), date: str = Query(...)):
        result = compute(station, date)
        buffer = io.StringIO()
        # ";" + decimal comma + dates in a format Excel parses out of the box
        # ("2023-12-01 00:00" with a space instead of ISO "T")
        def num(value: float) -> str:
            return f"{value:.3f}".replace(".", ",")

        def excel_date(value: str) -> str:
            return value.replace("T", " ")

        writer = csv.writer(buffer, lineterminator="\n", delimiter=";")
        writer.writerow(["Станция", "Прогноз на", "Момент выпуска", "Время", "Давление на входе", "Давление на выходе"])
        for row in result["rows"]:
            writer.writerow([
                result["station"], excel_date(result["target_date"]), excel_date(result["issued_at"]),
                excel_date(row["time"]), num(row["P_in"]), num(row["P_out"]),
            ])
        content = buffer.getvalue().encode("utf-8-sig")
        saved = out_dir / "results" / f"{result['station']}_{result['target_date']}.csv"
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(content)  # same inputs + same model -> identical file
        filename = quote(f"Прогноз_{result['station']}_{result['target_date']}.csv")
        return Response(
            content, media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{filename}"},
        )  # fmt: skip

    return app


def app_factory() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()
