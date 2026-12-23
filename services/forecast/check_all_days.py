"""Forecast for every available day of every station through the HTTP API: failures and MAPE by year.

    DATA_DIR=... ARTIFACTS_DIR=... python check_all_days.py

Nothing is trained here.  Days up to 2023-10-31 were seen by training, so only December 2023 is an
independent estimate; the other numbers show that the service works on the whole dataset.
"""

import json

import pandas as pd
from fastapi.testclient import TestClient

from app import config
from app.api import create_app
from app.core import mape


def main() -> None:
    client = TestClient(create_app())
    rows, failures = [], []
    for station in client.get("/v1/stations").json():
        name = station["station"]
        for day in pd.date_range(station["min_date"], station["max_date"]):
            answer = client.get("/v1/forecast", params={"station": name, "date": str(day.date())})
            if answer.status_code != 200:
                failures.append(f"{name} {day.date()}: {answer.json()['detail']}")
                continue
            body = answer.json()
            assert len(body["rows"]) == config.STEPS_PER_DAY
            for row, fact in zip(body["rows"], body["actuals"], strict=True):
                for target in config.TARGETS:
                    rows.append((f"{name}/{target}", day.year, body["split"], fact[target], row[target], row[f"baseline_{target}"]))
    table = pd.DataFrame(rows, columns=["series", "year", "split", "fact", "model", "baseline"])
    table["fact"] = table["fact"].astype(float)

    def errors(key: str) -> dict:
        """Mean of the per-series MAPE, as in the December report."""
        result = {}
        for value, part in table.groupby(key):
            by_series = [part[part["series"] == s] for s in sorted(part["series"].unique())]
            result[str(value)] = {
                f"MAPE_{kind}_%": round(sum(mape(p["fact"].to_numpy(), p[kind].to_numpy()) for p in by_series) / len(by_series), 4)
                for kind in ("model", "baseline")
            }
        return result

    days = len(table) // (config.STEPS_PER_DAY * len(config.TARGETS))
    report = {"station_days": days, "failures": failures, "by_year": errors("year"), "by_split": errors("split")}
    out = config.artifacts_dir() / "reports" / "all_days.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
