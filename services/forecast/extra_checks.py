"""Two reference checks for the training report. Nothing here changes the shipped models.

    DATA_DIR=... ARTIFACTS_DIR=... python extra_checks.py

1. December 2023: MAPE of every station for every single day (mean of P_in and P_out).
2. November 2023 only: does Ridge improve if temperatures and column E are added to the features?
   The test month is not read in this part.
"""

import json

import numpy as np
import pandas as pd

from app import config
from app.core import InsufficientHistory, actuals_for_day, day_features, load_all, mape, release_position_for
from app.model import RIDGE_ALPHAS, _make, days_between, load_models

DAY_LIMIT = 5.0
EXTRA = ["T_in", "T_out", "Tnv", "E"]


def daily_errors(stations: dict, models: dict) -> dict:
    rows = []
    for name, sd in sorted(stations.items()):
        for day in days_between(*config.TEST_DAYS):
            x, base = day_features(sd, day)
            fact = actuals_for_day(sd, day)
            model = [mape(fact[:, c], models[(name, t)].predict(x, base)) for c, t in enumerate(config.TARGETS)]
            naive = [mape(fact[:, c], base[:, c]) for c in range(len(config.TARGETS))]
            rows.append({"station": name, "day": str(day.date()), "model": np.mean(model), "baseline": np.mean(naive)})
    table = pd.DataFrame(rows)
    return {
        "station_days": len(table),
        "days_within_5_model": int((table["model"] <= DAY_LIMIT).sum()),
        "days_within_5_baseline": int((table["baseline"] <= DAY_LIMIT).sum()),
        "days_model_better": int((table["model"] < table["baseline"]).sum()),
        "median": table[["model", "baseline"]].median().round(3).to_dict(),
        "max": table[["model", "baseline"]].max().round(3).to_dict(),
        "above_5": table[table["model"] > DAY_LIMIT].round(2).to_dict("records"),
        "by_day": table.groupby("day")[["model", "baseline"]].mean().round(4).reset_index().to_dict("records"),
    }


def with_extra_columns(stations: dict) -> dict:
    result = {}
    for name, sd in sorted(stations.items()):
        frame = pd.read_csv(
            config.data_dir() / f"{name}P_in_out.csv", sep=";", decimal=",", na_values=["NULL"], encoding="utf-8-sig"
        )
        frame["DateTime"] = pd.to_datetime(frame["DateTime"])
        extra = frame.drop_duplicates("DateTime").set_index("DateTime")[EXTRA].reindex(sd.index).ffill(limit=12)

        def stack(days, sd=sd, extra=extra):
            plain, wide, bases, facts = [], [], [], []
            for day in days:
                try:
                    x, base = day_features(sd, day)
                except InsufficientHistory:
                    continue
                r = release_position_for(sd, day)
                last = extra.iloc[r - config.STEPS_PER_DAY + 1 : r + 1]  # last 24 hours before release
                added = np.r_[last.iloc[-1], last.mean(), last.iloc[-1] - last.iloc[0]]
                plain.append(x)
                wide.append(np.hstack([x, np.tile(added, (len(x), 1))]))
                bases.append(base)
                facts.append(actuals_for_day(sd, day))
            return [np.vstack(part) for part in (plain, wide, bases, facts)]

        train = stack(days_between(sd.earliest_day(), config.TRAIN_LAST_DAY))
        valid = stack(days_between(*config.VALID_DAYS))
        for c, target in enumerate(config.TARGETS):
            ok = train[3][:, c] > 0
            best = {}
            for kind, k in (("pressure_only", 0), ("with_extra", 1)):
                median = np.nanmedian(train[k], axis=0)
                x_train = np.where(np.isfinite(train[k]), train[k], median)
                x_valid = np.where(np.isfinite(valid[k]), valid[k], median)
                scores = []
                for alpha in RIDGE_ALPHAS:
                    model = _make("ridge", alpha).fit(x_train[ok], train[3][ok, c] - train[2][ok, c])
                    scores.append(mape(valid[3][:, c], valid[2][:, c] + model.predict(x_valid)))
                best[kind] = round(min(scores), 4)
            result[f"{name}/{target}"] = best
    mean = {k: round(float(np.mean([v[k] for v in result.values()])), 4) for k in ("pressure_only", "with_extra")}
    return {"columns": EXTRA, "series": result, "mean": mean}


def main() -> None:
    stations = load_all(config.data_dir())
    models = load_models(config.artifacts_dir(), stations)
    report = {"december_daily": daily_errors(stations, models), "november_extra_columns": with_extra_columns(stations)}
    out = config.artifacts_dir() / "reports" / "extra_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
