"""MAPE of the already trained models on train / November / December, for the training report.

    DATA_DIR=... ARTIFACTS_DIR=... python split_errors.py

Reads the models saved by `train`; nothing is fitted or selected here.
"""

import json

import pandas as pd

from app import config
from app.core import load_all, mape
from app.model import build_dataset, days_between, load_models


def main() -> None:
    out = config.artifacts_dir()
    stations = load_all(config.data_dir())
    models = load_models(out, stations)
    report: dict = {}
    for name, sd in sorted(stations.items()):
        parts = {
            "train": days_between(sd.earliest_day(), config.TRAIN_LAST_DAY),
            "november_2022": days_between(pd.Timestamp("2022-11-01"), pd.Timestamp("2022-11-30")),
            "december_2022": days_between(pd.Timestamp("2022-12-01"), pd.Timestamp("2022-12-31")),
            "val_november": days_between(*config.VALID_DAYS),
            "test_december": days_between(*config.TEST_DAYS),
        }
        for part, days in parts.items():
            data = build_dataset(sd, days)
            for col, target in enumerate(config.TARGETS):
                fact, base = data["fact"][:, col], data["base"][:, col]
                predicted = models[(name, target)].predict(data["X"], base=data["base"])
                report.setdefault(f"{name}/{target}", {})[part] = {
                    "MAPE_model_%": round(mape(fact, predicted), 4),
                    "MAPE_baseline_%": round(mape(fact, base), 4),
                    "points": int((fact > 0).sum()),
                }
    parts = list(next(iter(report.values())))
    mean = {p: {k: round(sum(r[p][k] for r in report.values()) / len(report), 4) for k in ("MAPE_model_%", "MAPE_baseline_%")} for p in parts}
    result = {"note": "december_2022 and november_2022 are inside the training period", "mean": mean, "series": report}
    (out / "reports" / "split_errors.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
