"""Independent check of the shipped OCR weights on the 361 held-out photos.

Unlike bench_pipeline.py it does not need the operator's annotation folder: the photo list comes from
models/ocr/lines-ann2/split.json, the reference from the file name, and "readable" from
reports/ocr/e2e_v2_full.csv (operator's status "done").  Also counts CER of the whole chain.
The file name is never passed to the model.

    DATA=<folder with photos> python services/ocr/train/test_photos_eval.py --out reports/ocr/check

--train-sample N checks N random photos outside the test list instead (train + validation heats).
Readability statuses of those photos are not in the repository, so only the "all" block is written.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "services" / "ocr"))

from app import imaging
from app.annotate import parse_name
from app.evaluate import environment_info
from app.metrics import levenshtein, percentile
from app.pipeline import Pipeline, recognize_pipeline
from app.rules import normalize_compare


def norm(value: str) -> str:
    return normalize_compare(value or "").upper().replace("B", "В")


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    chars = sum(len(norm(r["heat_ref"])) + len(norm(r["sheet_ref"])) for r in rows)
    edits = sum(r["edits"] for r in rows)
    return {
        "photos": n, "pair_ok": sum(r["pair_ok"] for r in rows),
        "pair": round(sum(r["pair_ok"] for r in rows) / n, 4),
        "heat": round(sum(r["heat_ok"] for r in rows) / n, 4),
        "sheet": round(sum(r["sheet_ok"] for r in rows) / n, 4),
        "CER_full_chain": round(edits / chars, 4), "CER_edits": edits, "CER_chars": chars,
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA", ""))
    ap.add_argument("--weights", default=str(ROOT / "models" / "ocr"))
    ap.add_argument("--status", default=str(ROOT / "reports" / "ocr" / "e2e_v2_full.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--train-sample", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = json.loads((Path(a.weights) / "lines-ann2" / "split.json").read_text(encoding="utf-8"))["test_files"]
    tag = "test_photos"
    if a.train_sample:
        held_out = set(files)
        rest = sorted(p.name for p in Path(a.data).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name not in held_out)
        files, tag = random.Random(2026).sample(rest, a.train_sample), "train_photos"
    with open(a.status, encoding="utf-8-sig", newline="") as handle:
        status = {r["file"]: r["status"] for r in csv.DictReader(handle)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline(Path(a.weights))
    rows, seconds = [], []
    for k, name in enumerate(files[: a.limit or None]):
        info = parse_name(name)
        image = imaging.decode((Path(a.data) / name).read_bytes())
        started = time.perf_counter()
        result = recognize_pipeline(pipe, image, imaging.Params())
        took = time.perf_counter() - started
        if k:  # the first photo warms the models up
            seconds.append(took)
        ref_heat, ref_sheet = info["heat"][5:], info["sheet"]  # the year is not compared
        heat, sheet = result.fields.heat or "", result.fields.sheet or ""
        heat_ok, sheet_ok = norm(heat) == norm(ref_heat), norm(sheet) == norm(ref_sheet)
        rows.append({
            "file": name, "format": info["format"], "readable": int(status.get(name) == "done"),
            "heat_ref": ref_heat, "sheet_ref": ref_sheet, "heat": heat, "sheet": sheet,
            "heat_ok": int(heat_ok), "sheet_ok": int(sheet_ok), "pair_ok": int(heat_ok and sheet_ok),
            "edits": levenshtein(norm(ref_heat), norm(heat)) + levenshtein(norm(ref_sheet), norm(sheet)),
            "seconds": round(took, 2),
        })  # fmt: skip
        print(k + 1, len(files), "pair ok", sum(r["pair_ok"] for r in rows), flush=True)
    with open(out / f"{tag}.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    readable = [r for r in rows if r["readable"]]
    report = {"readable": {}, "all": {}}
    for scope, part in (("readable", readable), ("all", rows)):
        for fmt in ("A", "B", "C", "total"):
            chosen = [r for r in part if fmt in (r["format"], "total")]
            if chosen and (part is not readable or not a.train_sample):
                report[scope][fmt] = summary(chosen)
    report["seconds"] = {"mean": round(float(np.mean(seconds)), 2), "p95": round(percentile(seconds, 0.95), 2), "max": round(max(seconds), 2)}
    report["opencv"], report["environment"] = cv2.__version__, environment_info()
    (out / f"{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
