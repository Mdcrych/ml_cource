"""Pair accuracy and time per stage of the detector pipeline on the annotated test photos.

    CUDA_VISIBLE_DEVICES= python bench_pipeline.py --data D --limit 40        # CPU timing
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from app import config, imaging
from app.pipeline import Pipeline, recognize_pipeline
from crop_eval import norm
from splits import split_of, test_files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="models/ocr")
    ap.add_argument("--model", default="lines-ann2")
    ap.add_argument("--annotations", default="artifacts/annotations")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--readable", action="store_true", help="only photos with both fields readable")
    a = ap.parse_args()
    config.LINES_MODEL = a.model
    t0 = time.perf_counter()
    pipe = Pipeline(Path(a.weights))
    print(f"models loaded in {time.perf_counter() - t0:.1f} s, reader on {pipe.lines.device}")
    extra = test_files(Path(a.annotations).parent)
    records = []
    for p in sorted(Path(a.annotations).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if split_of(r, extra) == "test" and (r["status"] == "done" or not a.readable):
            records.append(r)
    if a.limit:
        records = records[:: max(1, len(records) // a.limit)][: a.limit]
    seconds, stages, ok, meta = [], {}, [], []
    for k, r in enumerate(records):
        image = cv2.imdecode(np.fromfile(str(Path(a.data) / r["file"]), np.uint8), cv2.IMREAD_COLOR)
        t = time.perf_counter()
        result = recognize_pipeline(pipe, image, imaging.Params())
        if k > 0:  # the first photo warms the models up
            seconds.append(time.perf_counter() - t)
            line = [x for x in result.params.log if x.startswith("время")][0]
            for part in line.split(": ", 1)[1].split(", "):
                name, value = part.split(" ")
                stages.setdefault(name, []).append(float(value))
        meta.append((r["format"], r["status"] == "done"))
        ok.append(norm(result.fields.heat or "") == norm(r["heat"][5:]) and norm(result.fields.sheet or "") == norm(r["sheet"]))
    ok = np.array(ok)
    for scope, pick in (("readable", [m[1] for m in meta]), ("all", [True] * len(meta))):
        for fmt in ("A", "B", "C", "all"):
            sel = np.array([p and (fmt == "all" or m[0] == fmt) for p, m in zip(pick, meta)])
            if sel.any():
                print(f"{scope:9} {fmt:>3} n={int(sel.sum()):3} pair {ok[sel].mean():.1%}")
    s = np.array(seconds)
    print(f"{len(records)} photos: pair {np.mean(ok):.1%}; seconds per photo mean {s.mean():.2f}, median {np.median(s):.2f}, p95 {np.percentile(s, 95):.2f}, max {s.max():.2f}")
    for name, v in stages.items():
        print(f"  {name:9} mean {np.mean(v):.2f} s  p95 {np.percentile(v, 95):.2f} s")


if __name__ == "__main__":
    main()
