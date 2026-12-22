"""Find the photos the reader does not read: the queue for manual review.

Every photo of the set is read by the fine-tuned reader (free reading, no word lists) and
compared with the heat and sheet from the file name.  The photos with a wrong answer are the
suspicious ones: either the marking really cannot be read or the model / the row search
failed.  The page «Разметка» shows only them, the worst first.  Writes triage.csv (resumable).

    python triage.py --data D --weights W --out triage.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from app import imaging
from app.annotate import parse_name
from app.lines_engine import LinesReader, find_rows
from app.metrics import levenshtein
from app.rules import extract_fields, normalize_compare

COLUMNS = ["file", "format", "truth_heat", "truth_sheet", "pred_heat", "pred_sheet", "heat_ok", "sheet_ok", "severity", "confidence", "rows", "region_found", "read_text"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reader = LinesReader(args.weights)
    done = set()
    if args.out.exists():
        with args.out.open(encoding="utf-8-sig", newline="") as handle:
            done = {row["file"] for row in csv.DictReader(handle)}
    photos = [info for p in sorted(args.data.iterdir()) if (info := parse_name(p.name)) and p.name not in done]
    photos.sort(key=lambda info: hashlib.sha1(info["file"].encode("utf-8")).hexdigest())  # mixed order: partial results stay representative
    new = not args.out.exists()
    started = time.time()
    with args.out.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        for n, info in enumerate(photos, 1):
            image = cv2.imdecode(np.fromfile(str(args.data / info["file"]), np.uint8), cv2.IMREAD_COLOR)
            grey, crops, boxes, roles, region = find_rows(image, imaging.Params()) if image is not None else (None, [], [], [], None)
            texts, confs = [], []
            if crops:
                reads = reader.read_free(reader.pixels(crops))
                for k in range(len(crops)):
                    (t0, s0), (t1, s1) = reads[2 * k], reads[2 * k + 1]
                    text, score = (t0, s0) if s0 >= s1 else (t1, s1)
                    texts.append(text)
                    confs.append(float(np.exp(score)))
            fields = extract_fields(texts)
            want = normalize_compare(f"{info['heat']}|{info['sheet']}")
            got = normalize_compare(f"{fields.heat or ''}|{fields.sheet or ''}")
            heat_ok, sheet_ok = (fields.heat or "") == info["heat"], (fields.sheet or "") == info["sheet"]
            writer.writerow({
                "file": info["file"], "format": info["format"], "truth_heat": info["heat"], "truth_sheet": info["sheet"],
                "pred_heat": fields.heat or "", "pred_sheet": fields.sheet or "", "heat_ok": int(heat_ok), "sheet_ok": int(sheet_ok),
                "severity": round(levenshtein(got, want) / max(1, len(want)), 3), "confidence": round(float(np.mean(confs)) if confs else 0.0, 3),
                "rows": len(crops), "region_found": int(region is not None), "read_text": " || ".join(texts)[:300],
            })
            if n % 25 == 0:
                handle.flush()
                print(f"{n}/{len(photos)}  {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
