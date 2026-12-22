"""Find a better region and rotation for photos the operator flagged "rotation wrong".

For each flagged photo the candidates are the three densest dot windows x six angles around the
automatic text direction.  A candidate is scored by how well the reader recognises the heat
written in the file name in any of its rows (either reading direction).  The best candidate is
saved to <artifacts>/angle_fix.json; the annotation page then opens the photo with it.
The file name is used only here, to pick the picture orientation for annotation, not to read.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from app import imaging
from app.annotate import parse_name
from app.lines_engine import LinesReader, find_rows
from app.rows import grown_region


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="models/ocr")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--annotations", default="artifacts/annotations")
    a = ap.parse_args()
    reader = LinesReader(Path(a.weights))
    out_path = Path(a.artifacts) / "angle_fix.json"
    fixes = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    flagged = []
    for p in sorted(Path(a.annotations).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("rotation_wrong") and r["file"] not in fixes:
            flagged.append(r["file"])
    print(len(flagged), "photos", flush=True)
    for n, file in enumerate(flagged):
        info = parse_name(file)
        image = cv2.imdecode(np.fromfile(str(Path(a.data) / file), np.uint8), cv2.IMREAD_COLOR)
        heat = info["heat"]
        texts = reader.tokenize([heat, heat[5:]] if len(heat) > 5 else [heat])
        best, base = None, None
        for rank in range(3):
            found = grown_region(image, rank)
            if not found:
                continue
            theta = found[1]
            for k, delta in enumerate((0, 90, 20, -20, 45, -45)):
                angle = (theta + delta) % 360
                try:
                    _, crops, *_ = find_rows(image, imaging.Params(angle=angle), rank)
                except Exception:  # noqa: BLE001
                    continue
                if not crops:
                    continue
                score = float(reader.score(reader.encode(reader.pixels(crops)), texts).max())
                if rank == 0 and k == 0:
                    base = score
                if best is None or score > best["score"]:
                    best = {"rank": rank, "angle": round(angle, 1), "score": round(score, 3)}
        fixes[file] = {**(best or {}), "base": None if base is None else round(base, 3)}
        print(n + 1, len(flagged), fixes[file], flush=True)
        out_path.write_text(json.dumps(fixes, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
