"""End-to-end measurement on the annotated test photos: photo -> rows/tokens -> reader -> pattern rules -> heat, sheet.

No list of known heats or sheets and no file-name text is used while reading; the file name is only
the reference.  Modes: --region auto (the pipeline finds the marking region and angle itself) or
oracle (the operator's crop and angle from the annotation: isolates reading + field selection from
region finding).  Heat is compared in full for format A; for B/C the year is not readable on many photos,
so heat is also reported without the year (letter + 5 digits).

    python e2e_eval.py --data D --model lines-ann --region auto --out reports/ocr/e2e_auto.csv
"""
import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

from app import config, imaging
from crop_eval import norm
from splits import split_of, test_files

HEAT_A = re.compile(r"(?:(20\d\d)\s*[-–]?\s*)?[BВ]\s*[-–]?\s*(\d{6})(?!\d)")
HEAT_BC = re.compile(r"(?:(20\d\d)\s*[-–]?\s*)?([ZV])\s*[-–]?\s*(\d{5})(?!\d)")
SHEET_9 = re.compile(r"(?<!\d)(\d{9})(?!\d)")
SHEET_54 = re.compile(r"(?<!\d)(\d{5})\s*[-–]?\s*(\d{4})(?!\d)")
SHORT = re.compile(r"^\D{0,1}(\d{1,2})\D{0,1}$")


def sliding(grey, boxes, roles):
    """Extra candidates: windows along every wide row (the morphological tokens often miss the short sheet number)."""
    from app.rows import line_crop

    crops, wboxes = [], []
    for box, role in zip(boxes, roles):
        x0, x1, y0, y1 = box
        h = y1 - y0
        if role != "row" or (x1 - x0) < 2.5 * h:
            continue
        for width in (1.1 * h, 1.7 * h, 3.0 * h, 4.5 * h):  # 1-2 digits, a short group, the letter + 5 digits, a longer group
            step = max(8, int(0.35 * width))
            for x in range(int(x0), int(x1 - 0.6 * width), step):
                wb = [x, int(min(x1, x + width)), y0, y1]
                piece = line_crop(grey, wb)
                if piece is not None:
                    crops.append(piece)
                    wboxes.append(wb)
    return crops, wboxes


def pick(reader, crops, boxes, roles, grey=None):
    if grey is not None:
        extra, extra_boxes = sliding(grey, boxes, roles)
        crops, boxes, roles = crops + extra, boxes + extra_boxes, roles + ["tok"] * len(extra)
    reads = reader.read_free(reader.pixels(crops))
    cands = []
    for k, (box, role) in enumerate(zip(boxes, roles)):
        (t0, s0), (t1, s1) = reads[2 * k], reads[2 * k + 1]
        text, score = (t0, s0) if s0 >= s1 else (t1, s1)
        cands.append({"text": text, "score": score, "box": box, "role": role})
    heat = fmt = year = None
    best = -1e9
    for c in cands:  # heat: the best-scoring candidate that matches a heat pattern
        for fm, rx in (("A", HEAT_A), ("BC", HEAT_BC)):
            m = rx.search(c["text"])
            if m and c["score"] > best:
                best, heat, hc = c["score"], m, c
                fmt = fm
    if heat is None:
        return None, None, None
    if fmt == "A":
        number = "В" + heat.group(2)
        sheet = None
        s_best = -1e9
        for c in cands:
            if c is hc and not (SHEET_9.search(c["text"].replace(heat.group(0), " "))):
                continue
            text = c["text"].replace(heat.group(0), " ") if c is hc else c["text"]
            m = SHEET_9.search(text)
            val = m.group(1) if m else (lambda x: x.group(1) + x.group(2) if x else None)(SHEET_54.search(text))
            if val and c["score"] > s_best:
                s_best, sheet = c["score"], val
        return number, sheet, "A"
    letter, digits = heat.group(2), heat.group(3)
    y0, y1 = hc["box"][2], hc["box"][3]
    sheet, x_best = None, -1
    for c in cands:  # sheet: the rightmost short number on the heat's row, right of the heat
        b = c["box"]
        if c is hc or c["role"] != "tok" or min(y1, b[3]) - max(y0, b[2]) < 0.5 * (y1 - y0) or b[0] < hc["box"][1] - 5:
            continue
        m = SHORT.match(c["text"].strip())
        if m and b[1] > x_best:
            x_best, sheet = b[1], m.group(1)
    return f"{letter}{digits}", sheet, "B" if letter == "Z" else "C"


def read_fields(reader, fields, grey):
    """Detected heat and sheet rectangles -> crops (as in training) -> the reader; the crops are upright."""
    from annot_dataset import crop

    found = fields.boxes(grey)
    names = [n for n in ("heat", "sheet") if found[n]]
    if not names:
        return None, None, None
    reads = reader.read_free(reader.pixels([(lambda c: cv2.cvtColor(c, cv2.COLOR_GRAY2BGR) if c.ndim == 2 else c)(crop(grey, found[n])) for n in names]))
    text = {n: reads[2 * k][0] for k, n in enumerate(names)}  # the 0-degree reading
    heat = re.sub(r"\s+", "", text.get("heat", "")) or None
    sheet = re.sub(r"\D", "", text.get("sheet", "")) or None
    fmt = "A" if heat and heat[:1] in "BВ" else ("B" if heat and heat[:1] == "Z" else ("C" if heat and heat[:1] == "V" else None))
    return heat, sheet, fmt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="models/ocr")
    ap.add_argument("--model", default="lines-ann")
    ap.add_argument("--annotations", default="artifacts/annotations")
    ap.add_argument("--region", choices=["auto", "oracle"], default="auto")
    ap.add_argument("--split", default="test")
    ap.add_argument("--testset", choices=["old", "v2"], default="v2", help="old: the original 180 test photos; v2: plus the added heats")
    ap.add_argument("--rotation", default="", help="path of the rotation model (rot.pt); empty = classical angle only")
    ap.add_argument("--region-model", default="", help="path of the region detector (best.pt); empty = classical region")
    ap.add_argument("--fields-model", default="", help="path of the heat/sheet rectangle detector (best.pt); empty = rows + patterns")
    ap.add_argument("--sliding", action="store_true", help="add sliding windows along the rows as candidates")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from app.lines_engine import LinesReader, find_rows

    config.LINES_MODEL = a.model
    reader = LinesReader(Path(a.weights))
    region_model = None
    if a.region_model:
        from app.region import RegionDetector

        region_model = RegionDetector(a.region_model).box
    fields = None
    if a.fields_model:
        from app.fields import FieldDetector

        fields = FieldDetector(a.fields_model)
    rotator = None
    if a.rotation:
        from app.rotation import RotationModel

        rotator = RotationModel(a.rotation).angle
    out = []
    extra = test_files(Path(a.annotations).parent) if a.testset == "v2" else set()
    for p in sorted(Path(a.annotations).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if split_of(r, extra) != a.split:
            continue
        image = cv2.imdecode(np.fromfile(str(Path(a.data) / r["file"]), np.uint8), cv2.IMREAD_COLOR)
        params = imaging.Params(rotator=rotator, region_model=region_model)
        if a.region == "oracle":
            if r.get("crop"):
                h, w = image.shape[:2]
                sc = min(1.0, 1000 / max(h, w))
                x0, y0, x1, y1 = r["crop"]
                params.crop = (x0 / (w * sc), y0 / (h * sc), x1 / (w * sc), y1 / (h * sc))
            if r.get("angle") is not None:
                params.angle = r["angle"]
        try:
            grey, crops, boxes, roles, _ = find_rows(image, params)
            if fields is not None:
                heat, sheet, fmt = read_fields(reader, fields, grey)
            else:
                heat, sheet, fmt = pick(reader, crops, boxes, roles, grey if a.sliding else None) if crops else (None, None, None)
        except Exception as exc:  # noqa: BLE001
            heat = sheet = fmt = None
            print("error", r["file"], exc)
        th, ts = r["heat"], r["sheet"]
        strict = letter_ok = norm(heat or "") == norm(th[5:])  # the year is not compared: it can differ from the file name
        out.append({"file": r["file"], "format": r["format"], "status": r["status"], "heat_true": th, "sheet_true": ts, "heat": heat, "sheet": sheet,
                    "heat_ok": int(strict), "heat_noyear_ok": int(letter_ok), "sheet_ok": int(norm(sheet or "") == norm(ts))})
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for scope, sel in (("done (readable)", [o for o in out if o["status"] == "done"]), ("all", out)):
        for fmt in ("A", "B", "C", "all"):
            s = [o for o in sel if fmt == "all" or o["format"] == fmt]
            if not s:
                continue
            n = len(s)
            pair = sum(o["heat_ok"] and o["sheet_ok"] for o in s) / n
            pair_ny = sum(o["heat_noyear_ok"] and o["sheet_ok"] for o in s) / n
            print(f"{scope:16} {fmt:>3} n={n:3} heat={sum(o['heat_ok'] for o in s) / n:6.1%} heat(no year)={sum(o['heat_noyear_ok'] for o in s) / n:6.1%} sheet={sum(o['sheet_ok'] for o in s) / n:6.1%} pair={pair:6.1%} pair(no year)={pair_ny:6.1%}")


if __name__ == "__main__":
    main()
