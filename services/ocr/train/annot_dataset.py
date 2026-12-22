"""Crops and texts from the operator's annotations (rectangles on saved block pictures).

Only photos of one split (train by default) with status done, passing the geometry check, are used; test
annotations are never exported here.  Texts come from the file name: heat as written, except
for formats B/C where the operator's heat rectangle starts at the letter (Z/V), so the text is
heat[5:]; the sheet is printed with a dash for 9-digit sheets (format A).

    python annot_dataset.py --annotations artifacts/annotations --out artifacts/annot_crops
"""
import argparse
import csv
import json
from pathlib import Path

import cv2

from check_annotations import problems
from splits import split_of, test_files
from app.rows import printed_sheet

PAD = 0.12  # relative padding around a rectangle


def crop(image, box):
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    px, py = PAD * (x1 - x0), PAD * (y1 - y0)
    x0, x1, y0, y1 = max(0, int(x0 - px)), min(w, int(x1 + px)), max(0, int(y0 - py)), min(h, int(y1 + py))
    return image[y0:y1, x0:x1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="artifacts/annotations")
    ap.add_argument("--out", default="artifacts/annot_crops")
    ap.add_argument("--split", default="train", help="test crops are for measuring only, never for training")
    a = ap.parse_args()
    root, out = Path(a.annotations), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    extra = test_files(root.parent)
    for p in sorted(root.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if split_of(r, extra) != a.split or r["status"] != "done" or problems(r):
            continue
        image = cv2.imread(str(root / r["block_image"]))
        if image is None:
            continue
        for field, text in (("heat", r["heat"][5:]), ("sheet", printed_sheet(r["sheet"]))):
            box = r.get(f"{field}_box")
            if not box or not r.get(f"{field}_readable", True):
                continue
            name = f"{p.stem}_{field}.png"
            cv2.imwrite(str(out / name), crop(image, box))
            rows.append({"image": name, "text": text, "field": field, "format": r["format"], "heat": r["heat"], "sheet": r["sheet"], "file": r["file"]})
    with open(out / "crops.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(len(rows), "crops", dict(Counter((x["format"], x["field"]) for x in rows)))


if __name__ == "__main__":
    main()
