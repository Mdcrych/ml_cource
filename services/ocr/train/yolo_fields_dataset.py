"""Field detector data: the operator's heat / sheet rectangles on the upright block pictures (annotations/blocks).

Two classes: 0 heat, 1 sheet.  Blocks are stored as grey JPEG (long side 1000).  Test photos (test_v2.json) go to
images/test, a validation group of heats goes to images/val.  Only the fields marked readable are labelled.

    python yolo_fields_dataset.py --out artifacts/yolo_fields     # also writes colab_upload/yolo_fields.zip
"""
import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

from check_annotations import problems
from splits import split_of, test_files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="artifacts/annotations")
    ap.add_argument("--out", default="artifacts/yolo_fields")
    ap.add_argument("--zip", default="colab_upload/yolo_fields.zip")
    a = ap.parse_args()
    root, out = Path(a.annotations), Path(a.out)
    extra = test_files(root.parent)
    records = []
    for p in sorted(root.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["status"] != "done" or r.get("rotation_wrong") or problems(r):
            continue
        if not (r.get("heat_box") and r.get("heat_readable", True)) and not (r.get("sheet_box") and r.get("sheet_readable", True)):
            continue
        records.append((p.stem, r))
    rng = np.random.default_rng(7)
    held = set()
    for fmt in "ABC":
        names = sorted({r["heat"] for _, r in records if r["format"] == fmt and split_of(r, extra) == "train"})
        rng.shuffle(names)
        held.update(names[: max(1, round(0.12 * len(names)))])
    shutil.rmtree(out, ignore_errors=True)
    for part in ("train", "val", "test"):
        (out / "images" / part).mkdir(parents=True)
        (out / "labels" / part).mkdir(parents=True)
    meta = []
    for stem, r in records:
        image = cv2.imread(str(root / r["block_image"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        h, w = image.shape
        part = "test" if split_of(r, extra) == "test" else ("val" if r["heat"] in held else "train")
        lines = []
        for cls, field in enumerate(("heat", "sheet")):
            box = r.get(f"{field}_box")
            if box and r.get(f"{field}_readable", True):
                x0, y0, x1, y1 = box
                lines.append(f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        shutil.copy(root / r["block_image"], out / "images" / part / f"{stem}.jpg")
        (out / "labels" / part / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        meta.append({"image": f"{stem}.jpg", "part": part, "format": r["format"], "heat": r["heat"], "sheet": r["sheet"],
                     "heat_box": json.dumps(r.get("heat_box") if r.get("heat_readable", True) else None),
                     "sheet_box": json.dumps(r.get("sheet_box") if r.get("sheet_readable", True) else None), "w": w, "h": h})
    with open(out / "meta.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(meta[0]))
        wr.writeheader()
        wr.writerows(meta)
    from collections import Counter
    print(len(meta), "blocks", dict(Counter(m["part"] for m in meta)))
    Path(a.zip).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, "yolo_fields/" + p.relative_to(out).as_posix())


if __name__ == "__main__":
    main()
