"""Marking-region detector data: the region of the photo the operator's block was cut from.

For every 'done' annotation the region is the operator's own frame (`crop`, long side 1000) when there is one,
otherwise the automatic region (grown_region, the one the operator accepted; rank from angle_fix.json when the
photo was re-done).  Photos are stored 960 px wide with YOLO labels (one class).  Test photos (test_v2.json) go to
images/test, a validation group of heats goes to images/val; the operator's own frames are copied twice more in train.

    python yolo_dataset.py --data "<photo folder>" --out artifacts/yolo_data
"""
import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

from app.lines_engine import grown_region
from splits import split_of, test_files

WIDTH = 960
COPIES = 2  # extra copies of photos with the operator's own frame


def region_of(image, record, fixes):
    """(x0, y0, x1, y1, source) in pixels of the full photo, or None."""
    h, w = image.shape[:2]
    if record.get("crop"):
        scale = min(1.0, 1000 / max(h, w))
        x0, y0, x1, y1 = (v / scale for v in record["crop"])
        return max(0, x0), max(0, y0), min(w, x1), min(h, y1), "crop"
    fix = fixes.get(record["file"])
    found = grown_region(image, fix["rank"] if fix else 0)
    if not found:
        return None
    x0, y0, x1, y1 = found[0]
    return x0, y0, x1, y1, "auto"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--annotations", default="artifacts/annotations")
    ap.add_argument("--out", default="artifacts/yolo_data")
    ap.add_argument("--zip", default="colab_upload/yolo_data.zip")
    a = ap.parse_args()
    root, out, data = Path(a.annotations), Path(a.out), Path(a.data)
    fix_path = root.parent / "angle_fix.json"
    fixes = json.loads(fix_path.read_text(encoding="utf-8")) if fix_path.exists() else {}
    extra = test_files(root.parent)
    records = []
    for p in sorted(root.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["status"] == "done" and not r.get("rotation_wrong"):
            records.append((p.stem, r))
    rng = np.random.default_rng(7)
    held = set()
    train_heats = {fmt: sorted({r["heat"] for _, r in records if r["format"] == fmt and split_of(r, extra) == "train"}) for fmt in "ABC"}
    for fmt, names in train_heats.items():
        names = list(names)
        rng.shuffle(names)
        held.update(names[: max(1, round(0.12 * len(names)))])
    shutil.rmtree(out, ignore_errors=True)
    for part in ("train", "val", "test"):
        (out / "images" / part).mkdir(parents=True)
        (out / "labels" / part).mkdir(parents=True)
    meta, skipped = [], 0
    for stem, r in records:
        image = cv2.imdecode(np.fromfile(str(data / r["file"]), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            skipped += 1
            continue
        found = region_of(image, r, fixes)
        if found is None:
            skipped += 1
            continue
        x0, y0, x1, y1, source = found
        h, w = image.shape[:2]
        part = "test" if split_of(r, extra) == "test" else ("val" if r["heat"] in held else "train")
        small = cv2.resize(image, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
        label = f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n"
        names = [stem] + ([f"{stem}_c{k}" for k in range(1, COPIES + 1)] if source == "crop" and part == "train" else [])
        for name in names:
            cv2.imwrite(str(out / "images" / part / f"{name}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (out / "labels" / part / f"{name}.txt").write_text(label, encoding="utf-8")
        meta.append({"image": f"{stem}.jpg", "part": part, "source": source, "format": r["format"], "x0": x0 / w, "y0": y0 / h, "x1": x1 / w, "y1": y1 / h})
    with open(out / "meta.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    from collections import Counter
    print(len(meta), "photos, skipped", skipped, dict(Counter((m["part"], m["source"]) for m in meta)))
    Path(a.zip).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, "yolo_data/" + p.relative_to(out).as_posix())


if __name__ == "__main__":
    main()
