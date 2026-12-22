"""Blocks for the rotation model: every 'done' annotation has an upright block picture (blocks/*.jpg).

The model is trained on these upright blocks turned by random angles (the label is the angle), and tested on the
blocks as the automatic stage produced them: the stored picture when the operator did not flip it, the
stored picture turned by 180 degrees when the operator pressed flip.  Test photos (test_v2.json) are kept apart.

    python rot_dataset.py --out artifacts/rot_data      # also writes colab_upload/rot_data.zip
"""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import cv2

from splits import split_of, test_files

SIDE = 768  # long side of the stored picture


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="artifacts/annotations")
    ap.add_argument("--out", default="artifacts/rot_data")
    ap.add_argument("--zip", default="colab_upload/rot_data.zip")
    a = ap.parse_args()
    root, out = Path(a.annotations), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    extra = test_files(root.parent)
    rows = []
    for p in sorted(root.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["status"] != "done" or r.get("rotation_wrong"):
            continue
        image = cv2.imread(str(root / r["block_image"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        scale = SIDE / max(image.shape)
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        name = f"{p.stem}.jpg"
        cv2.imwrite(str(out / "images" / name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"image": name, "split": split_of(r, extra), "heat": r["heat"], "format": r["format"], "flip": int(r.get("flip", 0))})
    with open(out / "meta.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    Path(a.zip).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_STORED) as z:
        z.write(out / "meta.csv", "rot_data/meta.csv")
        for r in rows:
            z.write(out / "images" / r["image"], f"rot_data/images/{r['image']}")
    from collections import Counter
    print(len(rows), "blocks", dict(Counter(r["split"] for r in rows)), "flipped", sum(r["flip"] for r in rows))


if __name__ == "__main__":
    main()
