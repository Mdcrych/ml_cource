"""Enlarge the test set: the old test photos plus whole heats taken out of the annotated train photos.

Whole heats are held out (all their photos), so the reader never sees these photos or these heat
numbers during training.  Writes <artifacts>/test_v2.json {"test_files": [...], "added_heats": [...]}.

    python make_test_v2.py --annotations artifacts/annotations --out artifacts/test_v2.json --share 0.22
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="artifacts/annotations")
    ap.add_argument("--out", default="artifacts/test_v2.json")
    ap.add_argument("--share", type=float, default=0.22, help="share of the annotated train heats (per format) moved to the test")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(a.annotations).glob("*.json"))]
    test_files = {r["file"] for r in records if r["split"] == "test"}
    old_heats = {r["heat"] for r in records if r["split"] == "test"}
    heats = defaultdict(list)
    for r in records:
        if r["split"] == "train":
            heats[(r["format"], r["heat"])].append(r)
    rng = np.random.default_rng(a.seed)
    added = []
    for fmt in "ABC":
        names = sorted(h for f, h in heats if f == fmt and h not in old_heats)  # heats unseen by the old test too
        rng.shuffle(names)
        take = names[: max(1, round(a.share * len([h for f, h in heats if f == fmt])))]
        added += take
    new_files = {r["file"] for key, rs in heats.items() if key[1] in set(added) for r in rs}
    out = {"test_files": sorted(test_files | new_files), "added_heats": sorted(added)}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    sel = [r for r in records if r["file"] in set(out["test_files"])]
    for fmt in "ABC":
        s = [r for r in sel if r["format"] == fmt]
        print(fmt, "photos", len(s), "readable", sum(r["status"] == "done" for r in s))
    print("old test", len(test_files), "added photos", len(new_files), "added heats", len(added))


if __name__ == "__main__":
    main()
