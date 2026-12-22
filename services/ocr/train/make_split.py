"""Write split.json (the held-out test photos) next to the trained reader; the UI offers them for checking.

    python make_split.py --data D --artifacts A --out models/ocr/lines-abc/split.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from line_train import split_photos
from train import parse_names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels = pd.read_csv(args.artifacts / "labels.csv", dtype=str).fillna("")
    _, _, test = split_photos(parse_names(args.data), labels, 240)
    args.out.write_text(json.dumps({"test_files": sorted(set(test.file))}, ensure_ascii=False), encoding="utf-8")
    print(len(test), "test photos")


if __name__ == "__main__":
    main()
