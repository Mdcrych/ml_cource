"""Read annotation crops with the TrOCR reader and score any prediction CSV against the file-name texts.

    python crop_eval.py read  --crops artifacts/annot_crops_test --weights models/ocr --model lines-abc --out reports/ocr/trocr_test.csv
    python crop_eval.py score reports/ocr/trocr_test.csv reports/ocr/lighton_test_zeroshot.csv
Exact match is compared after upper-casing and dropping spaces; CER is Levenshtein / length of the truth.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

from app.metrics import levenshtein


def norm(text: str) -> str:
    text = re.sub(r"\s+", "", str(text)).upper()
    return text.replace("В", "B").replace("Е", "E").replace("К", "K").replace("М", "M").replace("Н", "H").replace("О", "O").replace("Р", "P").replace("С", "C").replace("Т", "T").replace("Х", "X")


def read(a) -> None:
    import cv2
    from app import config
    from app.lines_engine import LinesReader

    config.LINES_MODEL = a.model
    reader = LinesReader(Path(a.weights))
    rows = list(csv.DictReader(open(Path(a.crops) / "crops.csv", encoding="utf-8-sig")))
    crops = [cv2.imread(str(Path(a.crops) / r["image"])) for r in rows]
    preds = []
    for start in range(0, len(crops), 16):
        reads = reader.read_free(reader.pixels(crops[start:start + 16]))
        preds += [reads[2 * k][0] for k in range(len(reads) // 2)]  # crops are upright: the 0-degree reading
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["pred"])
        w.writeheader()
        for r, p in zip(rows, preds):
            w.writerow({**r, "pred": p})
    print("wrote", a.out, len(rows))


def score(paths: list[str]) -> None:
    for path in paths:
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        print(path)
        for fmt in ("A", "B", "C", "all"):
            for field in ("heat", "sheet"):
                sel = [r for r in rows if r["field"] == field and (fmt == "all" or r["format"] == fmt)]
                if not sel:
                    continue
                ok = sum(norm(r["pred"]) == norm(r["text"]) for r in sel)
                cer = sum(levenshtein(norm(r["pred"]), norm(r["text"])) for r in sel) / sum(len(norm(r["text"])) for r in sel)
                print(f"  {fmt:>3} {field:5} n={len(sel):3} exact={ok / len(sel):6.1%} CER={cer:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--crops", required=True)
    r.add_argument("--weights", default="models/ocr")
    r.add_argument("--model", default="lines-abc")
    r.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("paths", nargs="+")
    a = ap.parse_args()
    read(a) if a.cmd == "read" else score(a.paths)
    sys.exit(0)
