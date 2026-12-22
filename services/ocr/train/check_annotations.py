"""Geometry checks for saved annotations (heat / sheet rectangles on the block picture).

Formats B and C: the sheet is a short token at the end of the heat's row, so its rectangle must
lie right of the heat rectangle on the same row and be small.  Format A: two separate rows,
each rectangle about one row tall.  Prints the files that fail and writes <out>/checked.csv.
"""
import argparse
import csv
import json
from pathlib import Path


def problems(r: dict) -> list[str]:
    out = []
    if r["status"] != "done":
        return out
    w, h = r["block_size"]
    heat, sheet = r.get("heat_box"), r.get("sheet_box")
    if not heat and not sheet:
        return ["done without boxes"]
    for name, b in (("heat", heat), ("sheet", sheet)):
        if b and (b[2] - b[0] < 12 or b[3] - b[1] < 8):
            out.append(f"{name} box tiny")
        if b and (b[2] - b[0]) > 0.97 * w and (b[3] - b[1]) > 0.5 * h:
            out.append(f"{name} box is the whole block")
    if heat and sheet:
        hh, sh = heat[3] - heat[1], sheet[3] - sheet[1]
        overlap = min(heat[3], sheet[3]) - max(heat[1], sheet[1])
        if r["format"] in ("B", "C"):
            if sheet[0] < heat[2] - 5:
                out.append("sheet is not right of heat")
            if overlap < 0.5 * min(hh, sh):
                out.append("sheet and heat are on different rows")
            if (sheet[2] - sheet[0]) > 3.5 * sh:  # 1-2 digits: at most about 3 character widths
                out.append("sheet box too wide for 1-2 digits")
        else:
            if overlap > 0.3 * min(hh, sh):
                out.append("heat and sheet rows overlap")
            if max(hh, sh) > 0.12 * h:
                out.append("box taller than one row")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="artifacts/annotations")
    a = ap.parse_args()
    rows = []
    for p in sorted(Path(a.annotations).glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        bad = problems(r)
        rows.append({"file": r["file"], "format": r["format"], "status": r["status"], "problems": "; ".join(bad)})
        if bad:
            print(r["file"], "->", "; ".join(bad))
    with open(Path(a.annotations) / "checked.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "format", "status", "problems"])
        w.writeheader()
        w.writerows(rows)
    done = sum(r["status"] == "done" for r in rows)
    print(f"{len(rows)} files, done {done}, with problems {sum(bool(r['problems']) for r in rows)}")
