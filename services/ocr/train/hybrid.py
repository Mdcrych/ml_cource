"""Field-wise ensemble of the block model and the two-stage (rows) model.

The block model reads the whole marking at once (better heat, hopeless sheet); the two-stage
model reads each row separately (reliable sheet on format A, no answer on formats B/C).
Candidate combination rules are compared on the validation photos; the winner is reported on
the test photos.  No rule looks at the true format or at the label.

    python hybrid.py --block-valid B_valid.csv --block-test B_test.csv --lines-valid L_valid.csv --lines-test L_test.csv
"""

from __future__ import annotations

import argparse
import re
import json

import pandas as pd

from app.metrics import levenshtein
from app.rules import normalize_compare

HEAT_OK = re.compile(r"^20\d{2}-[ВVZ]\d{5,6}$")
SHEET_OK = re.compile(r"^(\d{9}|\d{1,2})$")


def split_block(text: str) -> tuple[str, str]:
    heat, _, sheet = str(text).partition("|")
    return heat, sheet


def load(block_csv: str, lines_csv: str) -> pd.DataFrame:
    block = pd.read_csv(block_csv, dtype=str).fillna("")
    lines = pd.read_csv(lines_csv, dtype=str).fillna("")
    frame = block.merge(lines[["file", "heat", "sheet"]].rename(columns={"heat": "l_heat", "sheet": "l_sheet"}), on="file", how="inner")
    frame[["b_heat", "b_sheet"]] = frame["pred"].apply(lambda t: pd.Series(split_block(t)))
    frame[["t_heat", "t_sheet"]] = frame["truth"].apply(lambda t: pd.Series(split_block(t)))
    for col in ("l_heat", "l_sheet"):
        frame[col] = frame[col].map(normalize_compare)
    return frame


RULES = {
    "block only": lambda r: (r.b_heat, r.b_sheet),
    "lines only": lambda r: (r.l_heat, r.l_sheet),
    "heat: block, sheet: lines": lambda r: (r.b_heat, r.l_sheet),
    "heat: lines else block, sheet: lines else block": lambda r: (
        r.l_heat if HEAT_OK.match(r.l_heat) else r.b_heat, r.l_sheet if SHEET_OK.match(r.l_sheet) else r.b_sheet),
    "heat: block else lines, sheet: lines else block": lambda r: (
        r.b_heat if HEAT_OK.match(r.b_heat) else r.l_heat, r.l_sheet if SHEET_OK.match(r.l_sheet) else r.b_sheet),
}


def score(frame: pd.DataFrame, rule) -> dict:
    out = {}
    answers = [rule(r) for r in frame.itertuples()]
    for key in ["all", "A", "B", "C"]:
        idx = [i for i, f in enumerate(frame["format"]) if key == "all" or f == key]
        if not idx:
            continue
        exact = heat_ok = sheet_ok = dist = chars = 0
        for i in idx:
            heat, sheet = answers[i]
            truth = f"{frame.t_heat.iloc[i]}|{frame.t_sheet.iloc[i]}"
            got = f"{heat}|{sheet}"
            exact += got == truth
            heat_ok += heat == frame.t_heat.iloc[i]
            sheet_ok += sheet == frame.t_sheet.iloc[i]
            dist += levenshtein(got, truth)
            chars += len(truth)
        n = len(idx)
        out[key] = {"n": n, "exact_pair": round(exact / n, 3), "cer": round(dist / chars, 3), "heat": round(heat_ok / n, 3), "sheet": round(sheet_ok / n, 3)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("block-valid", "block-test", "lines-valid", "lines-test"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--out", default="hybrid_report.json")
    args = parser.parse_args()
    valid = load(args.block_valid, args.lines_valid)
    test = load(args.block_test, args.lines_test)
    report = {"valid_photos": len(valid), "test_photos": len(test), "rules": {}}
    for name, rule in RULES.items():
        report["rules"][name] = {"valid": score(valid, rule), "test": score(test, rule)}
    best = min(RULES, key=lambda n: (-report["rules"][n]["valid"]["all"]["exact_pair"], report["rules"][n]["valid"]["all"]["cer"]))
    report["selected_on_validation"] = best
    for name, parts in report["rules"].items():
        v, t = parts["valid"]["all"], parts["test"]["all"]
        print(f"{'*' if name == best else ' '} {name:55s} valid pair {v['exact_pair']:.3f} cer {v['cer']:.3f} | test pair {t['exact_pair']:.3f} cer {t['cer']:.3f}"
              f" | test A pair {parts['test']['A']['exact_pair']:.3f} cer {parts['test']['A']['cer']:.3f}")
    open(args.out, "w", encoding="utf-8").write(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
