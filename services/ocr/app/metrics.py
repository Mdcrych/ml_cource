"""Metrics of ТЗ 2.3: exact pair match, CER, per-field accuracy, p95 time."""

from __future__ import annotations

import math

from . import config
from .rules import normalize_compare


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def aggregate(rows: list[dict]) -> dict:
    """rows: one dict per photo with reference, readability, automatic answers and timing.

    A readable field answered with an empty string is an error; a processing failure is an
    unsuccessful pair. Operator corrections are not part of these rows.
    """
    n = len(rows)
    both = [r for r in rows if r["heat_readable"] and r["sheet_readable"]]
    pair_ok_readable = 0
    edit = ref_len = 0
    field_total = {"heat": 0, "sheet": 0}
    field_ok = {"heat": 0, "sheet": 0}
    for r in rows:
        ok = {}
        for name in ("heat", "sheet"):
            if not r[f"{name}_readable"]:
                continue
            reference = normalize_compare(r[f"{name}_ref"])
            answer = "" if r["failed"] else normalize_compare(r[f"{name}_auto"])
            edit += levenshtein(reference, answer)
            ref_len += len(reference)
            field_total[name] += 1
            ok[name] = answer == reference
            field_ok[name] += ok[name]
        if r["heat_readable"] and r["sheet_readable"] and not r["failed"] and all(ok.values()):
            pair_ok_readable += 1
    times = [r["seconds"] for r in rows if r["seconds"] is not None]
    pair_acc = pair_ok_readable / len(both) if both else float("nan")
    cer = edit / ref_len if ref_len else float("nan")
    p95 = percentile(times, 0.95)
    return {
        "photos": n,
        "photos_with_both_fields_readable": len(both),
        "pair_exact_among_readable": pair_acc,
        "pair_exact_numerator": pair_ok_readable,
        # all photos in the denominator: a photo without two readable fields is not a success
        "pair_exact_among_all_photos": pair_ok_readable / n if n else float("nan"),
        "CER": cer,
        "CER_edit_distance": edit,
        "CER_reference_chars": ref_len,
        "heat_accuracy": field_ok["heat"] / field_total["heat"] if field_total["heat"] else float("nan"),
        "heat_readable_fields": field_total["heat"],
        "sheet_accuracy": field_ok["sheet"] / field_total["sheet"] if field_total["sheet"] else float("nan"),
        "sheet_readable_fields": field_total["sheet"],
        "unreadable_heat": sum(1 for r in rows if not r["heat_readable"]),
        "unreadable_sheet": sum(1 for r in rows if not r["sheet_readable"]),
        "processing_failures": sum(1 for r in rows if r["failed"]),
        "p95_seconds": p95,
        "criteria": {
            "pair_exact >= 70% (readable)": pair_acc >= config.TARGET_PAIR_ACCURACY,
            "CER <= 20%": cer <= config.TARGET_CER,
            "p95 <= 30 s": p95 <= config.TARGET_P95_SECONDS,
            "test has >= 120 photos with both fields readable": len(both) >= config.MIN_TEST_BOTH_READABLE,
        },
    }
