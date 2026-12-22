"""Field extraction from recognised text. Rules are applied AFTER OCR and never look at file names.

Marking formats seen in the development set:
  A:  «ГГГГ-В######» (letter В, 6 digits) and a 9-digit sheet number, written either as one
      number or in two parts «#####-####»; parts are concatenated (rule A-sheet).
  B/C: «ГГГГ-Z#####» / «ГГГГ-V#####» (5 digits); the sheet is a 1–2 digit number written
      right after the heat on the same line: «ГГГГ-V#####-NN» (rule BC-sheet).
Only the symbol context fixes look-alike letters/digits (letter slot, digit slots); there is
no blind substitution over the whole text. If the layout is not recognised the field stays
«не распознано» and the operator fills it in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import config

DASH = r"[-–—−‐‑_]"
_LATIN_TO_CYR = {"B": "В"}  # only inside the heat letter slot: «В» is the Cyrillic letter of format A
_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "О": "0", "о": "0"})  # only inside digit slots

HEAT = re.compile(
    rf"(?<![0-9A-Za-zА-Яа-я])(20\d{{2}})\s*{DASH}?\s*([BbВвVvZz])\s*{DASH}?\s*([0-9OoОо]{{5,6}})(?![0-9])"
)
SHEET_9 = re.compile(r"(?<![0-9])(\d{9})(?![0-9])")
SHEET_5_4 = re.compile(rf"(?<![0-9])(\d{{5}})\s*{DASH}?\s*(\d{{4}})(?![0-9])")
SHEET_SHORT_AFTER_HEAT = re.compile(rf"^\s*{DASH}\s*(\d{{1,2}})(?![0-9])")


@dataclass
class Fields:
    heat: str | None
    sheet: str | None
    fmt: str | None  # "A" | "B" | "C" | None
    rule: str  # which rule produced the values (for the operator and the report)


def normalize_compare(value: str | None) -> str:
    """The only normalisation allowed before comparison: spaces, case, dash kind."""
    text = re.sub(DASH, "-", value or "")
    return re.sub(r"\s+", "", text).upper()


def _heat_from_match(match: re.Match) -> tuple[str, str] | None:
    year, letter, digits = match.group(1), match.group(2).upper(), match.group(3).translate(_DIGIT_FIX)
    letter = _LATIN_TO_CYR.get(letter, letter)
    fmt = {"В": "A", "Z": "B", "V": "C"}[letter]
    if len(digits) != (6 if fmt == "A" else 5):  # letter and digit count must agree
        return None
    return f"{year}-{letter}{digits}", fmt


def extract_fields(lines: list[str]) -> Fields:
    """Return heat and sheet number or None for what cannot be determined reliably."""
    heat = fmt = None
    heat_span: tuple[int, int, int] | None = None  # line index, start, end
    for index, line in enumerate(lines):
        for match in HEAT.finditer(line):
            parsed = _heat_from_match(match)
            if parsed:
                heat, fmt = parsed
                heat_span = (index, match.start(), match.end())
                break
        if heat:
            break
    if heat is None:
        return Fields(None, None, None, "heat-not-found")

    sheet, rule = None, "sheet-not-found"
    if fmt == "A":
        rest = [
            (line[: heat_span[1]] + " " + line[heat_span[2] :]) if i == heat_span[0] else line
            for i, line in enumerate(lines)
        ]
        for line in rest:
            found = SHEET_9.search(line)
            if found:
                sheet, rule = found.group(1), "A-sheet-9"
                break
            found = SHEET_5_4.search(line)
            if found:
                sheet, rule = found.group(1) + found.group(2), "A-sheet-5+4"
                break
    else:
        tail = SHEET_SHORT_AFTER_HEAT.search(lines[heat_span[0]][heat_span[2] :])
        if tail:
            sheet, rule = tail.group(1), "BC-sheet-after-heat"
    return Fields(heat, sheet, fmt, rule)


def display(value: str | None) -> str:
    return value if value else config.NOT_RECOGNIZED
