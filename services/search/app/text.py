"""Normalisation of free-text nomenclature and extraction of comparable specs."""

from __future__ import annotations

import re

# Latin letters that are visually identical to Cyrillic ones; they appear inside
# grade marks such as «K52» typed with a Latin K.
_HOMOGLYPHS = str.maketrans("KkAaBCcEeHMmOoPpTXxy", "КкАаВСсЕеНМмОоРрТХху")

_ABBREVIATIONS = (
    (re.compile(r"\bбесш\w*\b"), "бесшовная"),
    (re.compile(r"\b(?:эл[\s.\-/]*св\w*|э/с)\b"), "электросварная"),
    (re.compile(r"\bобс\.?(?=\s|$)"), "обсадная"),
    (re.compile(r"\bнасосно[\s-]*компрессорн\w*\b"), "нкт"),
    (re.compile(r"\bгр\.\s*(?=\d)"), "группа "),
)
_SIZE_SEP = re.compile(r"(?<=\d)\s*[xх×*]\s*(?=\d)")
_DECIMAL = re.compile(r"(?<=\d),(?=\d)")
_EQUIVALENT = re.compile(r"\bили\s+эквивалент\w*")


def normalize(value: object) -> str:
    """Lower-case, unify size separators/decimal marks, expand known abbreviations.

    Numbers, steel grades, standards and coatings are preserved: only separators
    and spelling variants are unified.
    """
    text = str(value).replace("\xa0", " ").replace("ё", "е").replace("Ё", "Е")
    text = re.sub(r"\b([KkКк])\s?(\d{2})\b", lambda m: "К" + m.group(2), text)
    text = text.translate(_HOMOGLYPHS) if re.search(r"[А-Яа-я]", text) else text
    text = text.casefold()
    text = _DECIMAL.sub(".", text)
    text = _SIZE_SEP.sub("x", text)
    for pattern, replacement in _ABBREVIATIONS:
        text = pattern.sub(replacement, text)
    text = re.sub(r"[^\w.]+", " ", text, flags=re.UNICODE)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def group_key(value: object) -> str:
    """Key under which re-phrasings of one need are merged (order/«или эквивалент» ignored)."""
    text = _EQUIVALENT.sub(" ", normalize(value))
    return " ".join(sorted(set(text.split())))


# ---------------------------------------------------------------- specs

_NUM = r"\d{1,4}(?:[.,]\d{1,2})?"
_SIZE = re.compile(rf"(?<![\d.,])({_NUM})\s*[xхXХ×*]\s*({_NUM})(?![\d])")
_STEEL = re.compile(
    r"(?<![\w])(?:[КKk]\s?\d{2}"
    r"|\d{2}Г[А-Я0-9]{0,4}"          # 09Г2С, 17Г1С, 10Г2ФБЮ
    r"|\d{2}[ХХ](?:[А-Я][А-Я0-9]{0,3})?)"  # 40Х, 30ХГМА, 18ХМФБ (но не «108Х6» — это размер)
    r"(?![\w])"
)
_GROUP = re.compile(
    r"(?<![\wА-я])(?:[КKk]\s?\d{2}|\d{2}Г[А-Я0-9]{0,4}|\d{2}[ХХ](?:[А-Я][А-Я0-9]{0,3})?)(?![\wА-я])|"
    r"(?<=\d)[-\s]((?:[ДЕЛДЕЛ])[сС]?)(?![А-Яа-яA-Za-z0-9])"
)
_COATING_OUT = re.compile(r"наружн\w*\s+(?:[\w-]+\s+){0,4}?покрыт", re.I)
_COATING_IN = re.compile(r"внутренн\w*\s+(?:[\w-]+\s+){0,4}?покрыт", re.I)
# параметры, названные словами, а не парой «диаметр x стенка»
_EXPLICIT_DIAMETER = re.compile(rf"диаметр\w*\s*[:=]?\s*({_NUM})(?![\dxхXХ×*])", re.I)
_EXPLICIT_WALL = re.compile(rf"стен\w*\s*[:=]?\s*({_NUM})(?![\d])", re.I)
UNKNOWN = "не определено"


def _num(value: str) -> str:
    number = float(value.replace(",", "."))
    return f"{number:g}"


def extract_specs(text: str) -> dict[str, str]:
    """Return diameter, wall thickness, steel and coating, or «не определено».

    A value is reported only if it is stated unambiguously: if the text yields
    several different values for one parameter it is treated as undetermined.
    """
    src = str(text)
    sizes = {(_num(d), _num(w)) for d, w in _SIZE.findall(src)}
    sizes = {(d, w) for d, w in sizes if 20 <= float(d) <= 1500 and 0.5 <= float(w) <= 60}
    diameter, wall = next(iter(sizes)) if len(sizes) == 1 else (UNKNOWN, UNKNOWN)
    if diameter == UNKNOWN:  # «диаметр 219» без парной стенки
        named = {_num(m.group(1)) for m in _EXPLICIT_DIAMETER.finditer(src)}
        named = {d for d in named if 20 <= float(d) <= 1500}
        diameter = next(iter(named)) if len(named) == 1 else UNKNOWN
    if wall == UNKNOWN:  # «стенка 8» отдельными словами
        named = {_num(m.group(1)) for m in _EXPLICIT_WALL.finditer(src)}
        named = {w for w in named if 0.5 <= float(w) <= 60}
        wall = next(iter(named)) if len(named) == 1 else UNKNOWN

    grades = set()
    for match in _GROUP.finditer(src):
        token = match.group(1) or match.group(0)
        token = re.sub(r"\s", "", token.upper() if token.isascii() else token)
        token = token.translate(_HOMOGLYPHS) if token[:1] in "Kk" else token
        grades.add(token.upper().replace("K", "К") if re.fullmatch(r"[Kk]\d{2}", token) else token)
    steel = next(iter(grades)) if len(grades) == 1 else UNKNOWN

    out, inner = bool(_COATING_OUT.search(src)), bool(_COATING_IN.search(src))
    coating = {
        (True, True): "наружное и внутреннее",
        (True, False): "наружное",
        (False, True): "внутреннее",
    }.get((out, inner), UNKNOWN)
    return {"diameter": diameter, "wall": wall, "steel": steel, "coating": coating}


SPEC_LABELS = {
    "diameter": "Диаметр, мм",
    "wall": "Толщина стенки, мм",
    "steel": "Марка / группа прочности",
    "coating": "Покрытие",
}


def compare_specs(query: dict[str, str], candidate: dict[str, str]) -> list[dict[str, str]]:
    """Side-by-side comparison; never forbids a candidate, only flags differences."""
    rows = []
    for key, label in SPEC_LABELS.items():
        q, c = query[key], candidate[key]
        if q == UNKNOWN or c == UNKNOWN:
            status = "unknown"
        else:
            status = "match" if q == c else "differ"
        rows.append({"field": key, "label": label, "query": q, "candidate": c, "status": status})
    return rows
