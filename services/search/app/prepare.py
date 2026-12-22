"""One-off data preparation: workbooks -> catalog, query groups, split, cleaning log.

The source workbooks are only read. Everything is written to the artifacts volume.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pandas as pd

from . import config
from .text import extract_specs, group_key, normalize

# Cells may hold several alternative names glued by «или Труба…» or directly «2019Труба…».
_SPLIT = re.compile(
    r"\s*(?:\bили\s+)?(?=Труба\s+(?:бесшовная|электросварная|обсадная|НКТ|насосно|для)\b)"
)
_MIN_ITEM_LEN = 12


class DataError(Exception):
    """User-facing problem with the source data."""


def read_rows(data_dir: Path) -> list[dict]:
    books = sorted(data_dir.glob("*.xlsx"))
    if not books:
        raise DataError(f"В каталоге {data_dir} нет файлов .xlsx с исходными данными")
    rows: list[dict] = []
    for book in books:
        try:
            excel = pd.ExcelFile(book)
        except Exception as error:  # noqa: BLE001 - surfaced to the user as is
            raise DataError(f"Не удалось прочитать файл {book.name}: {error}") from error
        for sheet in config.SHEETS:
            if sheet not in excel.sheet_names:
                raise DataError(f"В файле {book.name} нет листа «{sheet}»")
            frame = excel.parse(sheet, dtype=str)
            missing = {config.QUERY_COLUMN, config.REPLACEMENT_COLUMN} - set(frame.columns)
            if missing:
                raise DataError(f"На листе «{sheet}» ({book.name}) нет столбцов: {sorted(missing)}")
            for index, record in frame.iterrows():
                rows.append(
                    {
                        "file": book.name,
                        "sheet": sheet,
                        "row": int(index) + 2,  # Excel row: header is row 1
                        "query": record[config.QUERY_COLUMN],
                        "replacement": record[config.REPLACEMENT_COLUMN],
                    }
                )
    return rows


def _clean(value: object) -> str:
    return re.sub(r"[ \t]+", " ", str(value)).strip(" \n\t,;")


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or not str(value).strip()


def split_replacements(cell: str) -> list[str]:
    parts = [_clean(part) for part in _SPLIT.split(cell)]
    parts = [part for part in parts if part]
    # tiny fragments are tails of the previous alternative, not separate products
    merged: list[str] = []
    for part in parts:
        if merged and len(part) < _MIN_ITEM_LEN:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def prepare(data_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(data_dir)
    log: list[dict] = []
    source_rows = len(rows)

    catalog: dict[str, dict] = {}  # normalised text -> entry
    pairs: list[dict] = []  # one per usable source row
    for item in rows:
        where = {k: item[k] for k in ("file", "sheet", "row")}
        if _is_blank(item["query"]) or _is_blank(item["replacement"]):
            log.append({**where, "decision": "excluded", "reason": "пустое поле запроса или замены"})
            continue
        query = _clean(item["query"])
        alternatives = split_replacements(str(item["replacement"]))
        if len(alternatives) > 1:
            log.append(
                {
                    **where,
                    "decision": "split",
                    "reason": f"ячейка «Замены» разделена на {len(alternatives)} позиции по правилу «или Труба…»",
                }
            )
        ids = []
        for text in alternatives:
            key = normalize(text)
            if len(key) < 5:
                log.append({**where, "decision": "excluded", "reason": f"служебная запись: {text!r}"})
                continue
            entry = catalog.setdefault(
                key, {"name": text, "normalized": key, "sources": []}
            )
            entry["sources"].append(where)
            ids.append(key)
        if not ids:
            continue
        pairs.append({**where, "query": query, "keys": ids})

    keys_sorted = sorted(catalog)
    for number, key in enumerate(keys_sorted, start=1):
        catalog[key]["id"] = f"C{number:05d}"
        catalog[key]["specs"] = extract_specs(catalog[key]["name"])

    # --- groups: re-phrasings of one need are merged; answers are united
    groups: dict[str, dict] = {}
    for pair in pairs:
        key = group_key(pair["query"])
        group = groups.setdefault(key, {"queries": [], "answers": set(), "sources": []})
        group["queries"].append(pair["query"])
        group["answers"].update(catalog[k]["id"] for k in pair["keys"])
        group["sources"].append({k: pair[k] for k in ("file", "sheet", "row")})
    ordered = sorted(groups)
    group_records = []
    for number, key in enumerate(ordered, start=1):
        group = groups[key]
        queries = sorted(set(group["queries"]), key=lambda q: (len(q), q))
        group_records.append(
            {
                "group_id": f"G{number:04d}",
                "representative": queries[0],  # fixed rule: shortest, then alphabetical
                "variants": queries,
                "answer_ids": sorted(group["answers"]),
                "sources": group["sources"],
            }
        )

    # --- 60/20/20 split by group with a fixed seed
    shuffled = [g["group_id"] for g in group_records]
    random.Random(config.SEED).shuffle(shuffled)
    n = len(shuffled)
    n_dev, n_val = round(n * config.SPLIT_RATIOS[0]), round(n * config.SPLIT_RATIOS[1])
    part_of = {}
    for position, group_id in enumerate(shuffled):
        part_of[group_id] = "dev" if position < n_dev else "val" if position < n_dev + n_val else "test"
    for record in group_records:
        record["split"] = part_of[record["group_id"]]
    counts = {p: sum(1 for v in part_of.values() if v == p) for p in ("dev", "val", "test")}
    if counts["test"] < config.MIN_TEST_GROUPS:
        raise DataError(
            f"В тесте {counts['test']} групп, требуется не менее {config.MIN_TEST_GROUPS}: "
            "пересмотрите объём разметки до эксперимента"
        )

    catalog_list = [catalog[k] for k in keys_sorted]
    (out_dir / "catalog.json").write_text(
        json.dumps(catalog_list, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out_dir / "groups.json").write_text(
        json.dumps(group_records, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    pd.DataFrame(log).to_csv(out_dir / "cleaning_log.csv", index=False, encoding="utf-8-sig")
    summary = {
        "seed": config.SEED,
        "source_rows_all_sheets": source_rows,
        "usable_rows": len(pairs),
        "catalog_size": len(catalog_list),
        "groups": n,
        "split_groups": counts,
        "excluded_or_split_log_entries": len(log),
    }
    (out_dir / "prepare_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
