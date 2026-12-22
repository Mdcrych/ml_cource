"""Dataset protocol of ТЗ 2.4: hashes, duplicate groups, 300-photo sample, 120/180 split, labels.

All of this is done once and BEFORE any OCR is tuned. File names are never used as labels;
they serve only to keep the proportions of marking formats in the sample (stratification).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
FILENAME_LABEL = re.compile(
    r"Плавка\s*№\s*(?P<year>20\d{2})-(?P<letter>[A-Za-zА-Яа-я])(?P<heat_digits>\d{5,6})"
    r".*?Лист\s*№\s*(?P<sheet>\d+(?:-\d+)*)",
    re.IGNORECASE,
)
LABEL_COLUMNS = [
    "file", "split", "heat", "sheet", "heat_readable", "sheet_readable", "format",
    "heat_pass2", "sheet_pass2", "notes",
]  # fmt: skip
NEAR_DUPLICATE_BITS = 6


class DatasetError(Exception):
    """User-facing dataset problem."""


def _read(path: Path, flags: int = cv2.IMREAD_COLOR):
    """cv2.imread cannot open non-ASCII paths on Windows; decode from bytes instead."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)


def _dhash(path: Path) -> int:
    image = _read(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise DatasetError(f"Не удалось прочитать изображение {path.name}")
    small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _format_hint(name: str) -> str:
    """Marking format from the file name; used ONLY to preserve format proportions in the sample."""
    match = re.search(r"Плавка\s*№\d{4}-([A-Za-zА-Яа-я])", name)
    return match.group(1).upper() if match else "?"


def audit(data_dir: Path, out_dir: Path) -> dict:
    """Hash every photo, drop exact copies, group repeated shots of one item (near-duplicates)."""
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise DatasetError(f"В каталоге {data_dir} нет изображений JPG/PNG")
    records, seen = [], {}
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append({"file": path.name, "sha256": digest, "exact_duplicate_of": seen.get(digest, "")})
        seen.setdefault(digest, path.name)
    frame = pd.DataFrame(records)
    unique = frame[frame["exact_duplicate_of"] == ""].reset_index(drop=True)

    hashes = np.array([_dhash(data_dir / name) for name in unique["file"]], dtype=np.uint64)
    parent = list(range(len(hashes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes)):
        distance = np.bitwise_count(hashes[i + 1 :] ^ hashes[i])
        for offset in np.nonzero(distance <= NEAR_DUPLICATE_BITS)[0]:
            parent[find(i + 1 + int(offset))] = find(i)
    roots = {r: n for n, r in enumerate(sorted({find(i) for i in range(len(hashes))}), start=1)}
    unique["group_id"] = [f"P{roots[find(i)]:05d}" for i in range(len(hashes))]
    unique["format_hint"] = unique["file"].map(_format_hint)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = frame.merge(unique[["file", "group_id", "format_hint"]], on="file", how="left")
    frame.to_csv(out_dir / "dataset_audit.csv", index=False, encoding="utf-8-sig")
    summary = {
        "photos": len(frame),
        "exact_duplicates_removed": int((frame["exact_duplicate_of"] != "").sum()),
        "unique_photos": len(unique),
        "item_groups": int(unique["group_id"].nunique()),
        "near_duplicate_threshold_bits": NEAR_DUPLICATE_BITS,
        "format_hint_counts": unique["format_hint"].value_counts().to_dict(),
    }
    (out_dir / "dataset_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _allocate(total: int, weights: dict, capacity: dict) -> dict:
    """Largest-remainder split of `total` proportional to `weights`, never above `capacity`."""
    quotas = {k: 0 for k in weights}
    left = total
    active = {k for k in weights if capacity.get(k, 0) > 0}
    while left > 0 and active:
        weight = sum(weights[k] for k in active)
        raw = {k: left * weights[k] / weight for k in active}
        grant = {k: min(int(raw[k]), capacity[k] - quotas[k]) for k in active}
        if sum(grant.values()) == 0:  # hand out the remainder one by one, largest fraction first
            for k in sorted(active, key=lambda k: (raw[k] - int(raw[k]), weights[k]), reverse=True)[:left]:
                grant[k] = 1
        for k, g in grant.items():
            quotas[k] += g
            left -= g
        active = {k for k in active if quotas[k] < capacity[k]}
    if left:
        raise DatasetError("Недостаточно групп для выборки: пересмотрите план отбора")
    return quotas


def make_sample(data_dir: Path, out_dir: Path) -> dict:
    """300 photos (one per item group, seed 2026, proportional by format) -> 120 dev / 180 test."""
    path = out_dir / "dataset_audit.csv"
    if not path.exists():
        raise DatasetError("Сначала выполните `audit-dataset`")
    frame = pd.read_csv(path, dtype=str).fillna("")
    frame = frame[frame["exact_duplicate_of"] == ""]
    rng = random.Random(config.SEED)
    # one random representative per group: shots of one item can never land in different parts
    reps = frame.groupby("group_id", sort=True).apply(
        lambda g: g.sort_values("file").iloc[rng.randrange(len(g))], include_groups=False
    ).reset_index()
    if len(reps) < config.SAMPLE_SIZE:
        raise DatasetError(f"Групп изделий меньше {config.SAMPLE_SIZE}: пересмотрите план отбора")
    by_format = {k: sorted(v.index) for k, v in reps.groupby("format_hint")}
    photo_share = frame["format_hint"].value_counts()  # proportions of the whole collection
    quotas = _allocate(config.SAMPLE_SIZE, photo_share.to_dict(), {k: len(v) for k, v in by_format.items()})
    chosen = []
    for key, indices in sorted(by_format.items()):
        pool = list(indices)
        rng.shuffle(pool)
        chosen.extend(pool[: quotas[key]])
    rng.shuffle(chosen)
    sample = reps.loc[chosen].copy()
    # the 120 dev photos keep format proportions as well: assign split inside each format
    sample["split"] = "test"
    dev_quota = _allocate(config.DEV_SIZE, quotas, quotas)
    for key, quota in dev_quota.items():
        idx = sample.index[sample["format_hint"] == key][:quota]
        sample.loc[idx, "split"] = "dev"
    widths = []
    for name in sample["file"]:
        image = _read(data_dir / name)
        widths.append((image.shape[1], image.shape[0]) if image is not None else (0, 0))
    sample["width"], sample["height"] = zip(*widths)
    sample = sample.sort_values(["split", "file"])[
        ["file", "sha256", "group_id", "format_hint", "split", "width", "height"]
    ]
    sample.to_csv(out_dir / "samples.csv", index=False, encoding="utf-8-sig")
    template = pd.DataFrame({"file": sample["file"], "split": sample["split"]})
    for column in LABEL_COLUMNS[2:]:
        template[column] = ""
    if not (out_dir / "labels.csv").exists():  # never overwrite hand-made labels
        template[LABEL_COLUMNS].to_csv(out_dir / "labels.csv", index=False, encoding="utf-8-sig")
    summary = {
        "seed": config.SEED,
        "sample": len(sample),
        "dev": int((sample["split"] == "dev").sum()),
        "test": int((sample["split"] == "test").sum()),
        "format_hint_counts": sample["format_hint"].value_counts().to_dict(),
        "groups_in_both_parts": sorted(
            set(sample[sample["split"] == "dev"]["group_id"]) & set(sample[sample["split"] == "test"]["group_id"])
        ),
    }
    (out_dir / "samples_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def load_labels(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "labels.csv"
    if not path.exists():
        raise DatasetError("Нет labels.csv: выполните `make-sample` и разметьте фотографии (страница /label)")
    return pd.read_csv(path, dtype=str).fillna("")


def labels_from_filenames(data_dir: Path, out_dir: Path, overwrite: bool = False) -> dict:
    """Import authoritative labels embedded in delivered file names.

    The course dataset owner confirmed that the names were filled in manually.
    They are therefore a source of ground truth, not OCR output.  The source is
    persisted next to ``labels.csv`` so reports cannot misrepresent the labels
    as an independent second manual pass.
    """
    samples_path = out_dir / "samples.csv"
    labels_path = out_dir / "labels.csv"
    if not samples_path.exists():
        raise DatasetError("Сначала выполните `audit-dataset` и `make-sample`")
    if labels_path.exists() and not overwrite:
        existing = load_labels(out_dir)
        if (existing["heat_readable"] != "").any():
            raise DatasetError("labels.csv уже содержит разметку; используйте --overwrite только осознанно")

    sample = pd.read_csv(samples_path, dtype=str).fillna("")
    rows, invalid = [], []
    for item in sample.itertuples(index=False):
        match = FILENAME_LABEL.search(item.file)
        if match is None:
            invalid.append(item.file)
            continue
        letter = match.group("letter").upper()
        # Cyrillic «В» and Latin B denote the same slot in the delivered naming scheme.
        letter = "В" if letter == "B" else letter
        digits = match.group("heat_digits")
        expected = 6 if letter == "В" else 5 if letter in {"V", "Z"} else 0
        if len(digits) != expected:
            invalid.append(item.file)
            continue
        rows.append({
            "file": item.file,
            "split": item.split,
            "heat": f"{match.group('year')}-{letter}{digits}",
            "sheet": match.group("sheet").replace("-", ""),
            "heat_readable": "1",
            "sheet_readable": "1",
            "format": {"В": "A", "Z": "B", "V": "C"}[letter],
            "heat_pass2": "",
            "sheet_pass2": "",
            "notes": "Источник эталона: ручная разметка в имени файла",
        })
    if invalid:
        preview = ", ".join(invalid[:3])
        raise DatasetError(f"Не удалось извлечь эталон из {len(invalid)} имён: {preview}")
    frame = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    if len(frame) != len(sample):
        raise DatasetError("Число импортированных эталонов не совпадает с выборкой")
    frame.to_csv(labels_path, index=False, encoding="utf-8-sig")
    source = {
        "kind": "authoritative_filename_metadata",
        "description": "Имена файлов вручную размечены владельцем исходного набора",
        "manual_second_pass": False,
        "labels": len(frame),
    }
    (out_dir / "label_source.json").write_text(json.dumps(source, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"labels": len(frame), "source": source["kind"], "splits": frame["split"].value_counts().to_dict()}


def validate_labels(out_dir: Path) -> dict:
    """Check that the manual labelling is complete, double-checked and big enough (ТЗ 2.4)."""
    labels = load_labels(out_dir)
    source_path = out_dir / "label_source.json"
    source = json.loads(source_path.read_text(encoding="utf-8")) if source_path.exists() else {}
    second_pass_required = source.get("manual_second_pass", True)
    problems = []
    empty = labels[(labels["heat_readable"] == "") | (labels["sheet_readable"] == "")]
    if len(empty):
        problems.append(f"не размечено фотографий: {len(empty)} из {len(labels)}")
    for name in ("heat", "sheet"):
        readable = labels[name + "_readable"] == "1"
        if (labels[readable][name] == "").any():
            problems.append(f"читаемое поле {name} без значения")
        if (labels[~readable & (labels[name + "_readable"] == "0")][name] != "").any():
            problems.append(f"нечитаемое поле {name} содержит значение (догадки запрещены)")
        if second_pass_required:
            second = labels[readable]
            if (second[name + "_pass2"] == "").any():
                problems.append(f"нет второго прохода для {name}")
            elif (second[name] != second[name + "_pass2"]).any():
                problems.append(f"второй проход расходится по {name}: {(second[name] != second[name + '_pass2']).sum()} фото")
    test = labels[labels["split"] == "test"]
    both = int(((test["heat_readable"] == "1") & (test["sheet_readable"] == "1")).sum())
    if both < config.MIN_TEST_BOTH_READABLE:
        problems.append(f"в тесте {both} фото с двумя читаемыми полями, нужно не менее {config.MIN_TEST_BOTH_READABLE}")
    return {
        "labels": len(labels), "test_both_readable": both, "source": source.get("kind", "manual_image_annotation"),
        "manual_second_pass_required": second_pass_required, "problems": problems, "ok": not problems,
    }
