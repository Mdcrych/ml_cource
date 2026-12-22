"""Detector pipeline: region -> rotation -> heat/sheet rectangles -> TrOCR reading -> field check.

Weights (in the weights volume): LINES_MODEL (TrOCR), rot-model/rot.pt, region-yolo/best.pt, fields-yolo/best.pt.
Reading is free (no word lists); the year is not read or compared.  Each stage is timed.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import numpy as np

from . import config, imaging
from .engine import Line, Result, WeightsMissing
from .lines_engine import LONG_SIDE, LinesReader, _box
from .rows import grown_region
from .rules import Fields

PAD = 0.12  # relative padding around a detected rectangle (the same as in training)
HEAT_A = re.compile(r"[BВ]\s*[-–]?\s*([0-9OОo]{6})(?![0-9])")
HEAT_BC = re.compile(r"([ZV])\s*[-–]?\s*([0-9OОo]{5})(?![0-9])")
_DIGITS = str.maketrans({"O": "0", "o": "0", "О": "0", "о": "0"})


class Pipeline:
    def __init__(self, weights: Path, lines: LinesReader | None = None) -> None:
        from .fields import FieldDetector
        from .region import RegionDetector
        from .rotation import RotationModel

        needed = {"rot-model/rot.pt": weights / "rot-model" / "rot.pt", "fields-yolo/best.pt": weights / "fields-yolo" / "best.pt"}
        missing = [name for name, path in needed.items() if not path.exists()]
        if missing:
            raise WeightsMissing(f"Не найдены веса конвейера ({', '.join(missing)}) в {weights}")
        self.lines = lines or LinesReader(weights)
        self.rotation = RotationModel(needed["rot-model/rot.pt"])
        self.fields = FieldDetector(needed["fields-yolo/best.pt"])
        region = weights / "region-yolo" / "best.pt"
        self.region = RegionDetector(region) if region.exists() else None  # optional: the classical region is the fallback


def _crop(image: np.ndarray, box) -> np.ndarray:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    px, py = PAD * (x1 - x0), PAD * (y1 - y0)
    return image[max(0, int(y0 - py)):min(h, int(y1 + py)), max(0, int(x0 - px)):min(w, int(x1 + px))]


def check_fields(heat_text: str | None, sheet_text: str | None) -> Fields:
    """Pattern check of the read texts; a field that does not fit its format stays empty (the operator fills it in)."""
    heat = fmt = None
    text = re.sub(r"\s+", "", heat_text or "")
    for rx, kind in ((HEAT_A, "A"), (HEAT_BC, None)):
        m = rx.search(text)
        if m:
            if kind == "A":
                heat, fmt = "В" + m.group(1).translate(_DIGITS), "A"
            else:
                heat, fmt = m.group(1) + m.group(2).translate(_DIGITS), "B" if m.group(1) == "Z" else "C"
            break
    digits = re.sub(r"\D", "", sheet_text or "")
    sheet = None
    if fmt == "A" and len(digits) == 9:
        sheet = digits
    elif fmt in ("B", "C") and 1 <= len(digits) <= 2:
        sheet = digits
    elif fmt is None and len(digits) in (1, 2, 9):
        sheet = digits
    rule = "detector" if heat or sheet else "nothing-found"
    return Fields(heat, sheet, fmt, rule)


def recognize_pipeline(pipe: Pipeline, image: np.ndarray, params: imaging.Params) -> Result:
    started = time.perf_counter()
    timing: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        now = time.perf_counter()
        timing[name] = round(now - since, 3)
        return now

    t = started
    params.rotator = None
    if params.crop:
        working = imaging.crop_relative(image, params.crop)
        params.log.append("ручная обрезка")
    else:
        box = pipe.region.box(image) if pipe.region is not None else None
        if box is None:
            found = grown_region(image)
            box = found[0] if found else None
        if box is not None:
            x0, y0, x1, y1 = box
            working = image[y0:y1, x0:x1]
            params.log.append(f"область {x0},{y0},{x1},{y1}")
        else:
            working = image
            params.log.append("область маркировки не найдена: используется всё изображение")
    t = lap("region", t)
    found = grown_region(working)
    axis = params.angle if params.angle is not None else (found[1] if found else 0.0)
    block = imaging.rotate(working, axis % 360)
    theta = pipe.rotation.angle(imaging.enhance(block, LONG_SIDE, join=False))
    block = imaging.rotate(block, -theta)
    params.used = (axis - theta) % 360
    params.log.append(f"угол блока {params.used:.1f}°")
    grey = imaging.enhance(block, LONG_SIDE, join=False)
    t = lap("rotation", t)
    boxes = pipe.fields.boxes(grey)
    t = lap("fields", t)
    names = [n for n in ("heat", "sheet") if boxes[n]]
    prepared = grey.copy() if grey.ndim == 3 else cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    lines: list[Line] = []
    texts: dict[str, str] = {}
    if names:
        crops = [(_crop(grey, boxes[n]) if grey.ndim == 3 else cv2.cvtColor(_crop(grey, boxes[n]), cv2.COLOR_GRAY2BGR)) for n in names]
        reads = pipe.lines.read_free(pipe.lines.pixels(crops, both=False), beams=config.READ_BEAMS)
        for k, name in enumerate(names):
            text, score = reads[k]  # the crops are upright, read once
            texts[name] = text
            x0, y0, x1, y1 = boxes[name]
            cv2.rectangle(prepared, (x0, y0), (x1, y1), (0, 0, 220) if name == "heat" else (220, 120, 0), 2)
            lines.append(Line(text, float(np.exp(score)), _box([x0, x1, y0, y1])))
    t = lap("reading", t)
    fields = check_fields(texts.get("heat"), texts.get("sheet"))
    params.log.append("время по этапам, с: " + ", ".join(f"{k} {v}" for k, v in timing.items()))
    return Result(lines, fields, prepared, "pipeline", ["pipeline"], params, time.perf_counter() - started)
