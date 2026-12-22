"""EasyOCR wrapper and the recognition pipeline (preparation -> OCR -> field rules)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from . import config
from .imaging import Params, candidates
from .rules import Fields, extract_fields

# characters that can occur in the target fields; the same list is used by both modes
ALLOWLIST = "0123456789-BВVZ"


class WeightsMissing(Exception):
    """EasyOCR weights are absent: the service must not download them on request."""


@dataclass
class Line:
    text: str
    confidence: float
    box: list[list[int]]


class Reader(Protocol):
    def read(self, image: np.ndarray) -> list[Line]: ...


class EasyOcrReader:
    def __init__(self, weights: Path) -> None:
        missing = [name for name in config.REQUIRED_WEIGHTS if not (weights / name).exists()]
        if missing:
            raise WeightsMissing(
                f"Не найдены веса EasyOCR ({', '.join(missing)}) в {weights}. "
                "Получите их командой `fetch-weights` при подготовке поставки"
            )
        import easyocr  # imported late: heavy

        self._reader = easyocr.Reader(
            config.LANGUAGES, gpu=False, model_storage_directory=str(weights),
            user_network_directory=str(weights), download_enabled=False, verbose=False,
        )  # fmt: skip

    def read(self, image: np.ndarray) -> list[Line]:
        rows = self._reader.readtext(image, detail=1, paragraph=False, allowlist=ALLOWLIST)
        return [
            Line(str(text), float(conf), [[int(x), int(y)] for x, y in box]) for box, text, conf in rows
        ]


@dataclass
class Result:
    lines: list[Line]
    fields: Fields
    prepared: np.ndarray
    attempt: str
    attempts: list[str]
    params: Params
    seconds: float


def _score(lines: list[Line], fields: Fields) -> tuple:
    mean = float(np.mean([l.confidence for l in lines])) if lines else 0.0
    return (fields.heat is not None, fields.sheet is not None, mean)


def recognize(reader: Reader, image: np.ndarray, params: Params) -> Result:
    """Run the selected mode. In automatic orientation search stop at the first complete answer."""
    started = time.perf_counter()
    best = None
    tried: list[str] = []
    for name, prepared in candidates(image, params):
        tried.append(name)
        lines = reader.read(prepared)
        fields = extract_fields([l.text for l in lines])
        current = (_score(lines, fields), lines, fields, prepared, name)
        if best is None or current[0] > best[0]:
            best = current
        if fields.heat and fields.sheet:
            break
    _, lines, fields, prepared, name = best
    return Result(lines, fields, prepared, name, tried, params, time.perf_counter() - started)
