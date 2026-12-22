"""Batch evaluation over the saved sample: both modes, same photos, same rules."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import pandas as pd

from . import __version__, config
from .dataset import DatasetError, load_labels
from .engine import Reader, recognize
from .imaging import ImageError, Params, decode
from .metrics import aggregate


def environment_info() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "cpu_count": os.cpu_count(), "image_version": config.image_version(),
            "app_version": __version__, "python": platform.python_version()}  # fmt: skip


def peak_memory_mb() -> float | None:
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB
    except ImportError:  # Windows: not measured
        return None


def run_mode(reader: Reader, rows: pd.DataFrame, data_dir: Path, mode: str) -> tuple[list[dict], float]:
    out, started = [], time.perf_counter()
    for row in rows.itertuples():
        record = {
            "file": row.file,
            "heat_ref": row.heat, "sheet_ref": row.sheet,
            "heat_readable": row.heat_readable == "1", "sheet_readable": row.sheet_readable == "1",
            "heat_auto": "", "sheet_auto": "", "raw_text": "", "rule": "", "attempt": "",
            "failed": False, "error": "", "seconds": None,
        }  # fmt: skip
        try:
            t0 = time.perf_counter()
            image = decode((data_dir / row.file).read_bytes())
            result = recognize(reader, image, Params(mode=mode))
            record["seconds"] = time.perf_counter() - t0  # from accepted bytes to the answer
            record.update(
                heat_auto=result.fields.heat or "", sheet_auto=result.fields.sheet or "",
                raw_text=" | ".join(l.text for l in result.lines), rule=result.fields.rule,
                attempt=" > ".join(result.attempts),
            )  # fmt: skip
        except (ImageError, OSError, RuntimeError, ValueError) as error:
            record.update(failed=True, error=str(error))
        out.append(record)
    return out, time.perf_counter() - started


def evaluate(reader: Reader, artifacts: Path, data_dir: Path, split: str, modes: list[str], force: bool = False) -> dict:
    if split not in {"dev", "test"}:
        raise DatasetError("split должен быть dev или test")
    report_path = artifacts / "reports" / f"{split}_metrics.json"
    if split == "test" and report_path.exists() and not force:
        raise DatasetError(
            "Итоговый тест уже выполнялся; повторный прогон делает тест зависимым "
            "(используйте --force и зафиксируйте это в отчёте)"
        )
    labels = load_labels(artifacts)
    rows = labels[labels["split"] == split]
    unlabeled = rows[(rows["heat_readable"] == "") | (rows["sheet_readable"] == "")]
    if rows.empty or len(unlabeled):
        raise DatasetError(f"Часть «{split}» не размечена: пропущено {len(unlabeled) or len(rows)} фото")
    (artifacts / "reports").mkdir(parents=True, exist_ok=True)
    source_path = artifacts / "label_source.json"
    label_source = json.loads(source_path.read_text(encoding="utf-8")) if source_path.exists() else {
        "kind": "manual_image_annotation"
    }
    report: dict = {"split": split, "label_source": label_source, "modes": {}, "environment": environment_info()}
    total = 0.0
    for mode in modes:
        records, seconds = run_mode(reader, rows, data_dir, mode)
        total += seconds
        pd.DataFrame(records).to_csv(artifacts / "reports" / f"{split}_{mode}.csv", index=False, encoding="utf-8-sig")
        metrics = aggregate(records)
        metrics["total_seconds"] = round(seconds, 1)
        metrics["within_time_limit_120min"] = seconds <= 120 * 60
        report["modes"][mode] = metrics
    report["total_seconds_all_modes"] = round(total, 1)
    report["within_time_limit_240min"] = total <= 240 * 60
    report["peak_memory_mb"] = peak_memory_mb()
    if split == "dev" and len(modes) > 1:
        best = max(modes, key=lambda m: (report["modes"][m]["pair_exact_among_readable"], -report["modes"][m]["CER"]))
        report["selected_mode"] = best
        (artifacts / "mode.json").write_text(json.dumps({"mode": best, "chosen_on": "dev"}), encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
