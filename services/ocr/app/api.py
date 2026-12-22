"""HTTP API + web UI of the marking reader."""

from __future__ import annotations

import base64
import csv
import io
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from . import __version__, config
from .dataset import DatasetError, LABEL_COLUMNS, load_labels
from .engine import EasyOcrReader, Reader, WeightsMissing, recognize
from .lines_engine import LinesReader, recognize_lines
from .pipeline import Pipeline, recognize_pipeline
from .annotate import register as register_annotation
from .imaging import ImageError, Params, decode, encode_jpeg
from .rules import display

log = logging.getLogger("markocr")
# columns as the operator/manager reads them; the automatic answer stays next to the final one
CSV_COLUMNS = [
    "№ записи", "Имя файла", "Плавка (распознано)", "Лист (распознано)",
    "Плавка (итог)", "Лист (итог)", "Подтверждено", "Режим", "Область (crop)",
    "Угол", "Ориентация", "Создано (UTC)", "Обновлено (UTC)",
]  # fmt: skip
_CSV_SOURCE_COLUMNS = [
    "record_id", "file_name", "auto_heat", "auto_sheet", "heat", "sheet", "confirmed",
    "mode", "crop", "angle", "orientation_used", "created_utc", "updated_utc",
]  # fmt: skip


class Confirm(BaseModel):
    record_id: str
    heat: str
    sheet: str
    confirmed: bool = False


class LabelItem(BaseModel):
    file: str
    pass_no: int = 1
    heat: str = ""
    sheet: str = ""
    heat_readable: bool = True
    sheet_readable: bool = True
    format: str = ""
    notes: str = ""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_mode(artifacts: Path, lines_ready: bool = False, pipeline_ready: bool = False) -> str:
    if pipeline_ready:  # detectors + TrOCR: the best mode on the test split (see reports/ocr/report.html)
        return "pipeline"
    if lines_ready:  # the fine-tuned reader is the best mode on the test split (see reports/ocr/lines-abc)
        return "lines"
    try:
        return json.loads((artifacts / "mode.json").read_text(encoding="utf-8"))["mode"]
    except (OSError, ValueError, KeyError):
        return "prepared"


def create_app(
    artifacts: Path | None = None, data_dir: Path | None = None, weights: Path | None = None,
    reader: Reader | None = None,
) -> FastAPI:
    artifacts = artifacts or config.artifacts_dir()
    data_dir = data_dir or config.data_dir()
    weights = weights or config.weights_dir()
    app = FastAPI(title="Считывание маркировки", version=__version__)
    state: dict = {"reader": reader, "error": None, "lines": None, "lines_error": None, "pipeline": None, "pipeline_error": None}
    if reader is None:
        try:
            state["lines"] = LinesReader(weights)
            log.info("TrOCR row reader loaded on %s", state["lines"].device)
        except WeightsMissing as error:
            state["lines_error"] = str(error)
            log.warning("Row reader not available: %s", error)
        except Exception as error:  # noqa: BLE001
            state["lines_error"] = f"Ошибка загрузки модели чтения строк: {error}"
            log.exception("Row reader load failed")
        if state["lines"] is not None:
            try:
                state["pipeline"] = Pipeline(weights, state["lines"])
                log.info("Detector pipeline loaded")
            except WeightsMissing as error:
                state["pipeline_error"] = str(error)
                log.warning("Detector pipeline not available: %s", error)
            except Exception as error:  # noqa: BLE001
                state["pipeline_error"] = f"Ошибка загрузки конвейера детекторов: {error}"
                log.exception("Pipeline load failed")
    if reader is None:
        try:
            state["reader"] = EasyOcrReader(weights)  # loaded once per process
            log.info("OCR model loaded")
        except WeightsMissing as error:
            state["error"] = str(error)
            log.log(logging.WARNING if state["lines"] else logging.ERROR, "EasyOCR is not available: %s", error)
        except Exception as error:  # noqa: BLE001
            state["error"] = f"Ошибка загрузки OCR-модели: {error}"
            log.exception("Model load failed")
    records_dir = artifacts / "records"
    register_annotation(app, state, data_dir, artifacts)

    def not_ready(mode: str | None = None) -> JSONResponse:
        detail = (state["pipeline_error"] or state["lines_error"]) if mode == "pipeline" else (state["lines_error"] if mode in config.LINES_MODES else state["error"])
        return JSONResponse({"detail": detail or state["error"]}, status_code=503)

    def unavailable(mode: str) -> bool:
        """The reader needed by the mode is missing."""
        if mode == "pipeline":
            return state["pipeline"] is None
        return state["lines"] is None if mode in config.LINES_MODES else state["reader"] is None

    @app.exception_handler(ImageError)
    async def image_error(_, error: ImageError) -> JSONResponse:
        log.warning("image rejected: %s", error)
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    @app.exception_handler(DatasetError)
    async def dataset_error(_, error: DatasetError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/health")
    def health():
        if state["error"] and state["lines"] is None:
            return not_ready()
        modes = ([] if state["reader"] is None else list(config.MODES)) + [m for m in config.LINES_MODES if (state["pipeline"] if m == "pipeline" else state["lines"])]
        return {"status": "ok", "default_mode": default_mode(artifacts, state["lines"] is not None, state["pipeline"] is not None), "modes": modes, "version": __version__}

    # ------------------------------------------------------------ recognition
    @app.post("/v1/recognize")
    async def recognize_endpoint(
        file: UploadFile = File(...), mode: str | None = Form(None), crop: str | None = Form(None),
        angle: float | None = Form(None),
    ):
        if state["error"] and state["lines"] is None:
            return not_ready()
        mode = mode or default_mode(artifacts, state["lines"] is not None, state["pipeline"] is not None)
        if mode not in config.MODES + config.LINES_MODES:
            raise ImageError(f"Неизвестный режим: {mode}")
        if unavailable(mode):
            return not_ready(mode)
        box = None
        if crop:
            try:
                box = tuple(float(v) for v in crop.split(","))
                assert len(box) == 4
            except (ValueError, AssertionError) as error:
                raise ImageError("Область обрезки: четыре числа x0,y0,x1,y1 от 0 до 1") from error
        data = await file.read()
        image = decode(data)  # size/format validation happens here, before any heavy work
        params = Params(mode=mode, crop=box, angle=angle)
        if mode == "pipeline":
            result = await run_in_threadpool(recognize_pipeline, state["pipeline"], image, params)
        elif mode in config.LINES_MODES:
            result = await run_in_threadpool(recognize_lines, state["lines"], image, params)
        else:
            result = recognize(state["reader"], image, params)
        record_id = uuid.uuid4().hex[:12]
        record = {
            "record_id": record_id, "file_name": file.filename or "", "created_utc": _now(),
            "updated_utc": _now(), "auto_heat": result.fields.heat or "", "auto_sheet": result.fields.sheet or "",
            "heat": result.fields.heat or "", "sheet": result.fields.sheet or "", "confirmed": False,
            "params": params.as_dict(), "orientation_used": result.attempt, "rule": result.fields.rule,
            "lines": [{"text": l.text, "confidence": round(l.confidence, 3)} for l in result.lines],
        }
        records_dir.mkdir(parents=True, exist_ok=True)
        (records_dir / f"{record_id}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        message = None
        if not result.lines:
            message = "Текст на изображении не найден"
        elif not (result.fields.heat or result.fields.sheet):
            message = "Поля не распознаны: проверьте строки ниже и заполните номера вручную"
        return {
            **record,
            "heat_display": display(result.fields.heat), "sheet_display": display(result.fields.sheet),
            "size": [int(image.shape[1]), int(image.shape[0])],
            "prepared_image": "data:image/jpeg;base64," + base64.b64encode(encode_jpeg(result.prepared)).decode(),
            "preparation_log": params.log, "seconds": round(result.seconds, 2), "message": message,
        }

    def _load(record_id: str) -> tuple[Path, dict]:
        if not record_id.isalnum():
            raise ImageError("Неверный идентификатор записи")
        path = records_dir / f"{record_id}.json"
        if not path.exists():
            raise ImageError("Запись не найдена", 404)
        return path, json.loads(path.read_text(encoding="utf-8"))

    @app.post("/v1/confirm")
    def confirm(body: Confirm):
        """Operator correction. The automatic answer stays untouched in the record."""
        path, record = _load(body.record_id)
        edited = (body.heat, body.sheet) != (record["heat"], record["sheet"])
        record.update(heat=body.heat.strip(), sheet=body.sheet.strip(), updated_utc=_now())
        record["confirmed"] = bool(body.confirmed) and not edited  # editing resets the confirmation
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return {"record_id": body.record_id, "confirmed": record["confirmed"]}

    @app.get("/v1/export.csv")
    def export(record_id: str | None = None):
        rows = []
        paths = [_load(record_id)[0]] if record_id else sorted(records_dir.glob("*.json"))
        for path in paths:
            r = json.loads(path.read_text(encoding="utf-8"))
            values = {
                **{k: r.get(k, "") for k in _CSV_SOURCE_COLUMNS if k not in {"mode", "crop", "angle"}},
                "mode": r["params"]["mode"], "crop": r["params"]["crop"], "angle": r["params"]["angle"],
            }  # fmt: skip
            values["confirmed"] = "Да" if values["confirmed"] else "Нет"
            # by name: the dictionary order differs from the column order
            rows.append({title: values[key] for title, key in zip(CSV_COLUMNS, _CSV_SOURCE_COLUMNS, strict=True)})
        buffer = io.StringIO()
        # ";" is the list separator for Excel with Russian regional settings
        writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n", delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
        return Response(
            buffer.getvalue().encode("utf-8-sig"), media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="marking_records.csv"'},
        )

    # ------------------------------------------------------------ photos of the held-out test split
    def _test_files() -> list[str]:
        return state["lines"].test_files if state["lines"] else []

    @app.get("/v1/test-photos")
    def test_photos():
        return _test_files()

    @app.get("/v1/test-photos/image")
    def test_photo_image(file: str):
        if file not in set(_test_files()):
            raise ImageError("Файл не входит в тестовую выборку", 404)
        return FileResponse(data_dir / file)

    # ------------------------------------------------------------ manual labelling (ТЗ 2.4)
    def _labels() -> pd.DataFrame:
        return load_labels(artifacts)

    @app.get("/v1/label/items")
    def label_items(split: str | None = None):
        frame = _labels()
        if split:
            frame = frame[frame["split"] == split]
        return frame.to_dict(orient="records")

    @app.get("/v1/label/image")
    def label_image(file: str):
        if file not in set(_labels()["file"]):
            raise ImageError("Файл не входит в выборку", 404)
        return FileResponse(data_dir / file)

    @app.post("/v1/label")
    def label_save(item: LabelItem):
        frame = _labels()
        index = frame.index[frame["file"] == item.file]
        if len(index) != 1:
            raise ImageError("Файл не входит в выборку", 404)
        i = index[0]
        h_ok, s_ok = ("1" if item.heat_readable else "0"), ("1" if item.sheet_readable else "0")
        heat = item.heat.strip() if item.heat_readable else ""
        sheet = item.sheet.strip() if item.sheet_readable else ""
        if item.heat_readable and not heat or item.sheet_readable and not sheet:
            raise ImageError("Читаемое поле должно быть заполнено; нечитаемое помечайте флажком, не угадывайте")
        if item.pass_no == 1:
            frame.loc[i, ["heat", "sheet", "heat_readable", "sheet_readable", "format", "notes"]] = [
                heat, sheet, h_ok, s_ok, item.format, item.notes,
            ]
        else:
            frame.loc[i, ["heat_pass2", "sheet_pass2"]] = [heat, sheet]
        tmp = artifacts / "labels.csv.tmp"
        frame[LABEL_COLUMNS].to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(artifacts / "labels.csv")
        return {"saved": item.file}

    return app


def app_factory() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()
