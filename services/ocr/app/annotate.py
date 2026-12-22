"""Annotation page backend: pick readable photos, confirm or draw the heat / sheet rectangles.

For a photo the service shows the deskewed block of the marking, the text rows found by image
processing (clickable proposals) and, when the reader is loaded, a suggestion: which proposals
look like the heat and the sheet written in the file name, and whether the block should be
turned by 180 degrees.  The operator confirms, corrects (draws a new rectangle) or marks the
field / photo as unreadable.  Saved annotations: one JSON per photo and the block picture the
rectangles refer to, so they stay valid when the image processing changes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel

from . import imaging
from .imaging import ImageError
from .lines_engine import find_rows
from .rows import printed_sheet

NAME = re.compile(r"Плавка\s*№\s*(\S+)\s+Лист\s*№\s*(\S+?)\.(?:jpe?g|png)$", re.IGNORECASE)
FORMAT = {"В": "A", "B": "A", "Z": "B", "V": "C"}
STATUSES = ("done", "unreadable", "skipped")


class FieldBox(BaseModel):
    readable: bool = True
    box: list[float] | None = None  # x0, y0, x1, y1 on the block picture shown to the operator


class Annotation(BaseModel):
    file: str
    status: str = "done"
    flip: int = 0
    angle: float | None = None  # the operator's block rotation in degrees (None = automatic)
    crop: list[float] | None = None  # x0, y0, x1, y1 on the original picture (long side 1000) the block is cut from
    heat: FieldBox = FieldBox()
    sheet: FieldBox = FieldBox()
    notes: str = ""
    rotation_wrong: bool = False  # the block is not upright even after a 180-degree turn (sideways / wrong angle)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def parse_name(name: str) -> dict | None:
    match = NAME.search(name)
    if not match:
        return None
    heat, sheet = match.group(1), match.group(2)
    letter = heat[5:6].upper()
    return {"file": name, "heat": heat, "sheet": sheet, "format": FORMAT.get(letter, "?")}


def register(app: FastAPI, state: dict, data_dir: Path, artifacts: Path) -> None:
    root = artifacts / "annotations"
    cache: OrderedDict[str, dict] = OrderedDict()

    def catalog() -> dict[str, dict]:
        if "catalog" not in state:
            files = {}
            if data_dir.exists():
                for path in sorted(data_dir.iterdir()):
                    info = parse_name(path.name) if path.suffix.lower() in {".jpg", ".jpeg", ".png"} else None
                    if info:
                        files[path.name] = info
            state["catalog"] = files
        return state["catalog"]

    def key(file: str) -> str:
        return hashlib.sha1(file.encode("utf-8")).hexdigest()[:16]

    def known(file: str) -> dict:
        info = catalog().get(file)
        if info is None:
            raise ImageError("Файл не найден в наборе", 404)
        return info

    def split_of(file: str) -> str:
        reader = state.get("lines")
        return "test" if reader and file in set(reader.test_files) else "train"

    def saved(file: str) -> dict | None:
        path = root / f"{key(file)}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def triage() -> dict[str, dict]:
        """Result of triage.py (the reader against the file-name labels), re-read when the file changes."""
        path = artifacts / "triage.csv"
        stamp = path.stat().st_mtime if path.exists() else 0
        if state.get("triage_stamp") != stamp:
            rows = {}
            if stamp:
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    rows = {r["file"]: r for r in csv.DictReader(handle)}
            state["triage"], state["triage_stamp"] = rows, stamp
        return state["triage"]

    def fix_of(file: str) -> dict | None:
        """Region rank and angle found by fix_rotation.py for a photo flagged 'rotation wrong'."""
        path = artifacts / "angle_fix.json"
        stamp = path.stat().st_mtime if path.exists() else 0
        if state.get("fix_stamp") != stamp:
            state["fixes"] = json.loads(path.read_text(encoding="utf-8")) if stamp else {}
            state["fix_stamp"] = stamp
        found = state["fixes"].get(file)
        return found if found and found.get("angle") is not None else None

    def status_of(file: str) -> str:
        record = saved(file)
        return record["status"] if record else "new"

    # ------------------------------------------------------------ heavy part: block, proposals, suggestion
    def parse_crop(crop: str | list[float] | None, image) -> tuple[float, float, float, float] | None:
        if not crop:
            return None
        values = [float(v) for v in crop.split(",")] if isinstance(crop, str) else list(crop)
        if len(values) != 4:
            raise ImageError("crop: нужно 4 числа x0,y0,x1,y1")
        h, w = image.shape[:2]
        scale = min(1.0, 1000 / max(h, w))
        x0, y0, x1, y1 = values[0] / (w * scale), values[1] / (h * scale), values[2] / (w * scale), values[3] / (h * scale)
        x0, x1, y0, y1 = max(0, min(x0, x1)), min(1, max(x0, x1)), max(0, min(y0, y1)), min(1, max(y0, y1))
        if x1 - x0 < 0.03 or y1 - y0 < 0.03:
            raise ImageError("crop слишком мал")
        return (x0, y0, x1, y1)

    def analyse(file: str, crop: str | list[float] | None = None, angle: float | None = None) -> dict:
        ckey = f"{file}|{crop if isinstance(crop, str) or not crop else ','.join(map(str, crop))}|{angle}"
        if ckey in cache:
            cache.move_to_end(ckey)
            return cache[ckey]
        info = known(file)
        image = cv2.imdecode(np.fromfile(str(data_dir / file), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ImageError("Файл повреждён", 400)
        fix = None if crop else fix_of(file)  # region rank (and the default angle) found by fix_rotation.py
        params = imaging.Params(crop=parse_crop(crop, image), angle=angle if angle is not None else (fix["angle"] if fix else None))
        grey, crops, boxes, roles, region = find_rows(image, params, fix["rank"] if fix else 0)
        item = {"used_angle": params.used, "image": image, "grey": grey, "boxes": boxes, "roles": roles, "region": region, "suggestion": None}
        reader = state.get("lines")
        if reader is not None and crops:
            try:
                item["suggestion"] = suggest(reader, info, crops, boxes, roles)
            except Exception:  # noqa: BLE001  the suggestion is only a convenience
                item["suggestion"] = None
        cache[ckey] = item
        while len(cache) > 6:
            cache.popitem(last=False)
        return item

    gpu_lock = threading.Lock()  # one suggestion at a time: a burst of photos must not saturate the GPU (the desktop lags)

    def suggest(reader, info: dict, crops, boxes, roles) -> dict:
        """Which proposals look like the known heat / sheet; which reading direction wins."""
        with gpu_lock, reader.torch.autocast("cuda", dtype=reader.torch.bfloat16, enabled=reader.device.type == "cuda"):
            try:
                return suggest_locked(reader, info, crops, boxes, roles)
            finally:
                if reader.device.type == "cuda":
                    reader.torch.cuda.empty_cache()

    def suggest_locked(reader, info: dict, crops, boxes, roles) -> dict:
        hidden = reader.encode(reader.pixels(crops))
        heat = info["heat"]
        texts = [heat, heat[5:]] if len(heat) > 5 else [heat]
        scores = reader.score(hidden, reader.tokenize(texts)).max(1).values  # [2n]
        best = int(scores.argmax())
        h_idx, flip = best // 2, best % 2
        out = {"flip": flip, "heat": {"index": h_idx, "score": round(float(scores.max()), 3)}, "sheet": None}
        if info["format"] == "A":
            rows = [i for i, r in enumerate(roles) if r == "row" and i != h_idx]
            if rows:
                picks = [2 * i + flip for i in rows]
                sc = reader.score(hidden[picks], reader.tokenize([printed_sheet(info["sheet"])]))[:, 0]
                k = int(sc.argmax())
                out["sheet"] = {"index": rows[k], "score": round(float(sc.max()), 3)}
        else:  # formats B/C: the sheet is the last token of the heat's line
            y0, y1 = boxes[h_idx][2], boxes[h_idx][3]
            same = [i for i, (b, r) in enumerate(zip(boxes, roles)) if r == "tok" and i != h_idx and b[2] < y1 and b[3] > y0]
            if same:
                i = max(same, key=lambda j: boxes[j][1])
                out["sheet"] = {"index": i, "score": None}
        return out

    def flipped(box, width, height, flip):
        x0, x1, y0, y1 = box
        if flip:
            x0, x1, y0, y1 = width - x1, width - x0, height - y1, height - y0
        return [int(x0), int(y0), int(x1), int(y1)]

    def block_jpeg(item: dict, flip: int) -> bytes:
        grey = cv2.rotate(item["grey"], cv2.ROTATE_180) if flip else item["grey"]
        ok, buffer = cv2.imencode(".jpg", grey, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return buffer.tobytes() if ok else b""

    # ------------------------------------------------------------ endpoints
    @app.get("/v1/annot/items")
    def items(split: str = "", format: str = "", status: str = "", queue: str = "", offset: int = 0, limit: int = 60, reverse: bool = False):
        """queue='suspicious': photos the reader got wrong (triage.csv), the worst first; 'hard': only those with little in common with the label."""
        rows, counts = [], {"all": 0, "new": 0, "done": 0, "unreadable": 0, "skipped": 0, "checked": 0, "read_ok": 0, "suspicious": 0, "rotation": 0}
        marks = triage()
        for file, info in catalog().items():
            if (split and split_of(file) != split) or (format and info["format"] != format):
                continue
            record = saved(file)
            st = record["status"] if record else "new"
            flagged = bool(record and record.get("rotation_wrong"))
            counts["all"] += 1
            counts[st] += 1
            counts["rotation"] += flagged
            mark = marks.get(file)
            wrong = bool(mark) and not (mark["heat_ok"] == "1" and mark["sheet_ok"] == "1")
            if mark:
                counts["checked"] += 1
                counts["read_ok" if not wrong else "suspicious"] += 1
            if status != "rotation":  # the 'rotation wrong' list ignores the model-error queue
                if queue in {"suspicious", "hard"} and not wrong:
                    continue
                if queue == "hard" and float(mark["severity"]) < 0.6:  # the answer has little in common with the label
                    continue
            if not status or st == status or (status == "rotation" and flagged):
                extra = {"pred_heat": mark["pred_heat"], "pred_sheet": mark["pred_sheet"], "severity": float(mark["severity"])} if mark else {}
                rows.append({**info, "split": split_of(file), "status": st, **extra})
        if queue in {"suspicious", "hard"}:
            rows.sort(key=lambda r: -r["severity"])
        else:
            rows.sort(key=lambda r: key(r["file"]))  # stable pseudo-random order
        if reverse:  # start from the other end of the queue (a second annotator works there)
            rows.reverse()
        return {"counts": counts, "total": len(rows), "items": rows[offset:offset + limit]}

    @app.get("/v1/annot/item")
    def item(file: str, flip: int | None = None, crop: str = "", angle: float | None = None):
        """crop='x0,y0,x1,y1' (pixels of /v1/annot/original): cut the block from that part of the frame instead of the automatic region."""
        info = known(file)
        data = analyse(file, crop, angle)
        sug = data["suggestion"]
        record = saved(file)
        use_flip = flip if flip is not None else (record["flip"] if record else (sug["flip"] if sug else 0))  # a saved photo reopens as it was saved
        height, width = data["grey"].shape[:2]
        proposals = [
            {"id": i, "role": role, "box": flipped(box, width, height, use_flip)}
            for i, (box, role) in enumerate(zip(data["boxes"], data["roles"]))
        ]
        frame_h, frame_w = data["image"].shape[:2]
        scale = min(1.0, 1000 / max(frame_h, frame_w))
        region = data["region"]
        return {
            **info, "split": split_of(file), "status": status_of(file), "saved": saved(file), "triage": triage().get(file),
            "flip": use_flip, "angle": None if data["used_angle"] is None else round(data["used_angle"], 1), "size": [width, height], "proposals": proposals, "suggestion": sug,
            "original": {"size": [int(frame_w * scale), int(frame_h * scale)],
                         "region": [int(v * scale) for v in region] if region else None},
        }

    @app.get("/v1/annot/block")
    def block(file: str, flip: int = 0, crop: str = "", angle: float | None = None):
        known(file)
        return Response(block_jpeg(analyse(file, crop, angle), flip), media_type="image/jpeg")

    @app.get("/v1/annot/original")
    def original(file: str):
        known(file)
        image = analyse(file)["image"]
        scale = min(1.0, 1000 / max(image.shape[:2]))
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        return Response(imaging.encode_jpeg(small), media_type="image/jpeg")

    @app.post("/v1/annot/save")
    def save(body: Annotation):
        info = known(body.file)
        if body.status not in STATUSES:
            raise ImageError("Неизвестный статус")
        data = analyse(body.file, body.crop, body.angle)
        flip = 1 if body.flip else 0
        height, width = data["grey"].shape[:2]
        for field in (body.heat, body.sheet):
            if field.box is not None:
                x0, y0, x1, y1 = field.box
                field.box = [max(0, min(x0, x1)), max(0, min(y0, y1)), min(width, max(x0, x1)), min(height, max(y0, y1))]
                if field.box[2] - field.box[0] < 4 or field.box[3] - field.box[1] < 4:
                    raise ImageError("Рамка слишком мала")
        root.mkdir(parents=True, exist_ok=True)
        (root / "blocks").mkdir(exist_ok=True)
        (root / "blocks" / f"{key(body.file)}.jpg").write_bytes(block_jpeg(data, flip))
        record = {
            **info, "split": split_of(body.file), "status": body.status, "flip": flip, "crop": body.crop, "angle": body.angle, "heat_box": body.heat.box,
            "heat_readable": body.heat.readable, "sheet_box": body.sheet.box, "sheet_readable": body.sheet.readable,
            "notes": body.notes, "rotation_wrong": body.rotation_wrong, "block_image": f"blocks/{key(body.file)}.jpg", "block_size": [width, height], "updated_utc": _now(),
        }
        tmp = root / f"{key(body.file)}.json.tmp"
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(root / f"{key(body.file)}.json")
        return {"saved": body.file, "status": body.status}

    @app.delete("/v1/annot/item")
    def reset(file: str):
        known(file)
        (root / f"{key(file)}.json").unlink(missing_ok=True)
        return {"reset": file}

    @app.get("/v1/annot/export")
    def export():
        lines = []
        for path in sorted(root.glob("*.json")) if root.exists() else []:
            lines.append(path.read_text(encoding="utf-8").strip())
        return PlainTextResponse("\n".join(lines), media_type="application/x-ndjson; charset=utf-8",
                                 headers={"Content-Disposition": 'attachment; filename="annotations.jsonl"'})
