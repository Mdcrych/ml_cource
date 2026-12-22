"""HTTP API + web UI of the nomenclature search service."""

from __future__ import annotations

import csv
import io
import logging
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from . import __version__, config
from .engine import SearchError, Searcher, load_searcher

log = logging.getLogger("nsearch")
# columns as the manager reads them: one row per candidate, the choice in a single column
CSV_COLUMNS = [
    "Время (UTC)", "Запрос", "№", "ID кандидата", "Наименование кандидата", "Сходство", "Выбран менеджером",
]  # fmt: skip


class SearchRequest(BaseModel):
    query: str


class Candidate(BaseModel):
    id: str
    name: str
    score: float


class ExportRequest(BaseModel):
    query: str
    candidates: list[Candidate]
    decision: str  # "selected" | "none_suitable"
    selected_id: str | None = None


def create_app(artifacts: Path | None = None) -> FastAPI:
    artifacts = artifacts or config.artifacts_dir()
    app = FastAPI(title="Поиск номенклатуры", version=__version__)
    state: dict[str, Searcher | str | None] = {"searcher": None, "error": None}

    try:
        state["searcher"] = load_searcher(artifacts)
        log.info("Index loaded, method=%s", state["searcher"].method)
    except SearchError as error:
        state["error"] = str(error)
        log.error("Service is NOT ready: %s", error)

    def not_ready() -> JSONResponse:
        return JSONResponse({"detail": state["error"]}, status_code=503)

    @app.exception_handler(SearchError)
    async def search_error(_, error: SearchError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/health")
    def health():
        if state["searcher"] is None:
            return not_ready()
        return {
            "status": "ok",
            "method": state["searcher"].method,
            "catalog_size": len(state["searcher"].catalog),
            "version": __version__,
        }

    @app.post("/v1/search")
    def search(request: SearchRequest):
        if state["searcher"] is None:
            return not_ready()
        return state["searcher"].search(request.query)

    @app.post("/v1/export")
    def export(request: ExportRequest):
        """Return CSV (query, whole list, decision) and append it to the saved decisions."""
        if request.decision not in {"selected", "none_suitable"}:
            raise SearchError("Решение должно быть «выбран кандидат» или «нет подходящего»")
        ids = {c.id for c in request.candidates}
        if request.decision == "selected" and request.selected_id not in ids:
            raise SearchError("Выбранный кандидат отсутствует в списке")
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if request.decision == "none_suitable":  # no candidates: one readable row
            rows = [{
                "Время (UTC)": stamp, "Запрос": request.query, "№": "", "ID кандидата": "",
                "Наименование кандидата": "Нет подходящего кандидата", "Сходство": "",
                "Выбран менеджером": "Да",
            }]
        else:
            rows = [
                {
                    "Время (UTC)": stamp, "Запрос": request.query, "№": rank,
                    "ID кандидата": c.id, "Наименование кандидата": c.name,
                    "Сходство": c.score,
                    "Выбран менеджером": "Да" if c.id == request.selected_id else "Нет",
                }
                for rank, c in enumerate(request.candidates, start=1)
            ]
        buffer = io.StringIO()
        # ";" is the list separator for Excel with Russian regional settings
        writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, restval="", delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

        saved = artifacts / "decisions" / "decisions.csv"
        saved.parent.mkdir(parents=True, exist_ok=True)
        is_new = not saved.exists()
        with saved.open("a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, restval="", delimiter=";")
            if is_new:
                writer.writeheader()
            writer.writerows(rows)
        return Response(
            buffer.getvalue().encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="search_decision.csv"'},
        )

    return app


def app_factory() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()
