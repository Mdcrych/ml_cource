"""Commands: fetch-weights, audit-dataset, make-sample, labels-from-filenames, evaluate, serve."""

from __future__ import annotations

import json
import logging

import typer

from . import config
from .dataset import DatasetError

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Считывание маркировки (MVP 2)")


def _echo(data: object) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _fail(error: Exception) -> None:
    logging.getLogger("markocr").error("%s", error)
    typer.echo(f"Ошибка: {error}", err=True)
    raise typer.Exit(1)


@app.command("fetch-weights")
def fetch_weights() -> None:
    """Загрузка весов EasyOCR в WEIGHTS_DIR (нужна сеть; выполняется при подготовке поставки)."""
    import easyocr

    target = config.weights_dir()
    target.mkdir(parents=True, exist_ok=True)
    easyocr.Reader(
        config.LANGUAGES, gpu=False, model_storage_directory=str(target),
        user_network_directory=str(target), download_enabled=True, verbose=True,
    )  # fmt: skip
    _echo({"weights_dir": str(target), "files": sorted(p.name for p in target.glob("*.pth"))})


@app.command("audit-dataset")
def audit_dataset() -> None:
    """Хеши, удаление точных копий, группы повторных снимков одного изделия."""
    from .dataset import audit

    try:
        _echo(audit(config.data_dir(), config.artifacts_dir()))
    except DatasetError as error:
        _fail(error)


@app.command("make-sample")
def make_sample() -> None:
    """300 фото (seed 2026), разбиение 120 dev / 180 test, шаблон labels.csv. До настройки OCR."""
    from .dataset import make_sample as run

    try:
        _echo(run(config.data_dir(), config.artifacts_dir()))
    except DatasetError as error:
        _fail(error)


@app.command("labels-from-filenames")
def labels_from_filenames(overwrite: bool = typer.Option(False, help="перезаписать уже заполненные labels.csv")) -> None:
    """Импортировать эталоны из вручную подготовленных имён файлов набора."""
    from .dataset import labels_from_filenames as run

    try:
        _echo(run(config.data_dir(), config.artifacts_dir(), overwrite))
    except DatasetError as error:
        _fail(error)


@app.command("validate-labels")
def validate_labels() -> None:
    """Проверка разметки: полнота, второй проход, >=120 тестовых фото с двумя читаемыми полями."""
    from .dataset import validate_labels as run

    try:
        _echo(run(config.artifacts_dir()))
    except DatasetError as error:
        _fail(error)


@app.command()
def evaluate(
    split: str = typer.Option("test", help="dev или test"),
    mode: str = typer.Option("both", help="baseline | prepared | both"),
    force: bool = typer.Option(False, help="повторный прогон теста (тест перестаёт быть независимым)"),
) -> None:
    """Пакетная оценка по сохранённому списку; отчёт с ответами для каждого фото."""
    from .engine import EasyOcrReader, WeightsMissing
    from .evaluate import evaluate as run

    modes = list(config.MODES) if mode == "both" else [mode]
    try:
        reader = EasyOcrReader(config.weights_dir())  # loaded once per run
        _echo(run(reader, config.artifacts_dir(), config.data_dir(), split, modes, force))
    except (DatasetError, WeightsMissing) as error:
        _fail(error)


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000) -> None:  # noqa: S104 - published on loopback by compose
    """Запуск веб-сервиса (веса только для чтения, без скачивания)."""
    import uvicorn

    uvicorn.run("app.api:app_factory", factory=True, host=host, port=port, log_level="info")
