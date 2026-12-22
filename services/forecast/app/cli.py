"""Commands: audit, train, evaluate, benchmark, serve. Serving never trains."""

from __future__ import annotations

import json
import logging

import typer

from . import config
from .core import ForecastError

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Прогноз давления (MVP 3)")


def _echo(data: object) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def _fail(error: Exception) -> None:
    logging.getLogger("pforecast").error("%s", error)
    typer.echo(f"Ошибка: {error}", err=True)
    raise typer.Exit(1)


@app.command()
def audit() -> None:
    """Проверка файлов: сортировка, дубликаты, двухчасовая сетка, NULL, неположительные значения."""
    from .core import load_all
    from .evaluate import audit as run

    try:
        _echo(run(load_all(config.data_dir()), config.artifacts_dir()))
    except ForecastError as error:
        _fail(error)


@app.command()
def train() -> None:
    """Обучение Ridge/CatBoost для 8 рядов (до 31.10.2023), выбор по MAPE ноября."""
    from .core import load_all
    from .model import train_all

    try:
        _echo(train_all(load_all(config.data_dir()), config.artifacts_dir()))
    except ForecastError as error:
        _fail(error)


@app.command()
def evaluate(force: bool = typer.Option(False, help="повторный прогон теста (тест перестаёт быть независимым)")) -> None:
    """31 дневной выпуск декабря: метрики, покрытие, сравнение с базовым прогнозом."""
    from .evaluate import evaluate_december

    try:
        _echo(evaluate_december(config.data_dir(), config.artifacts_dir(), force))
    except (ForecastError, RuntimeError) as error:
        _fail(error)


@app.command()
def benchmark() -> None:
    """124 запроса API (4 станции x 31 день декабря): p95 времени ответа."""
    from .evaluate import benchmark as run

    _echo(run(config.data_dir(), config.artifacts_dir()))


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000) -> None:  # noqa: S104 - published on loopback by compose
    """Запуск веб-сервиса (загружает готовые модели, обучение не запускается)."""
    import uvicorn

    uvicorn.run("app.api:app_factory", factory=True, host=host, port=port, log_level="info")
