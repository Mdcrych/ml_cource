"""Commands: prepare, build-index, evaluate, benchmark, serve. Serving never trains."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import typer

from . import config
from .prepare import DataError, prepare as run_prepare

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Поиск номенклатуры (MVP 1)")


def _echo(data: object) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


def _fail(message: str) -> None:
    logging.getLogger("nsearch").error(message)
    typer.echo(f"Ошибка: {message}", err=True)
    raise typer.Exit(1)


@app.command()
def prepare() -> None:
    """Книги Excel -> каталог, группы запросов, разбиение 60/20/20 (seed 2026), журнал очистки."""
    try:
        _echo(run_prepare(config.data_dir(), config.artifacts_dir()))
    except DataError as error:
        _fail(str(error))


@app.command("build-index")
def build_index() -> None:
    """Настройка на dev, сравнение методов на val, сохранение индекса. Тест не открывается."""
    from .evaluate import build_index as run

    try:
        _echo(run(config.artifacts_dir()))
    except Exception as error:  # noqa: BLE001
        _fail(f"{error} (сначала выполните `prepare`?)")


@app.command("fetch-weights")
def fetch_weights() -> None:
    """Разовая загрузка весов bi-encoder и cross-encoder в том весов (WEIGHTS_DIR)."""
    from huggingface_hub import snapshot_download

    for repo, sub in ((config.BI_HF_REPO, config.BI_DIR), (config.CROSS_HF_REPO, config.CROSS_DIR)):
        target = config.weights_dir() / sub
        typer.echo(f"Загрузка {repo} -> {target}")
        snapshot_download(
            repo_id=repo, local_dir=target,
            ignore_patterns=["*.h5", "*onnx*", "*openvino*", "tf_model*", "*.msgpack"],
        )
    typer.echo("Готово. У сервиса том весов подключается только для чтения (см. compose.yaml).")


@app.command()
def evaluate(force: bool = typer.Option(False, help="повторный прогон теста (тест перестаёт быть независимым)")) -> None:
    """Итоговая оценка тестовой выборки тем же поиском, что и в интерфейсе."""
    from .evaluate import evaluate_test

    try:
        _echo(evaluate_test(config.artifacts_dir(), force))
    except Exception as error:  # noqa: BLE001
        _fail(str(error))


@app.command()
def benchmark(n: int = 100) -> None:
    """p95 времени ответа HTTP API на n последовательных запросах."""
    from .evaluate import benchmark as run

    _echo(run(config.artifacts_dir(), n))


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000) -> None:  # noqa: S104 - published on loopback by compose
    """Запуск веб-сервиса (загружает готовый индекс, обучение не запускается)."""
    import uvicorn

    uvicorn.run("app.api:app_factory", factory=True, host=host, port=port, log_level="info")


if __name__ == "__main__":
    sys.exit(app())
