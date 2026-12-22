# Подключение модели чтения строк к сервису

Веса не в git (1,3 ГБ): локально `models/ocr/lines-abc/` (модель TrOCR + `split.json` со списком тестовых фото; создаётся `train/make_split.py`).

Положить в том весов сервиса (один раз, том `ocr-weights` монтируется в `/weights` только на чтение):

    docker compose run --rm --no-deps --entrypoint cp \
      -v "$(pwd -W)/models/ocr/lines-abc:/src:ro" ocr-tools -r /src /weights/lines-abc

После этого `/health` показывает `modes: [..., "lines"]`, режим по умолчанию — `lines` (чтение строк нейросетью, без списков известных плавок).
Без этих файлов сервис работает как раньше на EasyOCR (`prepared` / `baseline`).
Скорость: на GPU около 1–3 с на фото; на CPU в контейнере нужно мерить отдельно (цель ТЗ: p95 ≤ 30 с).
