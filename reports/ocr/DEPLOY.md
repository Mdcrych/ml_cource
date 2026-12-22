# Подключение весов конвейера к сервису

Веса лежат в git (Git LFS): `models/ocr/`

| Папка | Что это |
|---|---|
| `lines-ann2/` | TrOCR (`trocr-base-printed`, дообучен на рамках оператора, 1,3 ГБ) и `split.json` со списком тестовых фото |
| `rot-model/rot.pt` | модель поворота блока (ConvNeXt-Tiny) |
| `region-yolo/best.pt` | детектор области маркировки (YOLOv8-s) |
| `fields-yolo/best.pt` | детектор рамок плавки и листа (YOLOv8-s) |

Положить в том весов сервиса (один раз; том `ocr-weights` монтируется в `/weights` только на чтение):

    for d in lines-ann2 rot-model region-yolo fields-yolo; do
      docker compose run --rm --no-deps --entrypoint cp \
        -v "$(pwd -W)/models/ocr/$d:/src:ro" ocr-tools -r /src /weights/$d
    done

После этого `/health` показывает `modes: ["pipeline", "lines", ...]`, режим по умолчанию — `pipeline`
(область → поворот → рамки плавки и листа → чтение TrOCR, без списков известных плавок, год не сравнивается).
Без `rot-model` и `fields-yolo` сервис работает режимом `lines`, без весов TrOCR — EasyOCR (`prepared` / `baseline`).
`region-yolo` необязателен: без него область ищется классической обработкой.

Скорость на CPU (без видеокарты): см. `reports/ocr/report.html`; переменная `READ_BEAMS` (по умолчанию 1 = жадное декодирование; 3 даёт ту же точность и работает вдвое дольше) управляет скоростью чтения.
