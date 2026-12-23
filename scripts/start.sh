#!/usr/bin/env bash
# Запуск одного из трёх сервисов: сборка образов, загрузка готовых моделей в тома, старт, проверка готовности.
#   ./scripts/start.sh search|ocr|forecast     запустить сервис
#   ./scripts/start.sh check                   проверить состояние запущенных сервисов
#   ./scripts/start.sh stop                    остановить всё (данные и модели в томах сохраняются)
# Ничего не обучает. Повторный запуск безопасен: результаты работы в томах не затираются.
set -euo pipefail
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1 # Git Bash в Windows: не переписывать пути внутри контейнера
ROOT="$(pwd -W 2>/dev/null || pwd)"

die() { echo "ОШИБКА: $*" >&2; exit 1; }
step() { echo; echo "== $*"; }

setting() { # значение из .env или значение по умолчанию
  local value
  value="$(sed -n "s/^$1=//p" .env 2>/dev/null | tail -1 | tr -d '\r')"
  echo "${value:-$2}"
}
port() {
  case "$1" in
    search) setting SEARCH_PORT 8001 ;;
    ocr) setting OCR_PORT 8002 ;;
    forecast) setting FORECAST_PORT 8003 ;;
  esac
}
health() { curl -fsS --max-time 5 "http://127.0.0.1:$(port "$1")/health" 2>/dev/null; }

need_file() { # файл есть и это не указатель Git LFS (указатель весит около 130 байт)
  [ -f "$1" ] || die "нет файла $1"
  [ "$(wc -c <"$1")" -gt 1000 ] || die "$1 не скачан целиком. Выполните: git lfs install && git lfs pull"
}
load() { # load <служебный сервис> <папка репозитория> <папка в томе>
  docker compose run --rm --no-deps -T --entrypoint sh -v "$ROOT/$2:/src:ro" "$1" \
    -c "mkdir -p '$3' && cp -r /src/. '$3/'"
}

command -v docker >/dev/null || die "Docker не установлен"
docker info >/dev/null 2>&1 || die "Docker не запущен (в Windows откройте Docker Desktop и дождитесь статуса Running)"
docker compose version >/dev/null 2>&1 || die "нет Docker Compose v2"
command -v curl >/dev/null || die "нет программы curl"

service="${1:-}"
case "$service" in
  check)
    for name in search ocr forecast; do
      if answer="$(health "$name")"; then echo "$name: готов, http://127.0.0.1:$(port "$name")  $answer"
      else echo "$name: не отвечает на порту $(port "$name")"; fi
    done
    exit 0 ;;
  stop) docker compose down; exit 0 ;;
  search | ocr | forecast) ;;
  *) sed -n '3,5p' "$0" | sed 's/^# *//'; exit 1 ;;
esac

step "1/4 Проверка файлов"
[ -f .env ] || cp .env.example .env
case "$service" in
  search)
    need_file models/search/bi-encoder/model.safetensors
    need_file models/search/index/catalog.json ;;
  ocr)
    for file in lines-ann2/model.safetensors rot-model/rot.pt region-yolo/best.pt fields-yolo/best.pt; do
      need_file "models/ocr/$file"
    done ;;
  forecast)
    need_file models/forecast/training_report.json
    data="$(setting FORECAST_DATA_DIR "./Проект создание системы планирования электропотребления на основе прогнозирования входного и выходного давления")"
    [ -d "$data" ] || die "нет папки с данными: $data. Распакуйте архив рядом с compose.yaml или укажите FORECAST_DATA_DIR в .env" ;;
esac
echo "Файлы на месте"

step "2/4 Сборка образов (первый раз занимает несколько минут)"
docker compose build "$service-api" "$service-web"

step "3/4 Загрузка готовых моделей в тома Docker"
case "$service" in
  search)
    load search-tools models/search/bi-encoder /weights/bi-encoder
    load search-tools models/search/index /artifacts ;;
  ocr)
    for dir in lines-ann2 rot-model region-yolo fields-yolo; do load ocr-tools "models/ocr/$dir" "/weights/$dir"; done ;;
  forecast)
    load forecast-api models/forecast /artifacts/models
    # error for December 2023 shown on the page; takes a few seconds, trains nothing
    docker compose run --rm --no-deps -T forecast-api evaluate --force >/dev/null ;;
esac
echo "Модели загружены"

step "4/4 Запуск"
docker compose up -d --force-recreate "$service-web" "$service-api"
printf 'Ожидание готовности'
for _ in $(seq 1 90); do
  if answer="$(health "$service")"; then
    echo; echo "ГОТОВО. Откройте в браузере: http://127.0.0.1:$(port "$service")"; echo "Состояние: $answer"; exit 0
  fi
  printf '.'; sleep 2
done
echo
die "сервис не ответил за 3 минуты. Журнал: docker compose logs $service-api"
