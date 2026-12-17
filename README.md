# Face Recognition System

Микросервисная система регистрации и распознавания лиц. Состоит из четырёх сервисов, запускаемых через Docker Compose.

## Архитектура

| Сервис | Технология | Порт | Назначение |
|---|---|---|---|
| `detection_service` | LitServe | 8001 | Обнаружение лиц (`buffalo_l`) |
| `recognition_service` | LitServe | 8002 | Получение embeddings лиц (`buffalo_l`) |
| `main_api` | FastAPI | 8000 | Регистрация и поиск людей, SQLite + Milvus Lite |
| `web_interface` | Streamlit | 8501 | Веб-интерфейс регистрации и распознавания |

Взаимодействие в Docker-сети:
- `main_api` → `http://detection_service:8001/detect`
- `main_api` → `http://recognition_service:8002/recognize`
- `web_interface` → `http://main_api:8000`

## Запуск через Docker Compose

Требуется Docker Desktop / Docker Engine с плагином Compose.

```bash
docker compose up --build -d
```

Первый запуск занимает несколько минут: устанавливаются зависимости и скачивается модель `buffalo_l` в volume `insightface_models`. При следующих запусках модель уже на месте, старт быстрый.

Проверить статус (сервисы должны быть `healthy`/`running`):

```bash
docker compose ps
docker compose logs -f detection_service recognition_service main_api
```

Адреса:
- Веб-интерфейс: http://localhost:8501
- Swagger API: http://localhost:8000/docs
- Detection health: http://localhost:8001/health
- Recognition health: http://localhost:8002/health

Остановить: `docker compose down` (данные в `./data` и volume `insightface_models` сохраняются).
Удалить и volume с моделью: `docker compose down -v`.

## Веб-интерфейс

http://localhost:8501 содержит две вкладки:
- **Регистрация человека** — имя + фотография, добавляет лицо в базу (`POST /api/new_person/`);
- **Распознавание** — загрузка фотографии, отрисовка рамок вокруг лиц, вывод имени из базы и сходства (`POST /api/get_person/`). Зелёная рамка — человек распознан, красная `Unknown` — не найден.

## Проверка API (curl)

Используйте фото с одним лицом (`face.jpg`):

```bash
curl -X POST http://localhost:8000/api/new_person/ \
  -F "name=Test" \
  -F "file=@face.jpg"

curl -X POST http://localhost:8000/api/get_person/ \
  -F "file=@face.jpg"
```

В PowerShell используйте `curl.exe` и путь к файлу через `@` (например, `-F "file=@C:\photos\face.jpg"`).

Ожидаемый результат: регистрация возвращает `person_id` и `milvus_id`; поиск возвращает `recognized: true` и `name: "Test"`. Повторная регистрация с тем же именем возвращает 409.

## Хранение данных

- SQLite и Milvus Lite: bind-mount `./data` → `/app/data` (файлы `users.db` и `milvus.db` сохраняются между запусками)
- Модели InsightFace: именованный volume `insightface_models` → `/root/.insightface` (общий для `detection_service` и `recognition_service`)
- Общая сеть: `face_network` (bridge)

## Запуск без Docker

Адреса по умолчанию остаются `127.0.0.1`, поэтому запуск из корня проекта не изменился:

```bash
python detection_service/server.py
python recognition_service/server.py
uvicorn main_api.main:app --port 8000
streamlit run web_interface/app.py
```

В Docker адреса переопределяются переменными окружения `DETECTION_URL`, `RECOGNITION_URL`, `API_URL` в `docker-compose.yml`.

## Структура проекта

```
detection_service/     # LitServe detection + Dockerfile
recognition_service/   # LitServe recognition + Dockerfile
main_api/              # FastAPI, SQLite, Milvus Lite + Dockerfile
web_interface/         # Streamlit UI + Dockerfile
data/                  # users.db, milvus.db (монтируется в main_api)
requirements.txt
docker-compose.yml
```
