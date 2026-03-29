# Auto Failure Prediction Dataset

Сбор датасета о поломках, сервисном обслуживании и ремонтах автомобилей из множества открытых источников для построения модели прогнозирования поломки автомобиля в течение гарантийного срока эксплуатации.

## Источники данных

- **NHTSA** — жалобы владельцев (REST API)
- **Drive2.ru** — бортжурналы (Scrapy)
- **Drom.ru** — отзывы владельцев (Scrapy)
- **Otzovik.com** — отзывы (aiohttp + BS4)
- **Telegram** — марочные чаты (Telethon)
- **Avito.ru** — объявления (Playwright)
- **Auto.ru** — отзывы (Playwright)

## Установка

```bash
# Клонировать репозиторий
git clone <repo-url>
cd auto-failure-dataset

# Установить зависимости (core)
uv sync

# Установить все опциональные зависимости
uv sync --all-extras

# Скопировать и заполнить переменные окружения
cp .env.example .env
```

## Использование

```bash
# Сбор данных
uv run python scripts/run_collection.py --source nhtsa --max-records 1000
uv run python scripts/run_collection.py --all

# NLP-обработка
uv run python scripts/run_processing.py --source nhtsa
uv run python scripts/run_processing.py --all

# Сборка итогового датасета
uv run python scripts/run_build_dataset.py --min-quality 0.5
```

## Стек

Python 3.12+ | Scrapy | aiohttp | Playwright | httpx | PyArrow/Parquet | Pydantic 2 | spaCy | OpenRouter/Ollama | structlog
