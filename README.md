# Auto Failure Prediction Dataset

Пайплайн для сбора, NLP-обработки и построения структурированного датасета о поломках, сервисном обслуживании и ремонтах автомобилей из 7 открытых источников. Цель — получить готовый датасет для модели прогнозирования поломки автомобиля в течение гарантийного срока эксплуатации.

## Оглавление

- [Стек технологий](#стек-технологий)
- [Архитектура](#архитектура)
- [Источники данных](#источники-данных)
- [Структура данных](#структура-данных)
- [NLP-пайплайн](#nlp-пайплайн)
- [Сборка датасета](#сборка-датасета)
- [Таксономия](#таксономия)
- [Запуск локально](#запуск-локально)
- [Запуск на VPS](#запуск-на-vps)
- [CLI-справка](#cli-справка)
- [Тесты и линтинг](#тесты-и-линтинг)
- [Статус реализации](#статус-реализации)

---

## Стек технологий

| Область | Технологии |
|---------|-----------|
| Язык | Python 3.12+ |
| Менеджер пакетов | [uv](https://docs.astral.sh/uv/) |
| Web scraping | Scrapy 2.11+ (Drive2, Drom), aiohttp + BeautifulSoup4 (Otzovik), Playwright (Avito, Auto.ru) |
| HTTP-клиент | httpx (NHTSA API) |
| Хранение данных | Apache Parquet (PyArrow) с партиционированием по источнику и дате |
| Валидация схем | Pydantic v2 (strict mode) |
| NLP | spaCy (ru_core_news_lg, en_core_web_sm), langdetect |
| LLM-классификация | OpenRouter API (бесплатные модели: Llama 3.1 8B, Gemma 2 9B) / Ollama (локальный inference) |
| Облачное хранение | S3 / MinIO (boto3) |
| Логирование | structlog (JSON-формат) |
| Линтинг | Ruff (line-length=120), mypy (strict mode) |
| Тестирование | pytest + pytest-asyncio |

---

## Архитектура

Пайплайн состоит из 4 стадий, каждая в своём подпакете `src/`:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        COLLECTION (src/collectors/)                  │
│                                                                     │
│  NHTSA ──┐                                                          │
│  Drive2 ─┤  BaseCollector ABC                                       │
│  Drom ───┤  (rate limiter + proxy rotation + UA rotation + retry)   │
│  Otzovik ┤        │                                                 │
│  Avito ──┤        ▼                                                 │
│  Auto.ru ┤  RawRecord (Pydantic)                                    │
│  Telegram┘        │                                                 │
│                   ▼                                                 │
│           RawStore.save_batch()                                     │
│           data/raw/{source}/{YYYY-MM-DD}.parquet                    │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────────┐
│                     PROCESSING (src/processing/)                     │
│                                                                     │
│  TextCleaner ──► SpacyExtractor ──► LLMClassifier (опционально)     │
│  (HTML, emoji,   (regex: пробег,    (OpenRouter / Ollama,           │
│   URL, NFKC,     стоимость,         батчинг, JSON parsing,         │
│   langdetect)    компоненты,        component + failure_type        │
│                  гарантия)          + severity + confidence)        │
│                       │                                             │
│                       ▼                                             │
│               ProcessedRecord (Pydantic)                            │
│               data/processed/{source}/{YYYY-MM-DD}.parquet          │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────────┐
│                    DATASET BUILD (src/dataset/)                      │
│                                                                     │
│  DatasetBuilder                                                     │
│  ├── Нормализация марок (Хендай → Hyundai, ВАЗ → Lada)            │
│  ├── Нормализация трансмиссии (механика → MT, вариатор → CVT)      │
│  ├── Определение типа топлива (TSI → PETROL, TDI → DIESEL)        │
│  ├── Обогащение гарантийными периодами по бренду                   │
│  ├── Расчёт within_warranty                                        │
│  └── data_quality_score (0.0 – 1.0)                               │
│          │                                                          │
│          ▼                                                          │
│  Deduplication                                                      │
│  ├── Exact: SHA256(source + source_url)                            │
│  └── Fuzzy: группа (brand, model, year, component, failure_type)   │
│             + tolerance по пробегу (5000 км)                       │
│          │                                                          │
│          ▼                                                          │
│  Validation (year, mileage, age, компоненты, severity)             │
│          │                                                          │
│          ▼                                                          │
│  data/final/failures_dataset.parquet (+CSV)                        │
└─────────────────────────────────────────────────────────────────────┘
```

### Утилиты (`src/utils/`)

| Модуль | Назначение |
|--------|-----------|
| `logging_config.py` | structlog с JSON-выводом, уровень через `LOG_LEVEL` |
| `rate_limiter.py` | Token bucket алгоритм, `async with limiter:` |
| `proxy_manager.py` | Round-robin ротация, health check через httpbin.org, авто-отключение после N ошибок |
| `user_agent.py` | Пул ~30 User-Agent строк (Chrome, Firefox, Safari, Edge), `get_random()` |

---

## Источники данных

### NHTSA — National Highway Traffic Safety Administration

- **Технология:** httpx (async REST API)
- **URL:** `https://api.nhtsa.gov/complaints/complaintsByVehicle`
- **Данные:** Жалобы владельцев на поломки (США)
- **Поток:** Makes → Models → Years (2015–2025) → Complaints
- **Поля:** марка, модель, год, пробег (конвертация миль → км × 1.60934), текст жалобы, категория компонентов, количество травм/смертей
- **Checkpoint:** сохраняет прогресс каждые 500 записей
- **Статус:** Полностью готов

### Drive2.ru — Бортжурналы

- **Технология:** Scrapy Spider
- **Данные:** Записи бортжурналов об обслуживании, ремонте и поломках
- **Поток:** Каталог → Марки → Модели → Бортжурналы (с пагинацией, до 500 страниц на модель)
- **Поля:** марка, модель, год, двигатель, трансмиссия, пробег, заголовок, текст, теги
- **Rate limit:** 0.5 RPS, DOWNLOAD_DELAY = 2.0 сек
- **Статус:** Полностью готов

### Drom.ru — Отзывы владельцев

- **Технология:** Scrapy Spider
- **Данные:** Структурированные отзывы с разделением на достоинства/недостатки
- **Поток:** Каталог → Марки → Модели → Отзывы (до 1000 на модель)
- **Поля:** марка, модель, год, заголовок, текст (достоинства + недостатки + общее), категория
- **Rate limit:** 0.33 RPS, DOWNLOAD_DELAY = 3.0 сек
- **Статус:** Полностью готов

### Otzovik.com — Отзывы об автомобилях

- **Технология:** aiohttp + BeautifulSoup4
- **URL:** `https://otzovik.com/reviews/avtomobili/`
- **Данные:** Текстовые отзывы с оценками
- **Конкурентность:** asyncio.Semaphore (по умолчанию 3 одновременных запроса)
- **Поля:** марка, модель, заголовок, текст, достоинства/недостатки
- **Batch save:** каждые 200 записей
- **Статус:** Полностью готов

### Avito.ru — Объявления

- **Технология:** Playwright (headless Chromium)
- **Данные:** Объявления о продаже автомобилей с описанием проблем
- **Антибот-защита:**
  - Обязательная ротация прокси
  - Случайные задержки 3–7 секунд между страницами
  - Имитация скролла (2–5 случайных прокруток)
  - Ротация User-Agent на каждой странице
  - Viewport: 1920×1080, locale: ru-RU
- **Поля:** марка, модель, год, пробег, двигатель, трансмиссия, цена, описание
- **Статус:** Полностью готов (может потребовать актуализации селекторов)

### Auto.ru — Отзывы

- **Технология:** Playwright (headless Chromium)
- **Данные:** Отзывы владельцев
- **Особенности:** Агрессивная антибот-защита, детекция CAPTCHA — при обнаружении `[class*='captcha']` сбор останавливается
- **Статус:** Низкий приоритет, может не работать из-за антибота

### Telegram — Марочные чаты

- **Технология:** Telethon
- **Данные:** Сообщения из тематических чатов
- **Статус:** **Stub** (NotImplementedError) — планируется: фильтрация по ключевым словам, пагинация `iter_messages()`, обработка FloodWait

---

## Структура данных

### RawRecord — Сырая запись

Входной формат от каждого коллектора. Валидируется через Pydantic.

| Поле | Тип | Описание |
|------|-----|----------|
| `source` | `str` | Идентификатор источника (nhtsa, drive2, drom, ...) |
| `source_url` | `str` | URL оригинальной записи |
| `collected_at` | `datetime` | Время сбора |
| `car_brand` | `str \| None` | Марка автомобиля |
| `car_model` | `str \| None` | Модель |
| `car_year` | `int \| None` | Год выпуска |
| `car_engine` | `str \| None` | Описание двигателя (напр. "2.0 TSI") |
| `car_transmission` | `str \| None` | Тип трансмиссии |
| `mileage_km` | `int \| None` | Пробег в км |
| `ownership_months` | `int \| None` | Срок владения в месяцах |
| `title` | `str \| None` | Заголовок записи |
| `text` | `str` | **Обязательное.** Основной текст |
| `category` | `str \| None` | Категория (review, logbook, complaint, listing) |
| `tags` | `list[str]` | Теги |
| `extra` | `dict` | Дополнительные поля (odi_number, price, pros, cons, ...) |

### ProcessedRecord — Обработанная запись

Результат NLP-пайплайна. Содержит извлечённые сущности и классификацию.

| Поле | Тип | Описание |
|------|-----|----------|
| `raw_id` | `str` | SHA256 хеш `source:source_url` |
| `source` | `str` | Источник |
| `car_brand`, `car_model`, `car_year` | — | Информация об авто |
| `car_engine`, `car_transmission` | — | Силовой агрегат |
| `mileage_km`, `ownership_months` | — | Пробег и срок владения |
| `component` | `str` | Компонент (ENGINE, BRAKES, ...) — из таксономии |
| `sub_component` | `str \| None` | Подкомпонент |
| `failure_type` | `str` | Тип дефекта (WEAR, BREAKAGE, ...) |
| `severity` | `str` | Серьёзность (LOW, MEDIUM, HIGH, CRITICAL) |
| `is_warranty` | `bool \| None` | Упоминание гарантии в тексте |
| `repair_cost_rub` | `float \| None` | Стоимость ремонта (₽) |
| `confidence` | `float` | Уверенность классификации (0.0–1.0) |
| `text_language` | `str` | Язык текста (ru / en / other) |
| `processed_at` | `datetime` | Время обработки |

### Итоговый датасет — Финальные колонки

| Поле | Описание |
|------|----------|
| `record_id` | Уникальный идентификатор |
| `source` | Источник данных |
| `brand` | Нормализованная марка (Hyundai, не Хендай) |
| `model` | Нормализованная модель |
| `year` | Год выпуска |
| `engine_type` | Описание двигателя |
| `engine_fuel` | Тип топлива (PETROL, DIESEL, HYBRID, ELECTRIC) |
| `transmission` | Нормализованная трансмиссия (MT, AT, CVT, DSG, ROBOT, AMT) |
| `mileage_km` | Пробег (км) |
| `car_age_months` | Возраст авто (месяцы) |
| `component` | Компонент (из 14 категорий таксономии) |
| `sub_component` | Подкомпонент |
| `failure_type` | Тип дефекта (из 10 типов таксономии) |
| `severity` | Серьёзность |
| `is_warranty` | Упоминание гарантии в тексте |
| `warranty_period_months` | Гарантийный срок марки (мес) |
| `within_warranty` | Поломка произошла в гарантийный период (bool) |
| `repair_cost_rub` | Стоимость ремонта |
| `country` | Страна производителя |
| `data_quality_score` | Оценка полноты данных (0.0–1.0) |

### Хранение Parquet

```
data/
├── raw/                  # Сырые данные от коллекторов
│   ├── nhtsa/
│   │   ├── 2026-03-28.parquet
│   │   └── .checkpoint.json
│   ├── drive2/
│   ├── drom/
│   └── ...
├── processed/            # После NLP-обработки
│   ├── nhtsa/
│   └── ...
└── final/                # Итоговый датасет
    ├── failures_dataset.parquet
    └── failures_dataset.csv
```

- Сжатие: snappy
- Партиционирование: по источнику (директория) и дате (файл)
- Каждый коллектор поддерживает `.checkpoint.json` для инкрементального сбора

---

## NLP-пайплайн

### 1. TextCleaner

Последовательная очистка текста:

1. Удаление HTML-тегов (`<[^>]+>`)
2. Нормализация Unicode (NFKC)
3. Удаление URL (`https?://\S+`)
4. Удаление эмодзи (Unicode-блоки)
5. Нормализация пробелов
6. Детекция языка (langdetect, с fallback на кириллицу/латиницу)
7. Фильтрация коротких текстов (< 20 символов)

### 2. SpacyExtractor

Извлечение сущностей из текста:

| Сущность | Метод | Примеры паттернов |
|----------|-------|-------------------|
| Пробег | Regex | `85 тыс км`, `120000 км`, `50k km` |
| Стоимость ремонта | Regex | `45000 руб`, `15 тыс.р.`, `30 000 ₽` |
| Срок владения | Regex | `8 месяцев`, `3 года`, `2 years` |
| Гарантия | Keywords | `гарантия`, `warranty`, `по гарантии` |
| Компоненты | Taxonomy matching | Синонимы из `taxonomy.yaml` (case-insensitive) |
| Организации | spaCy NER | Сущности с меткой `ORG` |

Модели spaCy загружаются лениво и кешируются (`@lru_cache`): `ru_core_news_lg` (~500 МБ) для русского, `en_core_web_sm` для английского.

### 3. LLMClassifier (опционально)

Классификация через LLM для повышения точности определения компонента и типа дефекта.

**Два бэкенда:**

| Бэкенд | Модели | Batching | Rate limit |
|--------|--------|----------|-----------|
| OpenRouter | Llama 3.1 8B (free), Gemma 2 9B (fallback) | 5 текстов | 20 RPM |
| Ollama | llama3.1:8b (локально) | 3 текста | Без ограничений |

**Промпты** (`config/nlp_prompts.yaml`):
- System: эксперт-автомеханик, инструкции на русском
- User: текст(ы) + шаблон → JSON-ответ с 8 полями

**JSON-извлечение:** regex-поиск `[...]` или `{...}` в ответе LLM, fallback при невалидном JSON (бесплатные модели часто добавляют текст вокруг JSON).

**Приоритет при слиянии:** LLM (если confidence > 0.3) > spaCy > метаданные записи.

---

## Сборка датасета

### Нормализация (DatasetBuilder)

| Операция | Пример |
|----------|--------|
| Марка (рус → англ) | `Хендай → Hyundai`, `БМВ → BMW`, `ВАЗ → Lada` |
| Трансмиссия | `механика → MT`, `автомат → AT`, `вариатор → CVT`, `робот → ROBOT` |
| Топливо | `2.0 TSI → PETROL`, `2.0 TDI → DIESEL`, `гибрид → HYBRID` |
| Гарантийный период | По бренду из `taxonomy.yaml` |

### Data Quality Score

| Поле заполнено | Вклад в оценку |
|---------------|---------------|
| `mileage_km` | +0.30 |
| `year` | +0.20 |
| `engine_type` | +0.15 |
| `transmission` | +0.15 |
| `confidence > 0.8` | +0.10 |
| `repair_cost_rub` | +0.10 |
| **Итого (максимум)** | **1.00** |

### Дедупликация

1. **Exact** — SHA256(`source:source_url`), удаляет полные дубли
2. **Fuzzy** — группировка по (brand, model, year, component, failure_type), удаляет записи с разницей пробега ≤ 5000 км

### Валидация

| Правило | Допустимый диапазон |
|---------|-------------------|
| Год выпуска | 2000–2027 |
| Пробег | 0–1 000 000 км |
| Возраст авто | 0–312 мес (26 лет) |
| Пробег/месяц (plausibility) | ≤ 5000 км/мес |
| Компонент | 14 значений таксономии |
| Тип дефекта | 10 значений таксономии |
| Серьёзность | LOW, MEDIUM, HIGH, CRITICAL |

---

## Таксономия

### 14 категорий компонентов

`ENGINE`, `TRANSMISSION`, `SUSPENSION`, `BRAKES`, `ELECTRICAL`, `BODY`, `INTERIOR`, `COOLING`, `FUEL_SYSTEM`, `EXHAUST`, `STEERING`, `CLIMATE`, `WHEELS_TIRES`, `OTHER`

Каждый компонент имеет подкомпоненты и синонимы на русском и английском (определены в `config/taxonomy.yaml`).

### 10 типов дефектов

`WEAR`, `BREAKAGE`, `LEAK`, `ELECTRICAL_FAULT`, `CORROSION`, `MANUFACTURING_DEFECT`, `SOFTWARE_BUG`, `NOISE`, `VIBRATION`, `OTHER`

### Гарантийные периоды

| Группа | Марки | Срок | Пробег |
|--------|-------|------|--------|
| Расширенная | Hyundai, Kia, Omoda, Exeed | 60 мес | 150 000 км |
| Стандартная | Toyota, Lexus, Nissan, Honda, Mazda, Ford, Chevrolet, Renault, Mitsubishi, Subaru, Suzuki, Lada, Geely, Chery, Changan | 36 мес | 100 000 км |
| Минимальная | VW, Skoda, BMW, Mercedes, Audi, Peugeot, Citroen | 24 мес | 100 000 км |

---

## Запуск локально

### Требования

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (менеджер пакетов)
- Для Playwright-коллекторов: Chromium (установится автоматически)
- Для spaCy: ~500 МБ на модель `ru_core_news_lg`
- Для Ollama (опционально): [ollama.com](https://ollama.com), модель `llama3.1:8b`

### Установка

```bash
# 1. Клонировать репозиторий
git clone <repo-url>
cd auto-failure-dataset

# 2. Установить зависимости
uv sync --all-extras

# 3. Установить Playwright-браузеры (для Avito, Auto.ru)
uv run playwright install chromium

# 4. Установить модели spaCy
uv run python -m spacy download ru_core_news_lg
uv run python -m spacy download en_core_web_sm

# 5. Скопировать и заполнить переменные окружения
cp .env.example .env
# Отредактировать .env — заполнить OPENROUTER_API_KEY (если нужна LLM-классификация)
```

### Полный цикл

```bash
# Шаг 1: Сбор данных из NHTSA (1000 записей для начала)
uv run python scripts/run_collection.py --source nhtsa --max-records 1000

# Шаг 2: NLP-обработка собранных данных
uv run python scripts/run_processing.py --source nhtsa

# (Опционально) С LLM-классификацией — нужен OPENROUTER_API_KEY в .env
uv run python scripts/run_processing.py --source nhtsa --use-llm

# Шаг 3: Сборка итогового датасета
uv run python scripts/run_build_dataset.py --min-quality 0.5 --export-csv
```

### Инкрементальный сбор

Коллекторы поддерживают checkpoint-файлы (`.checkpoint.json`), позволяющие продолжить сбор с места остановки:

```bash
# Первый запуск — собирает и сохраняет checkpoint
uv run python scripts/run_collection.py --source nhtsa --max-records 5000

# Последующие запуски — продолжает с checkpoint
uv run python scripts/run_collection.py --source nhtsa --max-records 5000 --incremental
```

### Сбор из всех источников

```bash
# Запустить все включённые коллекторы (enabled: true в sources.yaml)
uv run python scripts/run_collection.py --all

# Обработать всё
uv run python scripts/run_processing.py --all --use-llm

# Собрать финальный датасет
uv run python scripts/run_build_dataset.py --min-quality 0.5 --export-csv
```

---

## Запуск на VPS

### Требования к серверу

- **ОС:** Ubuntu 22.04+ / Debian 12+
- **RAM:** минимум 2 ГБ (4+ ГБ если используется spaCy + Ollama)
- **CPU:** 2+ ядра
- **Диск:** 10+ ГБ (данные растут со временем)
- Python 3.12+

### Установка на VPS

```bash
# 1. Обновить систему
sudo apt update && sudo apt upgrade -y

# 2. Установить Python 3.12 и зависимости
sudo apt install -y python3.12 python3.12-venv git

# 3. Установить uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# 4. Клонировать репозиторий
git clone <repo-url>
cd auto-failure-dataset

# 5. Установить зависимости
uv sync --all-extras

# 6. Установить Playwright-браузеры и системные зависимости
sudo uv run playwright install-deps
uv run playwright install chromium

# 7. Установить spaCy модели
uv run python -m spacy download ru_core_news_lg
uv run python -m spacy download en_core_web_sm

# 8. Настроить .env
cp .env.example .env
nano .env
```

### Хранение данных на VPS

По умолчанию данные сохраняются локально в `data/` (настраивается через `DATA_DIR` в `.env`). Для надёжного хранения на VPS используйте **S3/MinIO**:

**Вариант A — Внешнее S3-хранилище (рекомендуется)**

Данные синхронизируются с S3-совместимым хранилищем (AWS S3, Yandex Object Storage, MinIO):

```bash
# Настроить S3 в .env
S3_ENDPOINT_URL=https://storage.yandexcloud.net  # Или AWS, MinIO и т.д.
S3_ACCESS_KEY=your-access-key
S3_SECRET_KEY=your-secret-key
S3_BUCKET=auto-failure-dataset

# После сбора данных — выгрузить в S3
uv run python scripts/sync_s3.py upload

# На другой машине — скачать данные
uv run python scripts/sync_s3.py download

# Синхронизировать только конкретный источник
uv run python scripts/sync_s3.py upload --prefix raw/nhtsa
```

**Вариант B — Локальный MinIO на VPS**

Если S3-хранилище недоступно, можно поднять MinIO рядом:

```bash
# Установить MinIO через Docker
docker run -d --name minio \
  -p 9000:9000 -p 9001:9001 \
  -v /opt/minio-data:/data \
  -e MINIO_ROOT_USER=minioadmin \
  -e MINIO_ROOT_PASSWORD=minioadmin \
  minio/minio server /data --console-address ":9001"

# Настроить .env
S3_ENDPOINT_URL=http://localhost:9000
S3_ACCESS_KEY=minioadmin
S3_SECRET_KEY=minioadmin
S3_BUCKET=auto-failure-dataset
```

**Вариант C — Локальный диск с rsync**

Простейший вариант — данные на диске VPS + периодический бэкап:

```bash
# Указать путь к данным
DATA_DIR=/opt/auto-failure-data

# Бэкап на другой сервер
rsync -avz /opt/auto-failure-data/ user@backup-server:/backups/auto-failure-data/
```

### Запуск через systemd (рекомендуется)

Создайте сервис для периодического сбора данных:

```bash
sudo nano /etc/systemd/system/auto-failure-collect.service
```

```ini
[Unit]
Description=Auto Failure Dataset — Data Collection
After=network.target

[Service]
Type=oneshot
User=ubuntu
WorkingDirectory=/home/ubuntu/auto-failure-dataset
ExecStart=/home/ubuntu/.local/bin/uv run python scripts/run_collection.py --all --incremental
ExecStartPost=/home/ubuntu/.local/bin/uv run python scripts/run_processing.py --all --use-llm
ExecStartPost=/home/ubuntu/.local/bin/uv run python scripts/sync_s3.py upload
Environment=DOTENV_PATH=/home/ubuntu/auto-failure-dataset/.env
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

```bash
sudo nano /etc/systemd/system/auto-failure-collect.timer
```

```ini
[Unit]
Description=Run data collection daily

[Timer]
OnCalendar=daily
Persistent=true

[Install]
WantedBy=timers.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now auto-failure-collect.timer

# Проверить статус
sudo systemctl status auto-failure-collect.timer
journalctl -u auto-failure-collect.service -f
```

### Запуск через cron (альтернатива)

```bash
crontab -e
```

```cron
# Ежедневно в 3:00 — сбор, обработка и синхронизация
0 3 * * * cd /home/ubuntu/auto-failure-dataset && /home/ubuntu/.local/bin/uv run python scripts/run_collection.py --all --incremental >> /var/log/auto-failure.log 2>&1 && /home/ubuntu/.local/bin/uv run python scripts/run_processing.py --all >> /var/log/auto-failure.log 2>&1 && /home/ubuntu/.local/bin/uv run python scripts/sync_s3.py upload >> /var/log/auto-failure.log 2>&1
```

### Ollama на VPS (опционально)

Для локальной LLM-классификации без API-ключей:

```bash
# Установить Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Загрузить модель
ollama pull llama3.1:8b

# Настроить .env
OLLAMA_BASE_URL=http://localhost:11434

# При обработке Ollama будет использоваться, если в sources.yaml:
# llm.backend: "ollama"
```

### Прокси на VPS

Для русскоязычных источников (Drive2, Drom, Otzovik, Avito) может потребоваться прокси:

```bash
# Вариант 1: Файл со списком прокси
echo "http://user:pass@proxy1:8080" >> proxies.txt
echo "socks5://user:pass@proxy2:1080" >> proxies.txt
PROXY_FILE=proxies.txt

# Вариант 2: URL со списком прокси (обновляется автоматически)
PROXY_LIST_URL=https://example.com/my-proxy-list.txt
```

Proxy manager автоматически проверяет доступность, ротирует и отключает нерабочие прокси после 3 ошибок.

---

## CLI-справка

### run_collection.py

```
uv run python scripts/run_collection.py [OPTIONS]

Опции:
  --source SOURCE    Источник: nhtsa, drive2, drom, otzovik, avito, auto_ru, telegram
  --all              Запустить все включённые источники
  --max-records N    Ограничить количество записей на источник
  --incremental      Продолжить с последнего checkpoint
  --log-level LEVEL  DEBUG, INFO, WARNING, ERROR (по умолчанию: INFO)
```

### run_processing.py

```
uv run python scripts/run_processing.py [OPTIONS]

Опции:
  --source SOURCE    Источник для обработки (или all)
  --all              Обработать все доступные источники
  --use-llm          Включить LLM-классификацию (нужен OPENROUTER_API_KEY или Ollama)
  --reprocess        Переобработать все записи (игнорировать ранее обработанные)
  --log-level LEVEL  DEBUG, INFO, WARNING, ERROR
```

### run_build_dataset.py

```
uv run python scripts/run_build_dataset.py [OPTIONS]

Опции:
  --min-quality FLOAT    Минимальный data_quality_score (0.0–1.0, по умолчанию: 0.0)
  --export-csv           Экспортировать также в CSV
  --skip-dedup           Пропустить дедупликацию
  --skip-validation      Пропустить валидацию
  --log-level LEVEL      DEBUG, INFO, WARNING, ERROR
```

### sync_s3.py

```
uv run python scripts/sync_s3.py {upload|download} [OPTIONS]

Опции:
  --bucket BUCKET    S3 bucket (по умолчанию: из S3_BUCKET в .env)
  --prefix PREFIX    Фильтр по префиксу (напр. raw/nhtsa)
  --data-dir DIR     Локальная директория данных (по умолчанию: из DATA_DIR в .env)
```

---

## Тесты и линтинг

```bash
# Запуск всех тестов (39 тестов)
uv run pytest tests/ -v

# Конкретный тестовый модуль
uv run pytest tests/test_dataset.py -v
uv run pytest tests/test_llm_classifier.py -v

# С покрытием кода
uv run pytest tests/ -v --cov=src

# Линтер
uv run ruff check src/

# Форматирование
uv run ruff format src/

# Проверка типов
uv run mypy src/
```

### Тестовые модули

| Модуль | Тесты | Покрытие |
|--------|-------|---------|
| `test_storage.py` | 8 | RawStore: save/load, batch, checkpoint, nullable |
| `test_collectors.py` | 5 | NHTSA: JSON parsing, маппинг полей |
| `test_processing.py` | 20 | TextCleaner + SpacyExtractor |
| `test_dataset.py` | 24 | DatasetBuilder, exact/fuzzy dedup, validation |
| `test_llm_classifier.py` | 15 | JSON extraction, ClassificationResult, _parse_response |

---

## Конфигурация

### Переменные окружения (`.env`)

| Переменная | Описание | Обязательна |
|-----------|----------|-------------|
| `OPENROUTER_API_KEY` | API-ключ OpenRouter (для LLM) | Нет (только с `--use-llm`) |
| `OLLAMA_BASE_URL` | URL Ollama (по умолчанию `http://localhost:11434`) | Нет |
| `S3_ENDPOINT_URL` | URL S3-совместимого хранилища | Нет |
| `S3_ACCESS_KEY` | S3 access key | Нет |
| `S3_SECRET_KEY` | S3 secret key | Нет |
| `S3_BUCKET` | Имя бакета (по умолчанию `auto-failure-dataset`) | Нет |
| `PROXY_FILE` | Путь к файлу с прокси | Нет |
| `PROXY_LIST_URL` | URL со списком прокси | Нет |
| `LOG_LEVEL` | Уровень логирования (по умолчанию `INFO`) | Нет |
| `DATA_DIR` | Директория данных (по умолчанию `data`) | Нет |
| `TELEGRAM_API_ID` | Telegram API ID (для коллектора) | Нет (stub) |
| `TELEGRAM_API_HASH` | Telegram API hash | Нет (stub) |
| `TELEGRAM_PHONE` | Телефон Telegram-аккаунта | Нет (stub) |

### Файлы конфигурации

| Файл | Описание |
|------|----------|
| `config/sources.yaml` | Параметры коллекторов (rate limit, concurrency, delays) и LLM-бэкендов |
| `config/taxonomy.yaml` | 14 компонентов, 10 типов дефектов, синонимы, гарантийные периоды, маппинг марок/трансмиссий |
| `config/nlp_prompts.yaml` | Промпты для LLM-классификации (system + user templates) |

---

## Статус реализации

### Фаза 1 — MVP ✅

- Скелет проекта, конфигурация, утилиты
- Storage (Pydantic-схемы, RawStore с Parquet)
- Коллекторы: NHTSA (REST API), Drive2 (Scrapy)
- Базовый NLP: TextCleaner, SpacyExtractor
- CLI-скрипты, EDA-ноутбук

### Фаза 2 — LLM + источники ✅

- LLM Classifier (OpenRouter + Ollama)
- Коллекторы: Drom (Scrapy), Otzovik (aiohttp)
- Telegram (stub)
- Тесты: storage, collectors, processing

### Фаза 3 — Датасет + финальные коллекторы ✅

- DatasetBuilder, дедупликация, валидация
- Playwright-коллекторы: Avito, Auto.ru
- S3-синхронизация
- Ноутбуки: NLP quality, финальный датасет
- Тесты: dataset, LLM classifier

### Что нужно доделать

- [ ] **Telegram-коллектор** — реализовать подключение через Telethon, фильтрацию по ключевым словам, обработку FloodWait
- [ ] **Auto.ru** — возможна необходимость обхода CAPTCHA или альтернативного подхода (текущая реализация может блокироваться антиботом)
- [ ] **Актуализация CSS-селекторов** — селекторы Avito, Drive2, Drom, Otzovik могут устареть при изменении вёрстки сайтов
- [ ] **Расширение тестового покрытия** — интеграционные тесты с реальными запросами (mock HTTP)
- [ ] **Мониторинг и алерты** — уведомления при падении коллекторов или критическом снижении объёма данных
- [ ] **Визуализация** — графики в ноутбуках (matplotlib/plotly) вместо текстового вывода

---

## Структура проекта

```
├── config/
│   ├── sources.yaml          # Параметры коллекторов и LLM
│   ├── taxonomy.yaml         # Компоненты, дефекты, синонимы, гарантии
│   └── nlp_prompts.yaml      # Промпты для LLM
├── scripts/
│   ├── run_collection.py     # CLI: сбор данных
│   ├── run_processing.py     # CLI: NLP-обработка
│   ├── run_build_dataset.py  # CLI: сборка датасета
│   └── sync_s3.py            # CLI: S3/MinIO синхронизация
├── src/
│   ├── collectors/           # 7 коллекторов + base + Scrapy pipeline
│   ├── storage/              # Pydantic-схемы + Parquet store
│   ├── processing/           # TextCleaner, SpacyExtractor, LLMClassifier, Pipeline
│   ├── dataset/              # Builder, deduplication, validation
│   └── utils/                # Логирование, rate limiter, proxy, UA
├── tests/                    # 72 теста (pytest + pytest-asyncio)
├── notebooks/                # EDA и анализ качества
├── data/                     # Данные (raw → processed → final)
├── pyproject.toml            # Зависимости и конфигурация инструментов
├── .env.example              # Шаблон переменных окружения
└── README.md
```
