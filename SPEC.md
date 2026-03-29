# Auto Failure Prediction Dataset — Project Specification

## Цель проекта

Собрать датасет о поломках, сервисном обслуживании и ремонтах автомобилей из множества открытых источников для построения модели прогнозирования поломки автомобиля в течение гарантийного срока эксплуатации.

---

## Структура проекта

```
auto-failure-dataset/
├── README.md
├── pyproject.toml
├── .env.example                  # шаблон переменных окружения
├── .env                          # секреты (в .gitignore)
├── config/
│   ├── sources.yaml              # конфигурация источников данных
│   ├── nlp_prompts.yaml          # промпты для LLM-классификации
│   └── taxonomy.yaml             # таксономия узлов/компонентов и типов дефектов
├── src/
│   ├── __init__.py
│   ├── collectors/               # модуль сбора данных
│   │   ├── __init__.py
│   │   ├── base.py               # абстрактный базовый коллектор
│   │   ├── drive2.py             # парсер drive2.ru (Scrapy)
│   │   ├── drom.py               # парсер drom.ru/forum (Scrapy)
│   │   ├── otzovik.py            # парсер otzovik.com (aiohttp + BS4)
│   │   ├── nhtsa.py              # NHTSA Complaints API клиент
│   │   ├── telegram_collector.py # сбор из Telegram-каналов (Telethon)
│   │   ├── avito.py              # парсер avito.ru (Playwright)
│   │   └── auto_ru.py            # парсер auto.ru (Playwright)
│   ├── storage/                  # модуль хранения
│   │   ├── __init__.py
│   │   ├── raw_store.py          # сохранение сырых данных в Parquet
│   │   └── schemas.py            # Pydantic-схемы валидации
│   ├── processing/               # NLP-обработка
│   │   ├── __init__.py
│   │   ├── text_cleaner.py       # очистка и нормализация текстов
│   │   ├── spacy_extractor.py    # извлечение сущностей через spaCy
│   │   ├── llm_classifier.py     # классификация через OpenRouter API
│   │   └── pipeline.py           # оркестрация NLP-пайплайна
│   ├── dataset/                  # сборка итогового датасета
│   │   ├── __init__.py
│   │   ├── builder.py            # трансформация сырых → итоговый датасет
│   │   ├── deduplication.py      # дедупликация записей
│   │   └── validation.py         # валидация качества данных
│   └── utils/
│       ├── __init__.py
│       ├── rate_limiter.py       # rate limiting для запросов
│       ├── proxy_manager.py      # ротация прокси
│       ├── user_agent.py         # ротация User-Agent
│       └── logging_config.py     # настройка логирования
├── data/
│   ├── raw/                      # сырые Parquet-файлы по источникам
│   │   ├── drive2/
│   │   ├── drom/
│   │   ├── otzovik/
│   │   ├── nhtsa/
│   │   ├── telegram/
│   │   ├── avito/
│   │   └── auto_ru/
│   ├── processed/                # обработанные NLP данные
│   └── final/                    # итоговый датасет
│       └── failures_dataset.parquet
├── notebooks/
│   ├── 01_eda_raw.ipynb          # EDA сырых данных
│   ├── 02_nlp_quality.ipynb      # оценка качества NLP-извлечения
│   └── 03_final_dataset.ipynb    # анализ итогового датасета
├── tests/
│   ├── test_collectors.py
│   ├── test_storage.py
│   ├── test_processing.py
│   └── test_dataset.py
└── scripts/
    ├── run_collection.py         # запуск сбора данных
    ├── run_processing.py         # запуск NLP-обработки
    └── run_build_dataset.py      # сборка итогового датасета
```

---

## Стек технологий

| Категория | Инструмент | Назначение |
|-----------|-----------|------------|
| Язык | Python 3.12+ | — |
| Парсинг (статика) | Scrapy 2.11+ | drive2.ru, drom.ru |
| Парсинг (HTTP) | aiohttp 3.9+ + BeautifulSoup4 | otzovik.com, лёгкие источники |
| Парсинг (динамика) | Playwright | avito.ru, auto.ru (JS-рендеринг) |
| Telegram | Telethon 1.36+ | выгрузка сообщений из каналов/чатов |
| API-клиент | httpx 0.27+ | NHTSA API, OpenRouter API |
| Хранение | PyArrow / Parquet | сырые и финальные данные |
| Валидация | Pydantic 2.x | схемы данных |
| NLP (локальное) | spaCy 3.7+ (ru_core_news_lg) | NER, лемматизация, POS-теги |
| NLP (LLM) | OpenRouter API (бесплатные модели) | классификация компонентов и дефектов |
| Конфигурация | PyYAML + python-dotenv | управление конфигами и секретами |
| Линтинг | Ruff | линтинг + форматирование |
| Типизация | mypy (strict) | статическая типизация |
| Тесты | pytest + pytest-asyncio | тестирование |
| Логирование | structlog | структурированные логи |

---

## Модуль 1: Collectors (сбор данных)

### 1.1 Базовый коллектор (`base.py`)

```python
from abc import ABC, abstractmethod
from pydantic import BaseModel
from datetime import datetime

class RawRecord(BaseModel):
    """Единая схема сырой записи от любого источника."""
    source: str                      # имя источника: "drive2", "nhtsa", ...
    source_url: str                  # URL исходной страницы
    collected_at: datetime           # время сбора
    car_brand: str | None = None
    car_model: str | None = None
    car_year: int | None = None
    car_engine: str | None = None    # "2.0 TSI", "1.6 MPI", ...
    car_transmission: str | None = None  # "MT", "AT", "CVT", "DSG", "AMT"
    mileage_km: int | None = None
    ownership_months: int | None = None  # срок владения в месяцах
    title: str | None = None         # заголовок записи
    text: str                        # полный текст описания
    category: str | None = None      # категория (если есть на источнике)
    tags: list[str] = []             # теги (если есть)
    extra: dict = {}                 # специфичные для источника поля

class BaseCollector(ABC):
    """Абстрактный базовый класс для всех коллекторов."""

    @abstractmethod
    async def collect(self, **kwargs) -> list[RawRecord]:
        ...

    @abstractmethod
    def get_source_name(self) -> str:
        ...
```

### 1.2 Drive2.ru (`drive2.py`)

**Тип:** Scrapy Spider

**Что парсим:**
- Бортжурналы (logbook entries) — основной источник
- URL-паттерн: `https://www.drive2.ru/l/{brand}/{model}/logbook/`
- Карточка автомобиля: марка, модель, год, двигатель, КПП
- Записи бортжурнала: заголовок, текст, категория (ТО, ремонт, тюнинг, etc.), пробег, дата

**Стратегия обхода:**
1. Стартовая точка — каталог марок: `https://www.drive2.ru/cars/`
2. Для каждой марки → список моделей
3. Для каждой модели → пагинация по бортжурналам
4. Фильтрация: только категории "Ремонт и обслуживание", "Поломка", "ТО"
5. Глубина: последние 5 лет записей (от текущей даты)

**Rate limiting:** 1 запрос / 2 секунды, ротация User-Agent

**Целевой объём:** ~500K-1M записей

### 1.3 Drom.ru (`drom.py`)

**Тип:** Scrapy Spider

**Что парсим:**
- Раздел отзывов владельцев: `https://www.drom.ru/reviews/{brand}/{model}/`
- Структурированные отзывы с полями: достоинства, недостатки, общее впечатление
- Характеристики авто: год, двигатель, КПП, пробег на момент отзыва

**Стратегия обхода:**
1. Каталог марок → модели → пагинация отзывов
2. Парсинг структурированных блоков отзыва
3. Поле "недостатки" — главный источник информации о поломках

**Rate limiting:** 1 запрос / 3 секунды

**Целевой объём:** ~200K-500K отзывов

### 1.4 Otzovik.com (`otzovik.py`)

**Тип:** aiohttp + BeautifulSoup4

**Что парсим:**
- Категория "Автомобили" → подкатегории по маркам
- Каждый отзыв: рейтинг, текст, достоинства/недостатки, дата, характеристики авто
- URL-паттерн: `https://otzovik.com/reviews/{brand}_{model}/`

**Rate limiting:** 1 запрос / 2 секунды, concurrent requests: 3

**Целевой объём:** ~100K-200K отзывов

### 1.5 NHTSA Complaints API (`nhtsa.py`)

**Тип:** REST API (httpx)

**API Endpoint:** `https://api.nhtsa.gov/complaints/complaintsByVehicle`

**Параметры запроса:**
- `make` — марка
- `model` — модель
- `modelYear` — год выпуска

**Структура ответа:** JSON с полями:
- `components` — затронутый компонент (ENGINE, BRAKES, ELECTRICAL, etc.)
- `summary` — описание жалобы
- `dateOfIncident` — дата инцидента
- `odiNumber` — уникальный ID
- `mileage` — пробег на момент жалобы
- `dateComplaintFiled` — дата подачи жалобы
- `numberOfDeaths`, `numberOfInjuries` — последствия

**Стратегия сбора:**
1. Получить список всех марок: `https://api.nhtsa.gov/products/vehicle/makes`
2. Для каждой марки — список моделей
3. Для каждой модели — список годов
4. Для каждой комбинации (марка, модель, год) — все жалобы
5. Фильтрация: годы выпуска 2015-2025

**Rate limiting:** 5 запросов / секунду (API-лимит)

**Целевой объём:** ~1-2M жалоб

### 1.6 Telegram (`telegram_collector.py`)

**Тип:** Telethon

**Целевые каналы/группы (примеры):**
- Марочные чаты: `@kia_owners`, `@hyundai_club_ru`, `@toyota_owners_ru`, etc.
- Тематические каналы: `@autoremontru`, `@avtopodbor_rf`
- Список каналов задаётся в `config/sources.yaml`

**Стратегия сбора:**
1. Подключение через Telethon с пользовательским аккаунтом (api_id, api_hash из .env)
2. Итерация по сообщениям канала с пагинацией (`iter_messages`)
3. Фильтрация: сообщения содержащие ключевые слова (поломка, сломался, замена, ремонт, гарантия, дефект, отзывная, etc.)
4. Глубина: последние 2 года сообщений

**Rate limiting:** соблюдение Telegram FloodWait

**Целевой объём:** ~50K-200K сообщений

### 1.7 Avito.ru (`avito.py`)

**Тип:** Playwright (headless Chromium)

**Что парсим:**
- Объявления о продаже авто с упоминанием ремонтов в описании
- URL: `https://www.avito.ru/rossiya/avtomobili/{brand}/{model}`
- Поля: марка, модель, год, пробег, цена, описание, характеристики

**Стратегия обхода:**
1. Поиск по категории "Автомобили" с фильтрами по марке/модели
2. Пагинация по результатам
3. Заход на страницу каждого объявления для полного описания
4. NLP-фильтрация: отбор только тех объявлений, где в описании упоминаются ремонты/замены

**Антибот:** ротация прокси, случайные задержки 3-7 сек, имитация скролла

**Целевой объём:** ~100K-300K объявлений

### 1.8 Auto.ru (`auto_ru.py`)

**Тип:** Playwright (headless Chromium)

**Что парсим:**
- Объявления о продаже + история обслуживания (если доступна)
- Раздел "Отзывы владельцев": `https://auto.ru/reviews/{brand}/{model}/`

**Примечание:** Auto.ru имеет агрессивную защиту (капча, fingerprinting). Этот коллектор — низкий приоритет, реализовать в последнюю очередь. Возможна необходимость использования premium-прокси или отказ от этого источника.

**Целевой объём:** best-effort

---

## Модуль 2: Storage (хранение сырых данных)

### 2.1 Формат хранения

**Parquet** с партицированием по источнику и дате сбора.

```
data/raw/
├── drive2/
│   ├── 2026-03-29.parquet
│   ├── 2026-03-30.parquet
│   └── ...
├── nhtsa/
│   ├── 2026-03-29.parquet
│   └── ...
└── ...
```

### 2.2 Схема Parquet (`schemas.py`)

Каждый файл содержит записи формата `RawRecord` (см. секцию 1.1), сериализованные через PyArrow.

**Колонки Parquet-файла:**

| Колонка | Тип | Описание |
|---------|-----|----------|
| source | string | Имя источника |
| source_url | string | URL записи |
| collected_at | timestamp | Время сбора |
| car_brand | string (nullable) | Марка |
| car_model | string (nullable) | Модель |
| car_year | int32 (nullable) | Год выпуска |
| car_engine | string (nullable) | Двигатель |
| car_transmission | string (nullable) | КПП |
| mileage_km | int32 (nullable) | Пробег |
| ownership_months | int32 (nullable) | Срок владения |
| title | string (nullable) | Заголовок |
| text | string | Текст записи |
| category | string (nullable) | Категория источника |
| tags | list\<string\> | Теги |
| extra | string (JSON) | Доп. поля |

### 2.3 Raw Store (`raw_store.py`)

```python
class RawStore:
    """Менеджер хранения сырых данных в Parquet."""

    def __init__(self, base_path: str = "data/raw"):
        ...

    def save_batch(self, records: list[RawRecord], source: str) -> Path:
        """Сохранить батч записей в Parquet с автоматическим партицированием по дате."""
        ...

    def load_source(self, source: str, date_from: date | None = None, date_to: date | None = None) -> pd.DataFrame:
        """Загрузить данные источника за период."""
        ...

    def get_stats(self) -> dict[str, int]:
        """Статистика: количество записей по каждому источнику."""
        ...
```

### 2.4 Инкрементальный сбор

Каждый коллектор хранит состояние последнего сбора (last checkpoint) в файле `data/raw/{source}/.checkpoint.json`:

```json
{
  "last_collected_at": "2026-03-29T14:30:00",
  "last_page": 142,
  "last_url": "https://...",
  "total_records": 15230
}
```

При повторном запуске коллектор продолжает с последнего чекпоинта, избегая дублирования.

---

## Модуль 3: Processing (NLP-обработка)

### 3.1 Общий пайплайн

```
Сырой текст
    → text_cleaner (очистка, нормализация)
    → spacy_extractor (NER: пробег, компоненты, даты)
    → llm_classifier (классификация узла и типа дефекта через OpenRouter)
    → структурированная запись
```

### 3.2 Text Cleaner (`text_cleaner.py`)

**Операции:**
1. Удаление HTML-тегов (если остались)
2. Нормализация Unicode (NFKC)
3. Удаление эмодзи и спецсимволов (сохраняя цифры, единицы измерения)
4. Нормализация пробелов и переносов строк
5. Удаление рекламных вставок и шаблонных подписей
6. Фильтрация по минимальной длине (< 20 символов → отбрасываем)
7. Определение языка (langdetect) → пометка ru/en/other

### 3.3 spaCy Extractor (`spacy_extractor.py`)

**Модель:** `ru_core_news_lg` (для русских текстов), `en_core_web_sm` (для NHTSA)

**Извлекаемые сущности:**

| Сущность | Паттерн | Пример |
|----------|---------|--------|
| Пробег | `\d+[\s]*(тыс|тысяч|км|k|miles)` | "на 45 тыс. км", "at 30k miles" |
| Срок владения | `\d+[\s]*(мес|месяц|год|лет|month|year)` | "через 8 месяцев" |
| Компонент (грубо) | Словарь автокомпонентов + fuzzy matching | "турбина", "ТНВД", "ступичный подшипник" |
| Стоимость ремонта | `\d+[\s]*(руб|₽|\$|тыс\.?\s*руб)` | "замена за 15 тыс. руб." |
| Дилер/сервис | NER (ORG) + паттерны | "у официалов", "в Рольфе" |
| Гарантия | ключевые слова | "по гарантии", "гарантийный случай", "warranty" |

**Словарь автокомпонентов** задаётся в `config/taxonomy.yaml` и содержит:
- Иерархию компонентов (двигатель → турбина, ТНВД, форсунки, цепь ГРМ, ...)
- Синонимы и сленг (коробас → КПП, мотор → двигатель, ходовка → подвеска, ...)
- Английские эквиваленты для NHTSA

### 3.4 LLM Classifier (`llm_classifier.py`)

**API:** OpenRouter (бесплатные модели)

**Конфигурация:**
```yaml
# config/sources.yaml → openrouter section
openrouter:
  base_url: "https://openrouter.ai/api/v1/chat/completions"
  api_key_env: "OPENROUTER_API_KEY"
  model: "meta-llama/llama-3.1-8b-instruct:free"  # или другая бесплатная модель
  fallback_model: "google/gemma-2-9b-it:free"
  max_tokens: 512
  temperature: 0.1
  batch_size: 10          # записей на один промпт
  requests_per_minute: 20 # rate limit для бесплатного тира
```

**Промпт для классификации** (`config/nlp_prompts.yaml`):

```yaml
component_classification:
  system: |
    Ты — эксперт по автомобилям. Тебе дан текст описания поломки или ремонта автомобиля.
    Извлеки структурированную информацию и верни ТОЛЬКО валидный JSON без пояснений.
  user_template: |
    Текст: "{text}"

    Извлеки из текста:
    1. component — основной узел/компонент (из списка: ENGINE, TRANSMISSION, SUSPENSION, BRAKES, ELECTRICAL, BODY, INTERIOR, COOLING, FUEL_SYSTEM, EXHAUST, STEERING, CLIMATE, WHEELS_TIRES, OTHER)
    2. sub_component — уточнение компонента (например: turbocharger, timing_chain, alternator, etc.)
    3. failure_type — тип дефекта (из списка: WEAR, BREAKAGE, LEAK, ELECTRICAL_FAULT, CORROSION, MANUFACTURING_DEFECT, SOFTWARE_BUG, NOISE, VIBRATION, OTHER)
    4. severity — серьёзность (LOW, MEDIUM, HIGH, CRITICAL)
    5. is_warranty — был ли ремонт по гарантии (true/false/unknown)
    6. mileage_km — пробег на момент поломки (число или null)
    7. repair_cost_rub — стоимость ремонта в рублях (число или null)
    8. confidence — твоя уверенность в извлечении (0.0 - 1.0)

    Ответ строго в JSON:
```

**Батчинг:** для экономии токенов группируем по 5-10 коротких текстов в один запрос с нумерацией, просим вернуть массив JSON.

**Обработка ответов:**
1. Парсинг JSON из ответа LLM (с обработкой ошибок парсинга)
2. Валидация через Pydantic-схему
3. Записи с `confidence < 0.5` помечаются для ручной проверки
4. Fallback: если основная модель недоступна → переключение на `fallback_model`
5. Retry-логика: 3 попытки с экспоненциальным backoff

### 3.5 Pipeline Orchestrator (`pipeline.py`)

```python
class ProcessingPipeline:
    """Оркестратор NLP-пайплайна."""

    def __init__(self, config: PipelineConfig):
        self.cleaner = TextCleaner()
        self.spacy_extractor = SpacyExtractor(model_name=config.spacy_model)
        self.llm_classifier = LLMClassifier(config.openrouter)

    async def process_batch(self, records: list[RawRecord]) -> list[ProcessedRecord]:
        """Обработать батч записей через весь пайплайн."""
        cleaned = [self.cleaner.clean(r.text) for r in records]
        spacy_results = [self.spacy_extractor.extract(t) for t in cleaned]
        llm_results = await self.llm_classifier.classify_batch(cleaned)
        return self._merge_results(records, spacy_results, llm_results)

    async def run(self, source: str | None = None):
        """Запустить обработку всех необработанных записей."""
        ...
```

### 3.6 Схема обработанной записи

```python
class ProcessedRecord(BaseModel):
    """Запись после NLP-обработки."""
    raw_id: str                          # hash от source_url для связи с сырыми данными
    source: str
    car_brand: str | None
    car_model: str | None
    car_year: int | None
    car_engine: str | None
    car_transmission: str | None
    mileage_km: int | None               # объединение spaCy + metadata
    ownership_months: int | None
    component: str                        # ENGINE, BRAKES, ...
    sub_component: str | None             # turbocharger, timing_chain, ...
    failure_type: str                     # WEAR, BREAKAGE, LEAK, ...
    severity: str                         # LOW, MEDIUM, HIGH, CRITICAL
    is_warranty: bool | None              # ремонт по гарантии
    repair_cost_rub: float | None
    confidence: float                     # уверенность NLP-извлечения
    text_language: str                    # ru / en
    processed_at: datetime
```

Хранение: `data/processed/{source}/{date}.parquet`

---

## Модуль 4: Dataset Builder (итоговый датасет)

### 4.1 Целевая схема итогового датасета

Файл: `data/final/failures_dataset.parquet`

Одна строка = одно событие (автомобиль × поломка).

| Колонка | Тип | Описание |
|---------|-----|----------|
| record_id | string | UUID записи |
| source | string | Источник данных |
| brand | string | Марка автомобиля (нормализованная) |
| model | string | Модель (нормализованная) |
| year | int | Год выпуска |
| engine_type | string | Тип двигателя: "2.0 TSI", "1.6 MPI" |
| engine_fuel | string | Топливо: PETROL, DIESEL, HYBRID, ELECTRIC |
| transmission | string | КПП: MT, AT, CVT, DSG, AMT, ROBOT |
| mileage_km | int | Пробег на момент поломки |
| car_age_months | int | Возраст автомобиля в месяцах на момент поломки |
| component | string | Узел/компонент (таксономия уровень 1) |
| sub_component | string | Подкомпонент (таксономия уровень 2) |
| failure_type | string | Тип дефекта |
| severity | string | Серьёзность |
| is_warranty | bool | На гарантии (да/нет) |
| warranty_period_months | int | Гарантийный срок для данной марки/модели |
| within_warranty | bool | Поломка произошла в пределах гарантийного срока |
| repair_cost_rub | float (nullable) | Стоимость ремонта |
| country | string | Рынок: RU, US |
| data_quality_score | float | Оценка качества записи (0-1) |

### 4.2 Нормализация (`builder.py`)

**Нормализация марок и моделей:**
- Справочник маппинга: "Хендай" → "Hyundai", "Тойота" → "Toyota", "Шкода" → "Skoda"
- Fuzzy matching для опечаток (Levenshtein distance ≤ 2)
- Каноническая форма: "Hyundai Solaris", "Kia Rio", "Toyota Camry"

**Нормализация двигателей:**
- Паттерн: `{объём}L {тип}` → "2.0L Turbo Petrol"
- Маппинг сленга: "дизель" → DIESEL, "бензин" → PETROL, "гибрид" → HYBRID

**Нормализация КПП:**
- Маппинг: "механика" → MT, "автомат" → AT, "вариатор" → CVT, "робот" → ROBOT, "DSG" → DSG

**Нормализация компонентов:**
- Приведение к единой таксономии из `config/taxonomy.yaml`
- Два уровня: component (14 категорий) → sub_component (~100 подкатегорий)

### 4.3 Дедупликация (`deduplication.py`)

**Стратегия:**
1. Точные дубли: hash(source + source_url)
2. Нечёткие дубли: один и тот же автомобиль (марка + модель + год + двигатель + КПП) с одинаковой поломкой (component + failure_type) на схожем пробеге (±5000 км) — считаем потенциальным дублем
3. Кросс-источниковая дедупликация: один владелец мог написать и на drive2, и на drom — fuzzy matching по совокупности признаков

### 4.4 Валидация качества (`validation.py`)

**Правила валидации:**
- `year` в диапазоне 2000-2026
- `mileage_km` в диапазоне 0-1_000_000
- `car_age_months` в диапазоне 0-312 (26 лет)
- `component` из допустимого справочника
- `mileage_km` / `car_age_months` — проверка на правдоподобность (< 5000 км/мес)
- `confidence >= 0.5` для попадания в итоговый датасет

**Метрика data_quality_score:**
```
score = (
    0.3 * has_mileage +
    0.2 * has_year +
    0.15 * has_engine +
    0.15 * has_transmission +
    0.1 * (confidence > 0.8) +
    0.1 * has_repair_cost
)
```

### 4.5 Обогащение данными о гарантии

Справочник гарантийных сроков по маркам (хранится в `config/taxonomy.yaml`):

```yaml
warranty_periods:
  Hyundai: { months: 60, mileage_km: 150000 }
  Kia: { months: 60, mileage_km: 150000 }
  Toyota: { months: 36, mileage_km: 100000 }
  Volkswagen: { months: 24, mileage_km: 100000 }
  # ...
```

Поле `within_warranty` вычисляется:
```python
within_warranty = (
    car_age_months <= warranty_periods[brand].months
    and mileage_km <= warranty_periods[brand].mileage_km
)
```

---

## Модуль 5: Utils (утилиты)

### 5.1 Rate Limiter (`rate_limiter.py`)

- Token bucket алгоритм
- Конфигурируемый per-source лимит
- async-совместимый (asyncio.Semaphore + sleep)

### 5.2 Proxy Manager (`proxy_manager.py`)

- Загрузка списка прокси из файла или API
- Ротация по round-robin
- Автоматическое исключение "мёртвых" прокси
- Поддержка HTTP/SOCKS5

### 5.3 User-Agent Rotation (`user_agent.py`)

- Пул из ~50 актуальных User-Agent строк (Chrome, Firefox, Safari)
- Случайный выбор при каждом запросе

### 5.4 Logging (`logging_config.py`)

- structlog с JSON-выводом
- Уровни: DEBUG (разработка), INFO (продакшн)
- Метрики: количество собранных записей, ошибки, время сбора

---

## Конфигурация

### .env.example

```env
# Telegram
TELEGRAM_API_ID=
TELEGRAM_API_HASH=
TELEGRAM_PHONE=

# OpenRouter
OPENROUTER_API_KEY=

# Proxy (опционально)
PROXY_LIST_URL=
PROXY_FILE=proxies.txt

# General
LOG_LEVEL=INFO
DATA_DIR=data
```

### config/sources.yaml

```yaml
collectors:
  drive2:
    enabled: true
    rate_limit_rps: 0.5
    max_pages_per_model: 500
    categories_filter: ["repair", "maintenance", "breakdown"]
    years_depth: 5
    use_proxy: true

  drom:
    enabled: true
    rate_limit_rps: 0.33
    max_reviews_per_model: 1000
    use_proxy: true

  otzovik:
    enabled: true
    rate_limit_rps: 0.5
    concurrent_requests: 3
    use_proxy: false

  nhtsa:
    enabled: true
    rate_limit_rps: 5
    year_range: [2015, 2025]
    use_proxy: false

  telegram:
    enabled: true
    channels:
      - "@kia_owners"
      - "@hyundai_club_ru"
      - "@toyota_owners_ru"
      - "@autoremontru"
    keywords: ["поломка", "сломался", "замена", "ремонт", "гарантия", "дефект", "отзывная", "масложор", "стук", "течь"]
    history_days: 730

  avito:
    enabled: false  # включить после отладки основных источников
    rate_limit_rps: 0.2
    random_delay: [3, 7]
    use_proxy: true

  auto_ru:
    enabled: false  # низкий приоритет из-за защиты
    use_proxy: true
```

---

## Скрипты запуска

### scripts/run_collection.py

```bash
# Сбор со всех включённых источников
python scripts/run_collection.py --all

# Сбор с конкретного источника
python scripts/run_collection.py --source drive2

# Инкрементальный сбор (продолжить с последнего чекпоинта)
python scripts/run_collection.py --source nhtsa --incremental

# Ограничение по количеству
python scripts/run_collection.py --source drive2 --max-records 1000
```

### scripts/run_processing.py

```bash
# Обработка всех необработанных записей
python scripts/run_processing.py --all

# Обработка конкретного источника
python scripts/run_processing.py --source drive2

# Переобработка (игнорировать предыдущие результаты)
python scripts/run_processing.py --source nhtsa --reprocess
```

### scripts/run_build_dataset.py

```bash
# Сборка итогового датасета
python scripts/run_build_dataset.py

# С фильтрацией по качеству
python scripts/run_build_dataset.py --min-quality 0.6

# Экспорт в CSV (для удобства)
python scripts/run_build_dataset.py --export-csv
```

---

## Порядок реализации (приоритеты)

### Фаза 1 — MVP (неделя 1-2)
1. Структура проекта, конфиги, утилиты (rate_limiter, logging)
2. `RawRecord` + `RawStore` (Pydantic + Parquet)
3. Коллектор NHTSA (самый простой — чистый API)
4. Коллектор Drive2 (основной источник по объёму)
5. Базовый NLP-пайплайн (text_cleaner + spacy_extractor)
6. Jupyter notebook EDA

### Фаза 2 — NLP + дополнительные источники (неделя 3-4)
7. LLM-классификатор через OpenRouter
8. Коллектор Drom
9. Коллектор Otzovik
10. Коллектор Telegram
11. Pipeline orchestrator (полный пайплайн clean → extract → classify)

### Фаза 3 — Полный датасет (неделя 5-6)
12. Dataset builder (нормализация, дедупликация, валидация)
13. Обогащение гарантийными данными
14. Коллекторы Avito / Auto.ru (если нужны)
15. Итоговый датасет + EDA notebook
16. Тесты

---

## Требования к коду

- Python 3.12+
- Строгая типизация: mypy strict mode, все функции аннотированы
- Форматирование: Ruff (line-length=120)
- Именование: snake_case для переменных/функций, PascalCase для классов
- Docstrings: Google-style для всех публичных методов
- Async: все I/O-операции через async/await
- Ошибки: кастомные исключения, retry с backoff для сетевых операций
- Логирование: structlog, без print()
- Тесты: pytest, покрытие ≥ 70% для processing модуля
- Git: Conventional Commits (feat:, fix:, docs:, refactor:)
