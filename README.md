# ASDAMA Visual Search

> Прототип визуального поиска (**image retrieval**) игрушек **ASDAMA 3D** по фотографии в локальной базе из **140 карточек Wildberries** — с ансамблем `SigLIP-SO400M + DINOv2-Large`, вырезкой инфографики WB через `RMBG-1.4`, откалиброванным 3-исходным решением (`found` / `ambiguous` / `not_found`), CLI и локальным веб-интерфейсом.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20%2B%20CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-SigLIP--SO400M%20%2B%20DINOv2--Large-FFD21E?logo=huggingface&logoColor=black)
![RMBG](https://img.shields.io/badge/Segmentation-RMBG--1.4-6366F1)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/unittest-7%2F7%20passing-059669)

---

## Содержание

- [О проекте](#о-проекте)
- [Основные возможности](#основные-возможности)
- [Архитектура](#архитектура)
- [Логика принятия решения](#логика-принятия-решения)
- [Технологический стек](#технологический-стек)
- [Структура репозитория](#структура-репозитория)
- [Быстрый старт](#быстрый-старт)
- [Обзор REST API](#обзор-rest-api)
- [Данные и валидация](#данные-и-валидация)
- [Эволюция качества и абляция](#эволюция-качества-и-абляция)
- [Тестирование](#тестирование)
- [Производительность и железо](#производительность-и-железо)

---

## О проекте

Задача: по живому фото игрушки (например, из отзыва на Wildberries) найти соответствующую карточку в тестовой выборке из **140 товаров ASDAMA 3D** и вернуть **точное название из каталога** (не генерируемое), артикул, ссылку и фото.

Главная сложность домена: карточки Wildberries перегружены яркой инфографикой, неоновыми рамками и текстом, а фотографии покупателей сняты на телефон с разным освещением, под углом, с руки, рядом с клавиатурой или другими игрушками.

**Решение:**
- **Офлайн-индексация:** из карточек каталога (по 3 фото на товар = 420 изображений) дополнительно вырезается фон и инфографика через **`briaai/RMBG-1.4`**; строятся двойные эмбеддинги (`80% cutout + 20% orig`).
- **Живые фото из отзывов (`data/queries/`):** хранятся отдельно и **никогда не добавляются в индекс**.
- **Честные 3 исхода:** уверенное совпадение (`found`), неоднозначный случай (до 3 вариантов, `ambiguous`) и отсутствие товара в базе (`not_found`), плюс раскрывающийся список **топ-10 потенциальных совпадений** для прозрачности.

---

## Основные возможности

- **Поиск через CLI и веб-интерфейс:** drag-and-drop, выбор файла или вставка скриншота из буфера через **`Ctrl+V`** с автозапуском поиска.
- **Точные данные из каталога:** название, артикул `nm_id` и ссылка берутся строго из `data/catalog.csv`.
- **Пояснение причины решения (`reason`):** под статусом выводится короткое объяснение, почему сработал именно этот исход.
- **Переключатель «Оригинал WB / Вырезка RMBG»** и **мини-галерея из 3 ракурсов** на карточке результата, плюс копирование артикула в один клик.
- **Раскрывающийся топ-10 потенциальных совпадений** с полосами сходства, разбивкой `siglip / dinov2` и бейджами `в ответе` / `ниже порога`.
- **Вкладки «Каталог» и «Метрики»:** просмотр всех 140 карточек с живым фильтром по названию/артикулу и таблица оценки по всем 33 тестовым отзывам.

---

## Архитектура

```mermaid
flowchart LR
    subgraph Offline["Офлайн-подготовка базы (1 раз)"]
        WB["Каталог WB ASDAMA (140 SKU)"] --> IMG["420 чистых фото (1..3.jpg)"]
        IMG -->|"dHash-фильтр баннеров 4..6.jpg"| CLEAN["data/images/"]
        CLEAN -->|"briaai/RMBG-1.4 (GPU)"| CUT["data/images_cutout/"]
        CLEAN --> ENC1["SigLIP-SO400M + DINOv2-Large (CLS)"]
        CUT --> ENC1
        ENC1 --> IDX[("data/index/ (.npy + meta.json)")]
    end

    subgraph Online["Онлайн-поиск по фото"]
        Q["Фото из отзыва (файл / Ctrl+V)"] --> TTA["rot_crop TTA (0°, crop 78%, 90°, 270° + hflip)"]
        TTA --> ENC2["SigLIP-SO400M (0.80) + DINOv2-Large (0.20)"]
        ENC2 --> SIM["Косинусный поиск (80% cut + 20% orig, max по 3 фото)"]
        IDX --> SIM
        SIM --> DEC["Правило решения + reason"]
        DEC --> OUT["CLI / FastAPI Web UI (found / ambiguous / not_found + топ-10)"]
    end
```

---

## Логика принятия решения

Пусть `s1` и `s2` — взвешенные косинусные скоры top-1 и top-2 карточек, а `margin = s1 - s2`:

```mermaid
flowchart TD
    S["Топ кандидатов по косинусному сходству"] --> A{"s1 >= 0.84 (t_certain)?"}
    A -- "Да" --> FOUND1["FOUND (очень высокая уверенность)"]
    A -- "Нет" --> B{"s1 >= 0.7459 и margin >= 0.02?"}
    B -- "Да" --> FOUND2["FOUND (высокий скор + отрыв)"]
    B -- "Нет" --> C{"s1 >= 0.6408 и margin >= 0.14?"}
    C -- "Да" --> FOUND3["FOUND (сильный отрыв m_dominant)"]
    C -- "Нет" --> D{"s1 >= 0.6408?"}
    D -- "Да" --> AMB1["AMBIGUOUS (до 3 близких вариантов)"]
    D -- "Нет" --> E{"s1 >= 0.52 и margin >= 0.04?"}
    E -- "Да" --> AMB2["AMBIGUOUS (m_rescue: сложный фон)"]
    E -- "Нет" --> NF["NOT_FOUND (товара нет в базе)"]
```

---

## Технологический стек

| Слой | Технологии |
| --- | --- |
| **ML / CV** | Python 3.12, PyTorch 2.6 (`cu124`, `fp16` на GPU / `fp32` на CPU), `transformers`, `timm`, `safetensors`, `numpy`, `scikit-learn` |
| **Энкодеры** | `google/siglip-so400m-patch14-384` (вес `0.80`), `facebook/dinov2-large` CLS-only (вес `0.20`) |
| **Сегментация (офлайн)** | `briaai/RMBG-1.4` (`scikit-image`, `Pillow`) |
| **Backend & API** | FastAPI, Uvicorn, `python-multipart`, PyYAML, HTTPX |
| **Frontend** | Vanilla HTML / CSS / JavaScript (drag-and-drop, `Ctrl+V`, переключатель вырезок, мини-галерея, топ-10) |
| **CLI** | `argparse`, `rich` (карточный вывод без обрезки ссылок) |
| **Тестирование** | `unittest` (7 модульных тестов на правило `decide_status`) |

---

## Структура репозитория

```text
.
├── config.yaml                  # Модели, веса, rot_crop TTA, откалиброванные пороги
├── requirements.txt             # Зависимости проекта
├── tests/
│   └── test_decision.py         # Юнит-тесты правила принятия решения (7/7 OK)
├── data/
│   ├── catalog.csv              # 140 уникальных карточек ASDAMA 3D
│   ├── catalog_table.md         # Читаемая Markdown-таблица всех 140 карточек
│   ├── images/<nm_id>/          # По 3 чистых фото каждой карточки (420 файлов)
│   ├── index/                   # Готовый двойной индекс (.npy + meta.json)
│   ├── queries/                 # Тестовые фото из отзывов WB (вне индекса!)
│   │   ├── manifest.csv
│   │   ├── in_db/               # 23 фото (12 игрушек из базы)
│   │   └── out_of_db/           # 10 фото (6 игрушек ASDAMA вне базы)
│   └── eval_report.json         # Отчёт оценки по каждому тестовому запросу
├── scripts/
│   ├── import_wb_json.py        # Импорт карточек из JSON в catalog.csv
│   ├── download_images.py       # Скачивание фото карточек с CDN WB
│   ├── download_queries.py      # Скачивание тестовых фото из отзывов WB
│   ├── make_cutouts_gpu.py      # Вырезание фона карточек (RMBG-1.4 на GPU)
│   ├── build_index.py           # Построение двойного индекса (orig + cutout)
│   └── evaluate.py              # Оценка качества и калибровка порогов
└── src/
    ├── config.py                # Загрузка config.yaml
    ├── catalog.py               # Работа с data/catalog.csv
    ├── segmentation.py          # Обёртка над briaai/RMBG-1.4
    ├── models.py                # SigLIP-SO400M + DINOv2-Large (CLS) + rot_crop TTA
    ├── search.py                # Ранжирование, 3-исходное правило и reason
    ├── cli.py                   # CLI интерфейс с rich-оформлением
    └── web/                     # FastAPI бэкенд и статика веб-интерфейса
```

---

## Быстрый старт

Готовые данные и двойной индекс (`data/index/`) уже лежат в репозитории — пересобирать базу не требуется. При первом запуске `transformers` автоматически скачает веса `SigLIP-SO400M` и `DINOv2-Large` с HuggingFace (~2.8 ГБ, токен не нужен).

### 1. Клонирование и установка зависимостей

**Windows (PowerShell):**

```powershell
git clone https://github.com/rapinms23-ctrl/asdama-visual-search.git
cd asdama-visual-search
python -m venv .venv

# Если есть NVIDIA GPU (CUDA 12.4):
.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip.exe install -r requirements.txt
```

**Linux / macOS:**

```bash
git clone https://github.com/rapinms23-ctrl/asdama-visual-search.git
cd asdama-visual-search
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Запуск CLI и веб-интерфейса

```powershell
# CLI (все 3 сценария)
.venv\Scripts\python.exe -m src.cli data\queries\in_db\995683291_1.jpg
.venv\Scripts\python.exe -m src.cli data\queries\in_db\961350601_1.jpg
.venv\Scripts\python.exe -m src.cli data\queries\out_of_db\1483093100_1.jpg

# Вывод в JSON
.venv\Scripts\python.exe -m src.cli data\queries\in_db\1084240307_2.jpg --json

# Локальный веб-интерфейс -> http://127.0.0.1:8000
.venv\Scripts\python.exe -m src.web.app
```

> На Linux/macOS замените `.venv\Scripts\python.exe` на `.venv/bin/python`.
> Папка `data/images_cutout/` не хранится в Git (в `.gitignore`): при её отсутствии веб-интерфейс работает штатно и просто скрывает переключатель «Вырезка RMBG». Чтобы видеть вырезки в UI, выполните `scripts/make_cutouts_gpu.py`.

### 3. Пересборка данных и индекса с нуля

```powershell
.venv\Scripts\python.exe scripts\import_wb_json.py data\catalog_merged.json
.venv\Scripts\python.exe scripts\download_images.py --max-per-card 3
.venv\Scripts\python.exe scripts\download_queries.py
.venv\Scripts\python.exe scripts\make_cutouts_gpu.py
.venv\Scripts\python.exe scripts\build_index.py
.venv\Scripts\python.exe scripts\evaluate.py --calibrate --write-config
```

---

## Обзор REST API

| Метод | Эндпоинт | Назначение |
| --- | --- | --- |
| `GET` | `/api/health` | Статус сервера, размер индекса, устройство (`cuda`/`cpu`), текущие пороги |
| `GET` | `/api/catalog?q=...` | Список 140 карточек с фильтрацией по названию и артикулу |
| `GET` | `/api/samples` | Тестовые фото из отзывов WB (`in_db` / `out_of_db`) |
| `GET` | `/api/eval-report` | Полный JSON-отчёт оценки (`data/eval_report.json`) |
| `POST` | `/api/search` | Поиск по загруженному изображению (`multipart/form-data`) |
| `POST` | `/api/search-sample?filename=...` | Поиск по готовому тестовому фото из `data/queries/` |
| `GET` | `/catalog-images/*` | Оригинальные фото карточек из `data/images/` |
| `GET` | `/catalog-cutouts/*` | Вырезки `RMBG-1.4` из `data/images_cutout/` (если сгенерированы) |

---

## Данные и валидация

- **Источник:** [каталог ASDAMA на Wildberries](https://www.wildberries.ru/catalog/zdorove/ozdorovlenie/tags/asdama).
- **Тестовая база:** ровно **140 уникальных карточек `ASDAMA 3D`** ([data/catalog_table.md](data/catalog_table.md)), отфильтрован сторонний спам с тега (снуды, шапки, футболки). Скачаны по 3 фото на товар (**420/420 изображений, 0 ошибок**); шаблонные слайды `4..6.jpg` отсеяны через перцептивный `dHash`.
- **Валидация (`data/queries/`):** **33 реальных полноразмерных (`fs.webp`) фото из отзывов WB**, отобранных с точным фильтром артикула:
  - `in_db/` — **23 фото** по 12 разным игрушкам из базы;
  - `out_of_db/` — **10 фото** по 6 отдельным игрушкам **`ASDAMA 3D` вне базы** (жёсткие негативы того же бренда: `губозакаточная машинка`, `tiv 2 era`, `dorothy`, `Базлайтер`, `инопланетянин`, `Канеки Кен`).

---

## Эволюция качества и абляция

### Сравнение энкодеров и TTA (22 видимых фото `in_db` + 10 `out_of_db`)

| Конфигурация | Top-1 (`in_db`) | Top-3 (`in_db`) | `in_db` med | `out_of_db` med | Gap | `out_of_db` max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DINOv2-base` mean-patch only | 8/22 (36.4%) | 8/22 (36.4%) | 0.443 | 0.441 | 0.002 | — |
| `DINOv2-base` CLS+mean + `SigLIP-base` | 16/22 (72.7%) | 18/22 (81.8%) | 0.565 | 0.502 | 0.062 | — |
| `DINOv2-base` CLS + `SigLIP-base` (`hflip`) | 17/22 (77.3%) | 20/22 (90.9%) | 0.633 | 0.552 | 0.081 | 0.688 |
| **`SigLIP-SO400M` (0.80) + `DINOv2-Large` CLS (0.20) (`rot_crop`)** | **19/22 (86.4%)** | **22/22 (100.0%)** | **0.717** | **0.540** | **0.177** | **0.629** |

### Эксперимент с удалением фона (`briaai/RMBG-1.4`) на 33 отзывах + фото Eoka с руки

| Подход | Top-1 (`in_db`) | Top-3 (`in_db`) | Gap | `out` max | Фото Eoka с клавиатурой |
| --- | ---: | ---: | ---: | ---: | --- |
| `orig → orig` (v2) | 20/23 (87.0%) | **23/23 (100.0%)** | **0.173** | **0.629** | `#1`, `0.502`, `m=0.027` |
| `cut → cut` (оба вырезаны) | 19/23 (82.6%) | 22/23 (95.7%) | 0.120 | 0.831 | `#3`, `0.528`, `m=0.008` |
| `masked DINOv2` (вес фона = `0.0`) | 14/23 (60.9%) | 19/23 (82.6%) | 0.098 | 0.838 | `#2`, `0.413`, `m=0.015` |
| `orig → cut` (вырезан только каталог) | **21/23 (91.3%)** | 22/23 (95.7%) | 0.162 | 0.769 | `#1`, **`0.573`**, `m=0.039` |
| **`orig → (80% cut + 20% orig)` (v3)** | 20/23 (87.0%) | **23/23 (100.0%)** | **0.172** | 0.741 | **`#1`, `0.554`, `m=0.059` → `ambiguous`** |

> **Почему вырезаем фон только в каталоге:** в режиме `cut → cut` две разные 3D-фигурки оказываются на одинаковом пустом фоне `#f0f0f0`, что завышает сходство чужих товаров (`out_of_db max = 0.831`), а на живых фото `RMBG-1.4` нередко захватывает руку или лампу. Гибрид **`orig → (80% cut + 20% orig)`** убирает инфографику WB без замедления запросов.

### Итоговые метрики `v1 → v2 → v3` (все 33 фото из отзывов)

| Метрика (`data/eval_report.json`) | v1 (`base + base`) | v2 (`SO400M + Large`) | **v3 (`+ RMBG idx + m_rescue`)** |
| --- | ---: | ---: | ---: |
| **Raw Top-1 recall (`in_db`, 23)** | 73.9% (17/23) | 82.6% (19/23) | **82.6% (19/23)** *(86.4% без коробки)* |
| **Raw Top-3 recall (`in_db`, 23)** | 87.0% (20/23) | 95.7% (22/23) | **95.7% (22/23)** *(100.0% без коробки)* |
| **`in_db` exact hits** | 11 | 12 | **13** |
| **`in_db` missed visible toys (`not_found`)** | 0 | 2 | **0 / 22 (0%)** |
| **`out_of_db` correct reject (10)** | 3/10 (30%) | 8/10 (80%) | **7/10 (70%)** |
| **`out_of_db` false accept (`found`)** | 0/10 | 0/10 (0%) | **0/10 (0%)** |
| **Strict accuracy (33)** | 42.4% (14/33) | 60.6% (20/33) | **60.6% (20/33)** |
| **Safe / Ambiguous rate (33)** | 69.7% (23/33) | 81.8% (27/33) | **84.9% (28/33)** |
| **Разрыв медиан (`in_med − out_med`)** | 0.078 | 0.173 | **0.172** *(×2.2)* |

### Разбор сложных случаев

1. **`in_db/1084240307_1.jpg` (`not_found`, score=0.456):** закрытая картонная коробка со штрихкодом — игрушки не видно, отказ корректен.
2. **`in_db/574368253_2.jpg` (`ambiguous_hit`, top-1=`574368253`, score=0.642):** тёмное фото, повёрнутое на 90° с 3 крупными машинками рядом — `rot_crop` TTA поднял товар с 6-го места на 1-е.
3. **`in_db/1241395435_1.jpg` (формально `wrong_exact`, top-1=`1261895253`, score=0.804):** на фото выложены 4 фигурки, включая **обе** игрушки из карточки-набора `1261895253` (тоже в базе) — визуально совпадение верное.
4. **`in_db/785917242_2.jpg` (`exact_hit`, score=0.809):** сломанный Спрингтрап с отпавшей головой и ступнёй — уверенно найден.
5. **`out_of_db/1483093100_1/2.jpg` (Канеки Кен) и `1331876395_1.jpg` (Базлайтер):** корректно отклонены как `not_found`.

---

## Тестирование

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Покрыты все 7 веток `decide_status`: пустой список, низкий скор (`not_found`), `t_certain`, `t_high + m_clear`, `m_dominant`, неоднозначный топ-3 (`ambiguous`) и спасение по `m_rescue` на сложном фоне (кейс Eoka).

---

## Производительность и железо

| Уровень | Конфигурация | Скорость / память |
| --- | --- | --- |
| **Проверено на** | NVIDIA GeForce RTX 4060 (8 ГБ), 16 ГБ ОЗУ | Поиск **~0.8–1.0 сек**, двойной индекс (840 фото) **58.5 сек**, `RMBG-1.4` **38.1 сек** |
| **Комфортный GPU** | Любая NVIDIA GPU от 6 ГБ VRAM | ~3.5–4.5 ГБ VRAM в `fp16` |
| **CPU-only** | Обычный ноутбук, 8–16 ГБ ОЗУ | Безопасный fallback на `fp32` (оценка: ~5–15 сек / фото с `rot_crop`) |
| **Диск** | Кэш HF + проект | ~3 ГБ веса моделей + ~60 МБ проект с фото |
