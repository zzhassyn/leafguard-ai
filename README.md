# LeafGuard AI

![LeafGuard AI — предиктивное обслуживание оборудования, AI Hackathon в Семее](docs/leafguard-banner.png)

<p align="center"><strong>Локальный прогноз отказов промышленного оборудования на 7 дней с объяснением для инженера на RU и KZ</strong></p>

<p align="center">
  <img alt="Версия V8-GRAND" src="https://img.shields.io/badge/версия-V8--GRAND-09090B">
  <img alt="Risk AP на OOF: 0.87452" src="https://img.shields.io/badge/OOF_Risk_AP-0.87452-0F766E">
  <img alt="Fault-only macro-F1 на OOF: 0.99185" src="https://img.shields.io/badge/OOF_Fault_macro--F1-0.99185-0F766E">
  <img alt="Локальная LLM V2: 40 из 40 RU/KZ" src="https://img.shields.io/badge/LLM_Guardrail-40%2F40_RU%7CKZ-0F766E">
</p>

<p align="center">
  <a href="#о-проекте">О проекте</a> ·
  <a href="#скриншоты-интерфейса">Скриншоты</a> ·
  <a href="#архитектура">Архитектура</a> ·
  <a href="#метрики-и-валидация">Метрики</a> ·
  <a href="#быстрый-запуск">Запуск</a> ·
  <a href="#обучение-и-воспроизводимость">Обучение</a> ·
  <a href="#материалы">Материалы</a>
</p>

## О проекте

**LeafGuard AI** — полностью локальная (on-premise) система предиктивного обслуживания промышленного оборудования без облака и внешних API. Разработана для кейса **Predictive Maintenance** (AI Hackathon, область Абай / Семей).

**Практическая ценность для предприятия:** перевод службы ТОиР от аварийных простоев к плановому ремонту — мастер смены за 10 секунд видит приоритеты по 5 цехам, причину деградации и готовый PDF-наряд на русском или казахском языке.

- **Прогноз на 7 дней:** оценка риска отказа (`risk_7d ∈ [0, 1]`) и ранжирование **Топ-10** узлов смены.
- **Точная диагностика:** классификация 7 типов дефектов (`fault_type`, Macro-F1 `0.99185`, 6 ошибок из 844) + `healthy`.
- **Персональная физическая норма:** оценка ожидаемого сигнала каждого датчика под текущую нагрузку, обороты, погоду и цикл после ремонта.
- **Объяснимость без галлюцинаций:** факторы **SHAP**, интерактивный чек-лист, локальный чат на `Qwen2.5-3B` (GGUF) с числовой сверкой (`Numeric Guardrail`, 40/40 RU/KZ) и выгрузка PDF-наряда в 1 клик.

**Автор:** [Zhassyn Zhalynuly](https://github.com/zzhassyn) · **Стек:** Python, FastAPI, LightGBM, CatBoost, XGBoost, PyTorch, TabICL, SHAP, Plotly, `llama.cpp`, `Qwen2.5-3B` GGUF, Playwright, Remotion.

> **Демо-видео (2:55) и презентация (Google Drive):** [Открыть папку с видео и презентацией](https://drive.google.com/drive/folders/1HTpavGW4yKPcyH_SDR9SxmjGpvcavv63?usp=sharing)

## Скриншоты интерфейса

### Главный экран смены: 240 агрегатов, матрица 5 цехов и Топ-10 рисков
![Главный экран LeafGuard — сводка смены, матрица цехов и Топ-10 рисков](docs/screenshots/01_dashboard_overview_light.png)

### Досье агрегата `A0176`: датчик против нормы, отклонения, тренд риска и чек-лист
![Досье агрегата A0176 — график нормы, таблица отклонений, тренд риска и чек-лист бригады](docs/screenshots/02_dashboard_dossier_light.png)

### Двуязычный контур RU / KZ и тёмная тема
![Интерфейс LeafGuard на казахском языке в тёмной теме](docs/screenshots/03_dashboard_kz_dark.png)

## Архитектура

```mermaid
flowchart LR
    A[Телеметрия до дня t] --> B[Персональная норма f режима]
    A --> C[История цикла и 893 фичи]
    B --> C
    C --> D[Ансамбль V8-GRAND + Tri-Fault]
    D --> E[risk_7d · fault_type · SHAP]
    E --> F[Fact-JSON агрегата]
    F --> G[Qwen2.5-3B GGUF · RU/KZ]
    G --> H[Numeric Guardrail · 1 retry]
    H --> I[Дашборд · PDF-наряд · Telegram]
```

- **Персональная норма и физика ([`src/residuals.py`](src/residuals.py), [`src/features.py`](src/features.py)):** регрессор здорового режима предсказывает ожидаемое значение датчика при текущей нагрузке и погоде. Остатки `факт − норма`, скользящие окна 3–21 дн., CUSUM и гидравлические инварианты насосов (`давление / RPM²`, `расход / RPM`) отделяют деградацию от смены режима; после ремонта цикл сбрасывается.
- **Строгая защита от утечки ([`src/validation.py`](src/validation.py), [`tests/test_no_leakage.py`](tests/test_no_leakage.py)):** 4 временных фолда с 7-дневным embargo и удержанием 20% unseen-агрегатов. Нормы, кодирование и аугментация обучаются строго внутри train каждого фолда; `asset_id` и цех исключены из признаков.
- **Ансамбль `V8-GRAND`:** LightGBM, CatBoost, XGBoost, TabICL и специалист `Tri-Fault` для разделения близких классов (`winding_overheat`, `lubrication_loss`, `overload`) + физическая маска (исключает невозможные дефекты вроде кавитации у ненасосов).
- **Локальная LLM + Numeric Guardrail ([`llm/guardrail.py`](llm/guardrail.py), [`llm/inference_local.py`](llm/inference_local.py)):** `Qwen2.5-3B-Instruct` V2 (GGUF Q4_K_M, `1.80 GiB`, LoRA на 2 451 двуязычном примере) отвечает строго по `Fact-JSON`. Каждое число сверяется с расчётами; при расхождении выполняется 1 авто-повтор, а при работе без GPU доступен мгновенный детерминированный режим (`63 мс` на карточку).

## Метрики и валидация

Оценка на 4 временных фолдах OOF (**34 800 строк**, **844 отказа**, без утечки из будущего):

| Версия | Risk AP | Unseen AP | Pump AP | Fault-only macro-F1 | Ошибки (из 844) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official Baseline (`train.csv`) | 0.71626 | — | — | 0.56487 | — |
| V4-MAX Clean | 0.86882 | — | — | 0.96310 | 31 |
| V5-GRAND | 0.87192 | — | — | 0.96951 | 25 |
| V6-GRAND | 0.87372 | 0.85961 | — | 0.98123 | 14 |
| V7-GRAND | 0.87372 | 0.85961 | — | 0.98780 | 9 |
| **V8-GRAND (сдача)** | **0.87452** | **0.86168** | **0.84022** | **0.99185** | **6** |

- **Калибровка и классы (`V8-GRAND`):** `known AP = 0.87777`, `Brier = 0.00712`, `unseen macro-F1 = 0.97745`; 4 из 7 классов отказов классифицируются без ошибок (`F1 = 1.0000`). В [`predictions.csv`](predictions.csv) — ровно `12 000` строк (`validate.py` → `OK!`).
- **Стресс-тест и внешние датасеты ([отчёт](docs/stress_test_report.md)):** контрольный LightGBM + Tri-Fault CPU на 4 фолдах при пропуске 30% датчиков снижается плавно (`AP 0.781 → 0.659`, `F1 0.956 → 0.863`); на **AI4I 2020** физические признаки поднимают LightGBM `AP 0.7186 → 0.7465`, на **NASA IMS** — `AP = 1.0000`.
- **Локальная LLM V2:**

<!-- LIVE_GGUF_SUMMARY_START -->
На 10 самых рискованных агрегатах из кэша V8 на RTX 3050 числовую сверку прошли **29/30** (96.7%) вызовов с первой попытки и **40/40 (100%)** итоговых проверок RU/KZ после 1 авто-повтора. Шаблонных подстановок (fallback) — **0**, медиана задержки — **6.9 с**. Подробнее: [отчёт Markdown](docs/llm_grounding_report.md) · [JSON](docs/llm_grounding_report.json).
<!-- LIVE_GGUF_SUMMARY_END -->

![Прогресс метрик Risk AP и Fault-only macro-F1 от V4 до V8-GRAND](docs/charts/ml_progression.png)

## Быстрый запуск

Команды для **Windows PowerShell** из корня репозитория (требуются Python 3.12 и `uv`; в Linux замените `.venv\Scripts\python.exe` на `.venv/bin/python`).

### 1. Установка окружения
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .
```

### 2. Запуск веб-дашборда
Если в `artifacts/` уже лежит подготовленный UI-кэш (`ui_bundle.parquet` и `ui_schema.json`), запустите сервер напрямую (или используйте [`scripts/launch_demo.ps1`](scripts/launch_demo.ps1)):

```powershell
$env:LEAFGUARD_DISABLE_LLM = '1'
.\.venv\Scripts\python.exe -m uvicorn app.backend:app --host 127.0.0.1 --port 8000
```

Если приватных артефактов нет, сгенерируйте синтетический демо-набор за ~1 минуту:
```powershell
.\.venv\Scripts\python.exe run_pipeline.py --sandbox --fast --artifacts-dir .cache/leafguard-demo
$env:LEAFGUARD_ARTIFACTS = '.cache/leafguard-demo'
.\.venv\Scripts\python.exe -m uvicorn app.backend:app --host 127.0.0.1 --port 8000
```

Откройте `http://127.0.0.1:8000` — доступны фильтр цехов, Топ-10, графики нормы/SHAP, переключение **RU/KZ**, светлая/тёмная тема, экспорт **Наряда ТОиР в PDF**, сводка CSV и live-прогноз по CSV. Опциональный Telegram-бот ([`app/tg_bot.py`](app/tg_bot.py)): задайте `TELEGRAM_BOT_TOKEN` и запустите `.\.venv\Scripts\python.exe -m app.tg_bot`.

### 3. Валидация и тесты
```powershell
.\.venv\Scripts\python.exe starter/validate.py predictions.csv data/test.csv
.\.venv\Scripts\python.exe -m pytest -q
node --test tests/dashboard.test.cjs
```

## Обучение и воспроизводимость

Поместите приватные `train.csv`, `test.csv` и `assets.csv` в `data/` (исключены через [`.gitignore`](.gitignore)).

- **Общий каузальный пайплайн:**
  ```powershell
  .\.venv\Scripts\python.exe run_pipeline.py --data-dir data --starter-dir starter
  ```
- **Итоговый ансамбль `V8-GRAND`** (требует CUDA, `.[brev]`, checkpoint TabICL и `artifacts/v7_grand/`):
  ```powershell
  .\.venv\Scripts\python.exe scripts/train_v8_l4.py --out-dir artifacts/v8_l4 --ckpt artifacts/pretrained/tabicl.ckpt
  .\.venv\Scripts\python.exe scripts/promote_v8_grand.py
  ```
- **Проверка локальной LLM V2** (поместите GGUF в `llm/output/` и установите `llama-cpp-python`):
  ```powershell
  .\.venv\Scripts\python.exe llm/eval_live_gguf.py --gguf llm/output/leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf --output-dir .cache/gguf-eval
  ```

## Структура репозитория и ограничения

| Путь | Назначение |
| --- | --- |
| [`run_pipeline.py`](run_pipeline.py), [`src/`](src) | Признаки, регрессор нормы, 4-фолдовая валидация, обучение и инференс. |
| [`app/`](app), [`llm/`](llm) | FastAPI-бэкенд, дашборд RU/KZ, Telegram-бот, GGUF-инференс и `guardrail.py`. |
| [`configs/`](configs), [`scripts/`](scripts) | Конфиги ML, обучение/сборка `V8-GRAND`, генератор презентации и захват демо. |
| [`video/`](video) | Remotion-проект сборки 2:55 демо-видео и субтитры [`subtitles.srt`](video/subtitles.srt). |
| [`starter/`](starter), [`tests/`](tests) | Валидатор/baseline организаторов и автотесты (242 pytest + 14 JS-тестов). |
| [`docs/`](docs) | Отчёты, графики, скриншоты, сценарий видео и презентации. |

**Ограничения:** данные хакатона симулированы — для промышленного внедрения нужны калибровка порогов под реальный журнал ремонтов и оценка цены ложных тревог. Числовая сверка гарантирует точность цифр в ответе LLM, но итоговое решение об осмотре всегда принимает инженер.

## Материалы

| Материал | Ссылка |
| --- | --- |
| Видео (2:55) и презентация | [Google Drive](https://drive.google.com/drive/folders/1HTpavGW4yKPcyH_SDR9SxmjGpvcavv63?usp=sharing) |
| Итоговые прогнозы теста | [`predictions.csv`](predictions.csv) (`12 000` строк, проверено [`starter/validate.py`](starter/validate.py)) |
| Технические отчёты | [V8 эксперименты](docs/additional_data_experiments.md) · [Стресс-тесты](docs/stress_test_report.md) · [Аудит LLM V2](docs/llm_grounding_report.md) · [Отчёт V9](docs/v9_final_report.md) |
