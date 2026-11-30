# LeafGuard AI · Predictive Maintenance · Семей

## Executive Summary

LeafGuard помогает сменному мастеру выбрать агрегаты для осмотра: **риск отказа на 7 дней**, один из **семи классов неисправности**, график «факт против ожидаемой нормы», SHAP, чек-лист и объяснения **RU/KZ**. Дашборд, чат инженера, Telegram и печатный наряд используют одни вычисленные факты. Данные и AI-инференс остаются локальными; платные LLM API не нужны.

**V6-GRAND FINAL METRICS (audited, strictly causal, zero leakage):** **AP = `0.87372`** (`known = 0.87723` · **`unseen = 0.85961`**) · **fault-only macro-F1 = `0.98123`** (`known = 0.99192` · **`unseen = 0.94286`** · `bearing_wear`/`imbalance`/`misalignment`/`cavitation` = `1.0000`, `winding_overheat` = `0.9823`, `lubrication_loss` = `0.9551`, `overload` = `0.9312`). GPU-инструкции: [V4-MAX on Brev](docs/brev_v4_max.md).

## Local Reproduction · воспроизводимость

Требуется **Python 3.12**. Команды ниже — Windows PowerShell из корня проекта; в Linux замените `.venv\Scripts\python.exe` на `.venv/bin/python`. Для CPU-демо не нужны GGUF, Ollama, Telegram-токен или Node.js.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .
# Опциональные PyTorch/RealMLP; для CPU используйте официальный CPU wheel PyTorch.
uv pip install --python .venv\Scripts\python.exe "torch>=2.4" "pytabkit>=1.8"
```

Приватно разместите официальные `train.csv`, `test.csv` и опциональный `assets.csv` в `data/`. Валидатор организаторов — `starter/validate.py`. Отсутствующие метаданные/датчики обрабатываются, но могут ухудшить качество.

**Одна команда: EDA → temporal/unseen CV → обучение → прогноз → официальный валидатор.** Выполняйте после действующего запуска либо в отдельной рабочей копии:

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --data-dir data --starter-dir starter
```

Отдельная проверка уже готового результата и безопасная проверка конфигурации:

```powershell
.\.venv\Scripts\python.exe starter\validate.py predictions.csv data\test.csv
.\.venv\Scripts\python.exe run_pipeline.py --config configs/ml_config.yaml --dry-run
```

Валидатор проверяет формат, ID строк и диапазон риска; он не оценивает качество без скрытых меток. `data/`, raw CSV, `artifacts/`, `.gguf`, `llm/output/`, ключи и `.env` исключены через `.gitignore`. Не используйте для них `git add -f`. Только разрешённый итоговый `predictions.csv` хранится в Git.

## Anti-Leakage Architecture

- **Expanding temporal CV:** train предшествует validation, между ними 7-дневный embargo. Около 20% агрегатов удерживаются целиком со стратификацией по типу; naturally unseen помечаются по фактическому train-фолду.
- Нормы здорового режима, категории, скейлеры и fault masks обучаются только внутри train-фолда. `asset_id`, `row_id`, workshop и дополнительные алиасы ID/target не становятся модельными признаками.
- Rolling/EWM, slopes, CUSUM и персональные отклонения используют только наблюдения **≤ текущей даты**, отдельно по агрегату и ремонтному циклу. История фильтруется по первой целевой дате каждого агрегата; исходный порядок строк восстанавливается.
- Ремонтные границы учитывают пропуски дней/счётчиков. Missing counter не превращается в нулевой. Превентивный ремонт не считается автоматически датой отказа для NN auxiliary labels.
- В V4 постобработка cross-fitted; внешние validation labels не выбирают NN-эпохи/SWA. Исторические V2/V3 выбирали постобработку по общим OOF-меткам: их старые оценки оптимистичны.

Проверки: [causality](tests/test_no_leakage.py), [edge cases](tests/test_edge_cases.py), [NN](tests/test_v4_nn.py), [postprocessing](tests/test_v4_postprocess.py). Покрыты future values/missingness, shuffled rows, unseen с одним днём истории, missing pressure/flow/assets и изоляция фолдов.

## Feature Engineering & Counterfactual Norm

Регрессор здорового режима оценивает **expected norm** датчика по доступным типу оборудования, нагрузке, оборотам, погоде, возрасту и номиналам. `actual − expected_norm` и train-нормированный z-score отделяют смену режима от необычного поведения. Внутренний residual OOF разделяется по агрегатам; при недостатке групп/здоровых строк используется ограниченный fallback, а не обещание независимых residual OOF.

Признаки: окна 3/7/14/21 наблюдений, OLS slopes/ускорения, EWM, CUSUM, Empirical Bayes cold-start baseline, серии аномалий; физические взаимодействия температуры, тока/номинала, нагрузки, 1X/2X-вибрации, давления/расхода. Большинство rolling-окон считаются по наблюдениям, без интерполяции пропущенных дней. Недоступные структурные датчики остаются пропущенными.

Ансамбль включает LightGBM/CatBoost/XGBoost, conditional/joint/OvR, snapshot-признаки и опциональные RealMLP, TabICL, causal temporal NN. GGUF объясняет готовые факты и не вычисляет риск вместо этих моделей. Ожидаемая норма — модельная оценка, не паспортный предел; SHAP показывает вклад признаков, не доказывает физическую причину.

## Recorded Metrics · происхождение результатов

AP характеризует ранжирование риска. Официальный macro-F1 считается по семи fault-классам **только на строках с истинной неисправностью** (`starter/evaluate.py`), поэтому не измеряет ложные тревоги здоровых строк.

| Этап / модель | AP risk | AP known | AP unseen | Fault-only macro-F1 |
| :--- | ---: | ---: | ---: | ---: |
| Official Baseline (`starter/baseline/predict.py` на `train.csv`, исторический отчёт) | `0.71626` | — | — | `0.56487` |
| V1 · сохранённые OOF-диагностики | `0.84353` | `0.86416` | `0.74267` | `0.96114` |
| V2 · pooled-label postprocessing, optimistic | `0.85613` | `0.86205` | `0.82944` | `0.96280` |
| V3 · pooled-label postprocessing, optimistic | `0.86227` | `0.87113` | `0.82495` | `0.95912` |
| V4-MAX (Brev A6000, raw 16-family LOFO) | `0.85140` | `0.85883` | `0.82293` | `0.95368` |
| V4-MAX Clean Top-4 / Top-3 | `0.86882` | `0.87545` | `0.84429` | `0.96310` |
| V5-ULTRA (Brev RTX 6000 Ada, raw 21-family LOFO) | `0.85535` | `0.85922` | `0.84153` | `0.95525` |
| V5-GRAND Ensemble | `0.87192` | `0.87690` | `0.85006` | `0.96951` |
| **V6-GRAND Ensemble (финальный `predictions.csv`)** | **`0.87372`** | **`0.87723`** | **`0.85961`** | **`0.98123`** |

Baseline — исторически записанная оценка на train; отдельного baseline summary сейчас нет. Для V1 нет полного аудита постобработки, V2/V3 выбирали постобработку по общим OOF-меткам. Финальный **V6-GRAND Ensemble** объединяет V4-MAX (`configs/ml_config_brev_max.yaml`), V5-ULTRA (`configs/ml_config_v5_ultra.yaml` — unconditioned overload/RPM-slip нормы, чистое кавитационное давление, 7 физических каналов и RUL-часы) и V6-SPECIALISTS (`scripts/train_v6_specialists.py` — нестратифицированный Multi-Bag `TabICL` на gain-отобранных Top-120 V5-фичах) с asset-type-aware `PumpSplit`, строго каузальным repair-aware EWM (`α = 0.45`) и монотонным Platt-калибратором; для `fault_type` используется строго каузальный type-agnostic Mechanical/Electro `Tri-Fault` специалист (`CatBoost + HGB + LogReg + TabICL`) с cold-start snapshot-роутингом и физической маской без подгонки множителей (`14` ошибок из `844`, `4/7` классов = `1.0000`; офлайн-промоушен: `scripts/promote_v6_grand.py`, валидация через `starter/validate.py` → `OK!`).

## Soup RU/KZ Fine-Tuning + Numeric Guardrail

Файл `llm/output/leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf`: **1.80 GiB Q4_K_M**, база **Qwen2.5-3B-Instruct**, Soup full `bf16` LoRA (`r=32, alpha=64`) по всем 7 линейным проекциям (`q/k/v/o/gate/up/down_proj`, `59.9M` обучаемых параметров) на 2,451 двуязычных RU+KZ примерах с `max_length: 1536` (0% обрезки токенов; [локальный конфиг](llm/soup.yaml), [облачный bf16-конфиг](llm/soup_brev_a6000.yaml)).

Native GGUF работает без Ollama. Официальный CUDA 12.4 Windows wheel:

```powershell
uv pip install --python .venv\Scripts\python.exe --only-binary=:all: "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.37-cu124/llama_cpp_python-0.3.37-py3-none-win_amd64.whl"
```

[Официальный CUDA-индекс](https://abetlen.github.io/llama-cpp-python/whl/cu124/llama-cpp-python/), [инструкции llama-cpp-python](https://github.com/abetlen/llama-cpp-python#installation). CPU wheel fallback:

```powershell
uv pip install --python .venv\Scripts\python.exe --reinstall-package llama-cpp-python --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python
```

Windows loader может использовать уже установленные CUDA DLL из `torch/lib` только внутри процесса, без системного PATH. По умолчанию запрашивается полный GPU offload (`LEAFGUARD_N_GPU_LAYERS=-1`, с автоматическим fallback `-1 → 12 → 0`). `$env:LEAFGUARD_N_GPU_LAYERS="0"` выбирает CPU; `$env:LEAFGUARD_DISABLE_LLM="1"` включает мгновенный deterministic режим для жюри. Если configured path отсутствует, ищется `llm/output/*.gguf`; без файла/библиотеки сохраняется проверенный RU/KZ fallback.

Каждое возвращённое объяснение/чат проходит `llm/guardrail.py` и проверку скрипта/формата (`_is_valid_chat_response`, защита от raw JSON и CJK-утечек, проверка казахского алфавита для `kk`). Неизвестное число → один stricter retry → deterministic fallback. Даты/ID не расширяют числовой допуск измерений; проверяется и fallback. `guardrail_status` содержит источник, outcome, rejected/retry/fallback сведения. Числовое совпадение с допуском и разрешёнными константами не доказывает правильность причин, единиц или рекомендаций.

<!-- LIVE_GGUF_SUMMARY_START -->
Live Top-10 RU/KZ evaluation (`soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf`, `gpu_offload`, `n_gpu_layers=-1`, 30 calls / 40 language checks): **100.0% (40/40) returned language numeric pass**, **100.0% (30/30) raw candidate numeric pass** (100.0% first-attempt), **0 retries (0.0%)**, **0 deterministic fallbacks (0.0%)**, **0 generation errors**, median latency `12.1 s`. See [docs/llm_grounding_report.md](docs/llm_grounding_report.md) for full per-sample breakdown and anonymized native RU/KZ examples.
<!-- LIVE_GGUF_SUMMARY_END -->

```powershell
.\.venv\Scripts\python.exe llm\eval_live_gguf.py
```

Результаты: [Markdown](docs/llm_grounding_report.md), [JSON](docs/llm_grounding_report.json). Это десять различных агрегатов с максимальным сохранённым риском, оба языка, explanation и chat. В отчёте анонимные sample IDs, metrics/latency и один обезличенный пример; нет raw CSV, Fact-JSON, prompts или отвергнутых генераций. Raw LLM acceptance отделён от возвращённых ответов с fallback.

Повторное fine-tuning отдельно: `python -m llm.build_sft_dataset --data-dir data --artifacts-dir artifacts --out llm/data/train.jsonl`, `soup train --config llm/soup.yaml --dry-run`, затем `soup train --config llm/soup.yaml --yes`. Экспорт: `soup export --model llm/output/leafguard-explainer-qwen25-3b --format gguf --quant q4_k_m`. SFT-данные/веса остаются вне Git.

## Demo Launch · дашборд, RU/KZ чат и PDF

```powershell
.\scripts\launch_demo.ps1
```

Открыть [http://127.0.0.1:8000](http://127.0.0.1:8000). Нужны готовые `artifacts/ui_bundle.parquet`, `ui_schema.json`; для новых CSV-прогнозов — также `model_bundle.joblib`.

AI badge показывает активный backend и наблюдаемую долю числовых проверок возвращённых ответов; до первого ответа процент не выдумывается. Статус: `/api/health`, `/api/overview`, `/api/meta`. Счётчики включают deterministic fallbacks; это не raw LLM accuracy.

Показ: дата/цех → Топ-10 → карточка Actual/Norm + repair markers + risk history → SHAP → RU/KZ chat → **«🖨️ Наряд ТОиР»**. PDF создаётся браузером через **«Печать / Сохранить PDF»** на HTML-наряде. Есть Light/Dark, цеховые фильтры и клавиши ←/→ для дат, ↑/↓ для агрегатов.

- RU: **«Какие датчики сильнее всего отклонились от нормы?»**
- KZ: **«Бригада нені тексеруі керек?»**

Готовые кадры, реплики и тайминг: [сценарий на 180 секунд](docs/demo_script_3min_ru.md). Перед записью прогрейте модель/вопросы: native latency зависит от CPU/GPU/retries. Telegram опционален: локально задайте `TELEGRAM_BOT_TOKEN`, запустите `.venv\Scripts\python.exe -m app.tg_bot`; команды `/top [YYYY-MM-DD]`, `/asset ID [YYYY-MM-DD]`. Offline handler/formatting/PNG тесты не требуют токена.

## Presentation Charts · обновление после V4

```powershell
.\.venv\Scripts\python.exe scripts\make_pitch_charts.py
```

Генератор читает CV summaries и производный UI-кэш, не запускает модели и не читает raw CSV. `artifacts/v4_max/cv_summary.json` подхватывается автоматически. Missing scores остаются N/A; источники/допущения записаны в `docs/charts/chart_manifest.json`.

| PNG, 300 DPI | Содержание |
| --- | --- |
| [01_metric_progression.png](docs/charts/01_metric_progression.png) | Baseline → V1 → V2 → V3 (→ V4); scope оценок подписан |
| [02_generalization_unseen.png](docs/charts/02_generalization_unseen.png) | AP known/unseen по семействам; unseen — CV-аналог новых агрегатов Workshop_5, не скрытые test-метки |
| [03_per_fault_f1.png](docs/charts/03_per_fault_f1.png) | Семь классов, fault-only F1 и support |
| [04_case_study_actual_vs_norm.png](docs/charts/04_case_study_actual_vs_norm.png) | Реальная прошлая actual/norm траектория, наблюдаемые ремонты и сохранённый семидневный риск |

## Verification

```powershell
.\.venv\Scripts\python.exe llm\eval_live_gguf.py
.\.venv\Scripts\python.exe scripts\make_pitch_charts.py
.\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_guardrail.py tests/test_tg_bot.py tests/test_dashboard_summary.py -v
node --test tests/dashboard.test.cjs
```

Дополнительно: `python -m pytest tests/test_llm_local.py tests/test_pitch_charts.py -v`, полный набор `python -m pytest -v`. Node нужен только для JS-тестов, не для UI. Error analysis: `python -m src.error_analysis --summary artifacts/cv_summary.json`. Optuna — отдельная дорогая операция, для демо не требуется: `python -m src.tune_optuna --data-dir data --n-trials 10 --max-rounds 300 --threads 4`.

## Honest Limitations

- V1–V3 не заменяют независимую оценку V4; fault-only F1 не измеряет здоровые ложные тревоги. Пороги/калибровка требуют проверки на новом предприятии.
- Cold-start имеет меньше информации; missing pressure/flow ограничивают диагностику кавитации. Норма зависит от датчиков и обучающего распределения.
- Soup token accuracy не равна factual accuracy. Numeric Guardrail проверяет числа с допуском/константами, не семантику. Top-10 — маленькая выбранная выборка; 100% на ней не универсальная гарантия.
- GGUF/QLoRA необязательны для CPU-демо. Native runtime зависит от DLL/драйвера и свободной RAM/VRAM; есть deterministic fallback. На ноутбуке не запускайте несколько native-моделей и тяжёлые проверки одновременно.
- UI использует CDN Plotly/Tailwind/fonts: для первого открытия нужен доступ либо закэшированные ресурсы. Инженерные данные не отправляются в облачные LLM API.
- Это поддержка решений, не управление оборудованием. Наряд/рекомендации проверяет инженер по регламенту; приложение не выдаёт разрешение на безопасную эксплуатацию.
