# LeafGuard AI · Predictive Maintenance · Семей

> **Demo Video (Google Drive)** — `[ВСТАВИТЬ ССЫЛКУ GOOGLE DRIVE]` · [сценарий 2:55](docs/demo_script_3min_ru.md) · [презентация PDF](docs/LeafGuard_Pitch_Deck.pdf) · [карточка для сдачи](docs/astanahub_submission.md).
>
> **V8-GRAND (облачная NVIDIA L4) и дополнительные данные.** Гидравлические законы подобия насосов, крест-факторы, in-fold аугментация и GPU Transfer Tri-Fault подняли **Risk AP до `0.87452`** (`unseen = 0.86168`, `pump = 0.84022`, выигрыш на 3/4 фолдах) и **Fault-only macro-F1 до `0.99185`** (`unseen F1 = 0.97745`, всего **6 ошибок из 844**). На внешнем AI4I LightGBM вырос `0.71865 → 0.74654` (`PWF 1.0000`, `OSF 0.8652`), на NASA IMS `AP = 1.0000`. [Эксперименты V7/V8](docs/additional_data_experiments.md) · [Стресс-тесты](docs/stress_test_report.md).

## Executive Summary

LeafGuard помогает сменному мастеру выбрать агрегаты для осмотра: **риск отказа на 7 дней**, один из **семи классов неисправности**, график «факт против ожидаемой нормы», SHAP, чек-лист и объяснения **RU/KZ**. Дашборд, чат инженера, Telegram и печатный наряд используют одни вычисленные факты. Данные и AI-инференс остаются локальными; платные LLM API не нужны.

**V8-GRAND, четыре временных OOF-фолда.** **AP = `0.87452`** (`known = 0.87777`, **`unseen = 0.86168`**, **`pump = 0.84022`**, `Brier = 0.00712`). **Fault-only macro-F1 = `0.99185`** (`known = 0.99512`, **`unseen = 0.97745`**, всего **6 ошибок из 844**; 4 из 7 классов = `1.0000`, `lubrication_loss = 0.9917`, `winding_overheat = 0.9821`, `overload = 0.9691`). В итоговом `predictions.csv` 12 000 строк, средний риск `0.01860`, максимум `0.99785`, 278 строк с риском ≥0.30 и 174 с риском ≥0.65.

V9-FINAL на NVIDIA L4 получил AP `0.86847` и macro-F1 `0.98907` при выборе комбинаций только по предыдущим фолдам. Итоговый `predictions.csv` использует V8-GRAND. [Протокол и результаты V9-FINAL](docs/v9_final_report.md).

## Local Reproduction · воспроизводимость

Требуется **Python 3.12**. Команды ниже — Windows PowerShell из корня проекта; в Linux замените `.venv\Scripts\python.exe` на `.venv/bin/python`. Для CPU-демо не нужны GGUF, Ollama, Telegram-токен или Node.js.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e .
# Опциональные PyTorch/RealMLP; для CPU используйте официальный CPU wheel PyTorch.
uv pip install --python .venv\Scripts\python.exe "torch>=2.4" "pytabkit>=1.8"
```

Приватно разместите официальные `train.csv`, `test.csv` и опциональный `assets.csv` в `data/`. Валидатор организаторов — `starter/validate.py`. Отсутствующие метаданные/датчики обрабатываются, но могут ухудшить качество.

**Одна команда для нового набора.** EDA, временная CV, обучение, прогноз и официальный валидатор. По умолчанию результат сохраняется в `.cache/pipeline_candidate/artifacts/`, включая `predictions.csv` кандидата.

```powershell
.\.venv\Scripts\python.exe run_pipeline.py --data-dir data --starter-dir starter
```

Кандидат использует физическую маску и V7 Tri-Fault с переносом редких режимов внутри train-фолда. Пайплайн умеет обучаться без сохранённых `.npz` для новых тестовых CSV. Отправляемый V7 объединяет готовые вероятности риска V6 и обновлённые fault probabilities. Воспроизведение этой комбинации из артефактов описано в [экспериментах V7](docs/additional_data_experiments.md). Для TabICL используется локальный checkpoint, `batch_size=2` и чанки до 3 000 строк на RTX 3050.

Локальная проверка CLI прошла на 4 500 train-строках и 32 перемешанных test-строках с 26 колонками, новыми ID и цехом. Конфигурация для проверки использовала LightGBM и Tri-Fault CPU, четыре фолда и пустой каталог артефактов. Валидатор принял все прогнозы, исходный порядок строк сохранился.

Отдельная проверка уже готового результата и безопасная проверка конфигурации:

```powershell
.\.venv\Scripts\python.exe starter\validate.py predictions.csv data\test.csv
.\.venv\Scripts\python.exe run_pipeline.py --config configs/ml_config.yaml --dry-run
```

Валидатор проверяет формат, ID строк и диапазон риска; он не оценивает качество без скрытых меток. `data/`, raw CSV, `artifacts/`, `.gguf`, `llm/output/`, ключи и `.env` исключены через `.gitignore`. Не используйте для них `git add -f`. Только разрешённый итоговый `predictions.csv` хранится в Git.

## Anti-Leakage Architecture

- **Expanding temporal CV:** train предшествует validation, между ними 7-дневный embargo. Около 20% агрегатов удерживаются целиком со стратификацией по типу; naturally unseen помечаются по фактическому train-фолду.
- Нормы здорового режима, категории, скейлеры и Tri-Fault обучаются внутри train-фолда. Маска исключает кавитацию у известных типов без насоса и перегрев обмотки у редуктора. Потеря смазки у редуктора и перегрузка насоса сохраняются допустимыми независимо от частоты в train. Идентификаторы и цех не становятся признаками.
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
| V6-GRAND Ensemble | `0.87372` | `0.87723` | `0.85961` | `0.98123` |
| V7-GRAND Ensemble | `0.87372` | `0.87723` | `0.85961` | `0.98780` |
| **V8-GRAND Ensemble (финальный `predictions.csv`)** | **`0.87452`** | **`0.87777`** | **`0.86168`** | **`0.99185`** |

Baseline — исторически записанная оценка на train. Для V1 нет полного аудита постобработки, V2/V3 выбирали постобработку по общим OOF-меткам. Финальный **V8-GRAND** (`scripts/train_v8_l4.py` + `scripts/promote_v8_grand.py`, обучен на NVIDIA L4) расширяет V7-GRAND гидравлическими кривыми подобия насосов (`P/RPM²`, `Q/RPM`, `η`, counterfactual pump-curve residuals), тепловыми/вибрационными крест-факторами, in-fold ранней интерполяцией и 10% sensor-dropout аугментацией (`CatBoost GPU + XGBoost GPU + LightGBM + 8-class Joint`), а также мульти-семейным GPU Transfer `Tri-Fault` (`CatBoost + LightGBM + XGBoost + HGB + LogReg + TabICL`). У четырёх из семи классов F1 = `1.0000`, `lubrication_loss = 0.9917`, `winding_overheat = 0.9821`, `overload = 0.9691` (всего 6 ошибок из 844).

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
На десяти самых рискованных агрегатах из актуального V8 UI-кэша локальная GGUF V2 на RTX 3050 прошла числовую сверку в **29/30 генерациях с первой попытки (96.7%)**, **30/30 после одного автоматического retry** и **40/40 итоговых проверках RU/KZ**. Подстановок шаблона (fallback) и ошибок генерации — **0**. Медиана задержки `6.9 с`. Хеш кэша, задержки и примеры ответов приведены в [отчёте](docs/llm_grounding_report.md).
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

Кадры, реплики и тайминг собраны в [сценарии на 175 секунд](docs/demo_script_3min_ru.md). Перед записью прогрейте модель и проверьте оба вопроса. Для Telegram локально задайте `TELEGRAM_BOT_TOKEN` и запустите `.venv\Scripts\python.exe -m app.tg_bot`. Команды `/top [YYYY-MM-DD]` и `/asset ID [YYYY-MM-DD]` покрыты тестами без токена.

## Presentation Charts · V7-GRAND

```powershell
.\.venv\Scripts\python.exe scripts\make_pitch_charts.py
.\.venv\Scripts\python.exe scripts\run_stress_tests.py
```

Слайды используют графики [прогресса ML](docs/charts/ml_progression.png), [по классам](docs/charts/per_class_f1.png), [ошибок](docs/charts/error_reduction.png), [LLM V1/V2](docs/charts/llm_grounding_v1_v2.png) и [стресс-тестов](docs/charts/stress_test_robustness.png).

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
