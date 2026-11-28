# LeafGuard AI — Predictive Maintenance Platform (AI Hackathon · Семей)

Полноценное **100% локальное** ИИ-решение для прогнозирования отказов промышленного оборудования (электродвигатели, насосы, вентиляторы, редукторы) на горизонт **7 дней**, классификации 7 видов неисправностей и генерации двуязычных инженерных объяснений (**RU + KZ**) с точными числами из датчиков и модели.

---

## 1. Быстрый старт и воспроизводимость (для жюри)

### Установка окружения (Python 3.12 через `uv` или `pip`)
```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e .
# Для GPU-нейросети временных рядов (CUDA) и локального дообучения LLM через Soup:
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install "soup-cli[train]"
```

### Подготовка данных
Скопируйте файлы стартового репозитория организаторов в локальную папку `data/` (она защищена `.gitignore` — конфиденциальные CSV не попадают в Git):
```text
data/
  ├── train.csv
  ├── test.csv
  └── assets.csv
starter/
  ├── validate.py
  └── evaluate.py
```

### Обучение, инференс и проверка формата (1 команда)
```powershell
# Полный воспроизводимый цикл: EDA -> Temporal+Unseen CV -> Обучение -> predictions.csv -> validate.py
python run_pipeline.py --data-dir data --starter-dir starter
```
*(Либо пошагово: `python -m src.train --data-dir data` → `python -m src.predict --data-dir data --out predictions.csv` → `python starter/validate.py predictions.csv data/test.csv`.)*

### OOF error analysis and fast hyperparameter tuning

```powershell
python -m src.error_analysis --summary artifacts/cv_summary.json
python -m src.error_analysis --oof artifacts/oof_predictions.csv
python -m src.tune_optuna --data-dir data --n-trials 10 --max-rounds 300 --threads 4
# Short smoke run; keeps every configured temporal/unseen fold:
python -m src.tune_optuna --data-dir data_synth --families lgbm --n-trials 2 --max-rounds 50
```

New training runs save `artifacts/oof_predictions.csv` with `row_id`, `fold`, `is_unseen`, `y_true`, `risk_7d`, and `fault_type`, and add detailed diagnostics to `cv_summary.json`. Analysis prints per-class precision/recall/F1/support on all rows and on true fault rows, the largest directional confusions, and both directions of `bearing_wear` ↔ `lubrication_loss` and `imbalance` ↔ `misalignment`. Existing aggregate-only summaries require labeled OOF predictions or a training rerun; scalar scores cannot recover class errors. OOF CSV/parquet inputs can use `--target-col fault_7d`, `--prediction-col`, `--fault-classes`, `--healthy-label`, and `--macro-f1-mode`. A summary can also supply `confusion_matrix: {labels: [...], counts: [...]}` with true classes as rows and predicted classes as columns; AP requires row-level risk predictions.

Tuning reads only `train.csv` and optional `assets.csv`, and uses exactly `make_temporal_unseen_folds` with the configured fold count, embargo, and unseen fraction. Each fold fits its own feature engine and fault-feasibility mask on training rows; those features are cached once across trials and families. One seeded, sequential Optuna study per family (`lgbm`, `catboost`, `xgb`) maximizes pooled OOF AP and macro-F1 as separate objectives. Each trial fits binary risk and conditional fault heads with shared candidate hyperparameters, bounded boosting rounds, and validation early stopping. Classes absent from a training fold remain in evaluation. No neural network, joint classifier, calibration, or OOF-fitted class multipliers run during tuning. In `all_rows` mode, a fixed risk threshold of 0.5 selects healthy predictions.

Results go to `artifacts/optuna_summary.json` (override with `--out`) and include model-ready parameter dictionaries, all completed trials, Pareto-optimal trials, fold metrics, known/unseen metrics, and the run configuration. Parameters are reported for manual application; the tuner does not change production model defaults or retrain the production bundle. `--n-trials` and `--timeout` apply per family; timeout excludes feature preparation and is checked between trials. `--early-stopping-rounds` defaults to 40. Tuning scores are model-selection CV scores; training diagnostics describe the existing OOF-fitted ensemble postprocessor and are not a new independent holdout estimate.

### Запуск веб-дашборда для инженера (1 команда, без Node.js)
```powershell
uvicorn app.backend:app --host 127.0.0.1 --port 8000
```
Откройте `http://127.0.0.1:8000`:
- **Правило 10 секунд:** выбор даты → **Топ-10 самых рискованных агрегатов** с вероятностью отказа, типом неисправности и двуязычным пояснением (**RU / KZ / RU+KZ**).
- **Карточка агрегата:** интерактивный график *«Факт vs Ожидаемая норма при текущей нагрузке и погоде»* за 35 дней, зелёные маркеры ремонта, **SHAP**-вклад факторов, **чек-лист бригады ТОиР**, печать **Наряда-допуска (PDF)** и локальный **AI-чат инженера**.
- **Живой локальный инференс:** кнопка `⬆ CSV Прогноз` позволяет загрузить файл показаний датчиков и мгновенно получить `predictions.csv`.
- **Для защиты проекта:** переключатель Dark/Light сохраняет тему и обновляет цвета графиков; светлая тема подходит для проектора. Полоса цехов показывает критические/повышенные риски по всем устройствам выбранной даты и типа, а нажатие фильтрует Топ-10. `←` / `→` меняют дату, `↑` / `↓` выбирают устройство; ввод текста, списки и открытые модальные окна сохраняют свои клавиши.
- **История риска:** под графиком датчика показан Risk % за 35 календарных дней до выбранной даты. Пропущенные прогнозы остаются разрывами, а не нулевым риском; старые строки истории датчиков могут не иметь сохранённого прогноза.

Optional developer checks: `node --test tests/dashboard.test.cjs` exercises the inline JavaScript without dependencies or a browser; `python -m pytest tests/test_dashboard_summary.py tests/test_api.py` checks the API. The dashboard still requires no Node.js build or runtime.

### Запуск Telegram-бота для сменных мастеров (опционально)
```powershell
$env:TELEGRAM_BOT_TOKEN="<токен_от_BotFather>"
python -m app.tg_bot
```

---

## 2. Архитектура решения и инженерия признаков

### 2.1. Гарантия «Только прошлое» (Zero Future Leakage)
- Все скользящие окна (`3, 7, 14, 21` дней), OLS-наклоны, EWMA, CUSUM и Empirical Bayes бейзлайны вычисляются **строго назад (`<= t`)**.
- Регрессоры нормального режима, скейлеры и маски типов оборудования обучаются (`fit`) **исключительно на train-фолде** (для финала — только на `train.csv`).
- Автоматический побитовый тест `pytest tests/test_no_leakage.py` изменяет все сенсоры в день `t+1` на `99999.0` и проверяет, что матрица признаков на дни `<= t` **побитово идентична** (`rtol=0, atol=0`).
- `asset_id` **никогда** не подаётся как признак модели (исключено запоминание идентификаторов).

### 2.2. Физические и доменные признаки (`src/residuals.py`, `src/features.py`)
1. **Repair-Aware Cycle Segmentation:** при падении `days_since_repair` запускается новый `repair_cycle_id` — предремонтная деградация никогда не смешивается с послеремонтными значениями.
2. **Healthy Counterfactual Baseline Regressor:** на здоровых строках train (через внутренний GroupKFold по `asset_id` без переобучения) обучается модель нормы каждого датчика от `(asset_type, nominal_power, age, load_pct, rpm, ambient_temp, starts, operating_hours, seasonality)`. Модель работает с физическими остатками `residual = actual - expected_norm` и их `z_score` по типу оборудования.
3. **Empirical Bayes Cold-Start Shrinkage (для 20% unseen-оборудования):** индивидуальный бейзлайн устройства плавно смешивается с нормой по типу оборудования с приором `m = 10` дней.
4. **Мультимасштабные тренды и разладка:** каузальный OLS-наклон (`slope_7d`, `slope_14d`), ускорение (`slope_7d - slope_14d`), `ewm3 - ewm14`, односторонний **CUSUM**, число дней выше `1.5σ`, серии последовательного роста.
5. **Специализированные индексы под все 7 неисправностей:**
   - `bearing_wear` vs `lubrication_loss`: произведение/минимум `z(bearing_temp)` и `z(vib)` против разности `z(bearing_temp) - z(vib)` и `slope(bt) - slope(vib)`;
   - `imbalance` vs `misalignment`: доля `1X` с центробежной нормировкой `vib_1x / rpm^2` против отношения `2X / 1X` и индекса нагрева муфты;
   - `winding_overheat`: тепловой импеданс `(winding_temp - ambient_temp) / current^2` и перегрев при нормальной нагрузке;
   - `overload`: превышение `load_pct > 85%`, ток на кВт мощности, совместный индекс `min(load, current, winding_temp)`;
   - `cavitation` (насосы): волатильность (`std_7d / mean`) давления и расхода, падение гидравлического КПД `flow / rpm` и `pressure / rpm^2` в связке с ВЧ-вибрацией.

### 2.3. Двухголовый ансамбль (5 архитектур) + Валидация
- **Валидация (`src/validation.py`):** 4-фолдовая Expanding Temporal CV с **7-дневным embargo gap** (исключает перекрытие 7-дневного таргета) + стратифицированное по `asset_type` выделение **20% unseen-оборудования** в каждом фолде (точное зеркало нового `Workshop_5` в `test.csv`, содержащего по 12 агрегатов каждого типа).
- **Stage 1 (`risk_7d` — Average Precision):** ансамбль из **5 разнородных семейств**:
  1. **CatBoost** (`binary` + `prox` + cold-start `snap_catboost`);
  2. **LightGBM** (`binary` + `hardneg` + `prox` + cold-start `snap_lgbm` + **7 Per-Fault One-vs-Rest специалистов**, обученных строго на физически совместимых типах оборудования);
  3. **XGBoost** (`binary` + `prox`);
  4. **`pytabkit` RealMLP-TD** (`dholzmueller/pytabkit`, нейросеть с PLR-эмбеддингами на RTX 3050 CUDA — **лучшая одиночная модель на unseen-оборудовании: `AP_unseen = 0.82071`**);
  5. **PyTorch Causal Multi-Scale 1D-CNN + Unidirectional GRU** на RTX 3050 CUDA (с 22% cold-start left-truncation аугментацией и smooth-proximity loss).
  Поверх L1 работают logit-блендинг, адаптивный cold-start гейт на первые 14 дней (`alpha = 0.65`), вложенная проверка Level-2 Causal Temporal Meta-Stacker и строго монотонная Platt-калибровка.
- **Stage 2 (`fault_type` — macro-F1):** ансамбль **`pytabkit` RealMLP-TD Classifier (64% веса) + CatBoost + LightGBM (conditional + joint) + XGBoost + PyTorch Temporal NN + OvR Specialists** с эмпирической физической маской допустимости по `asset_type`.

### 2.4. Результаты валидации на официальном датасете (60 000 строк)

| Этап / модель | OOF AP (`risk_7d`) | AP `known` (80%) | AP `unseen` (20%) | OOF `macro-F1` (положит. строки) |
| :--- | :---: | :---: | :---: | :---: |
| Официальный Baseline (`starter/baseline/predict.py` на `train.csv`) | `0.71626` | — | — | `0.56487` |
| Single `PyTorch Causal 1D-CNN/GRU` (RTX 3050) | `0.79872` | `0.82026` | `0.71100` | — |
| Single `pytabkit RealMLP-TD` (RTX 3050) | `0.80516` | `0.80314` | **`0.82071`** | — |
| Single `LightGBM` (binary) | `0.81091` | `0.82524` | `0.74804` | — |
| Single `XGBoost` (binary) | `0.82614` | `0.83958` | `0.77273` | — |
| Single `CatBoost` (binary) | `0.83296` | `0.85370` | `0.76122` | — |
| Single `lgbm_prox` (Smooth Proximity Regressor) | `0.83581` | `0.84254` | `0.80469` | — |
| Single `snap_lgbm` (Cold-Start History-Free Model) | `0.83892` | `0.84547` | `0.81476` | — |
| LeafGuard V1 Ensemble | `0.84353` | `0.86416` | `0.74267` | `0.96114` |
| LeafGuard V2 Ensemble (+Cold-Start Gate +Platt) | `0.85613` | `0.86205` | `0.82944` | `0.96280` |
| **LeafGuard V3 Ensemble (финал: 5 архитектур + RealMLP + OvR + `z_eb`)** | **`0.86227`** | **`0.87113`** | **`0.82495`** | **`0.95912`** |

**Поклассовый OOF F1 на положительных строках (LeafGuard V3):**
- `imbalance`: **1.0000** | `misalignment`: **0.9973** | `bearing_wear`: **0.9972**
- `winding_overheat`: **0.9867** | `cavitation`: **0.9531** (Recall `1.0000`)
- `lubrication_loss`: **0.9300** | `overload`: **0.8495**
- Путаница `bearing_wear ↔ lubrication_loss`: **0 / 0**; `imbalance ↔ misalignment`: **0 / 0**.

---

## 3. Локальное дообучение RU/KZ LLM через `Soup` (на 4 GB VRAM)

Для локальной генерации естественных двуязычных инженерных объяснений (без внешних API) используется [`MakazhanAlpamys/Soup`](https://github.com/MakazhanAlpamys/Soup) с технологией **Layer Streaming** (`stream_layers: true`, 4-bit QLoRA), позволяющей дообучать `Qwen/Qwen2.5-3B-Instruct` прямо на ноутбуке с **RTX 3050 (4 GB VRAM)**:

```powershell
# 1. Собрать 100%-заземлённый двуязычный RU/KZ SFT-датасет из выходов ML + SHAP
python -m llm.build_sft_dataset --data-dir data --artifacts-dir artifacts --out llm/data/train.jsonl

# 2. Проверить конфиг и датасет без запуска обучения (Data Doctor)
soup train --config llm/soup.yaml --dry-run

# 3. Запустить локальное обучение с Layer Streaming
soup train --config llm/soup.yaml --yes

# 4. Экспортировать в локальный GGUF (Q4_K_M) для инференса без внешних API
soup export --model llm/output/leafguard-explainer-qwen25-3b --format gguf --quant q4_k_m
```

**Защита от галлюцинаций (`llm/guardrail.py`):** каждое число в ответе LLM сверяется с входным Fact-JSON от ML-модели и датчиков. При отсутствии GGUF-файла или на CPU-машине жюри система автоматически использует мгновенный детерминированный двуязычный RU/KZ движок на базе того же Fact-JSON.

---

## 4. Использование Codex CLI как помощника разработки

В Windows PowerShell запускайте Codex через `codex.cmd`:
```powershell
codex.cmd exec "Audit src/features.py and src/residuals.py for any possible temporal leakage or test-set fitting"
```

---

## 5. Проверка тестами
```powershell
pytest -v
```
Покрытие:
- `tests/test_no_leakage.py` — побитовый тест отсутствия утечки из будущего (`t+1` не влияет на `<= t`) и сброса окон при ремонте;
- `tests/test_guardrail.py` — проверка фильтра галлюцинаций в числах;
- `tests/test_predictions.py` — валидация формата `predictions.csv`.

---

## 6. Ограничения и допущения
1. **Холодный старт в 1-й день нового устройства:** при отсутствии истории агрегата модель опирается исключительно на норму по `asset_type` и контексту нагрузки/погоды; точность трендовых признаков растёт по мере накопления 3–7 дней наблюдений.
2. **Зависимость диагностики кавитации от гидравлических датчиков:** класс `cavitation` диагностируется только при наличии датчиков давления и расхода (насосы).
3. **Синтетическая природа данных хакатона:** при переносе на реальное предприятие потребуется рекалибровка порогов срабатывания под фактическую стоимость простоя vs выезда ремонтной бригады и интеграция с АСУ ТОиР.
4. **Локальная LLM и ресурсы:** дообучение/запуск GGUF-модели (Soup) опционально ускоряется на GPU (4+ GB VRAM); без GPU дашборд сохраняет 100% функциональности благодаря детерминированному RU/KZ NLG-движку.
