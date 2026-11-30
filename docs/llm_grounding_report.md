# Local GGUF numeric grounding report

Generated: 2026-11-30T14:27:31.157175+00:00

Active backend: `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf`. Model: `leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf`. Acceleration: `gpu_offload`; requested GPU layers: -1.

Native inference exercised: **True**. Evaluation completed: **True**.

Load error: none.

Selected 10 distinct highest-risk assets from `ui_bundle.parquet`. One bilingual explanation plus RU and KK chat per asset: 30 calls, 40 language checks.

| Metric | Observed |
| --- | ---: |
| Raw candidate numeric pass | 96.8% (30/31) |
| First raw candidate numeric pass | 96.7% |
| Returned language numeric pass | 100.0% (40/40) |
| Retried calls | 1 (3.3%) |
| Deterministic fallback calls | 0 (0.0%) |
| Generation errors | 0 |
| Median / maximum call latency, ms | 6896.53 / 13967.14 |

Raw rates count candidates actually received, including retries. Failed or empty generation has no numeric pass result; generation errors are reported separately. Returned rates include deterministic fallbacks. A fallback is not a successful raw model answer.

Numeric grounding only; rounding tolerance and approved domain constants apply. These observations do not measure semantic correctness or guarantee future responses.

Anonymous sample IDs, metrics and one anonymized returned-answer example; no source rows, fact JSON, prompts or raw generated candidates.

| Sample | Call | Latency, ms | Raw pass by attempt | Returned checks | Retry | Fallback |
| --- | --- | ---: | --- | --- | --- | --- |
| sample-01 | explanation/ru + kk | 11254.54 | pass | ru: pass, kk: pass | False | False |
| sample-01 | chat/ru | 5765.1 | pass | ru: pass | False | False |
| sample-01 | chat/kk | 13967.14 | fail, pass | kk: pass | True | False |
| sample-02 | explanation/ru + kk | 10085.25 | pass | ru: pass, kk: pass | False | False |
| sample-02 | chat/ru | 5750.21 | pass | ru: pass | False | False |
| sample-02 | chat/kk | 6921.36 | pass | kk: pass | False | False |
| sample-03 | explanation/ru + kk | 9698.31 | pass | ru: pass, kk: pass | False | False |
| sample-03 | chat/ru | 5598.87 | pass | ru: pass | False | False |
| sample-03 | chat/kk | 6878.39 | pass | kk: pass | False | False |
| sample-04 | explanation/ru + kk | 10080.77 | pass | ru: pass, kk: pass | False | False |
| sample-04 | chat/ru | 5768.75 | pass | ru: pass | False | False |
| sample-04 | chat/kk | 6914.67 | pass | kk: pass | False | False |
| sample-05 | explanation/ru + kk | 10161.14 | pass | ru: pass, kk: pass | False | False |
| sample-05 | chat/ru | 5709.72 | pass | ru: pass | False | False |
| sample-05 | chat/kk | 6674.8 | pass | kk: pass | False | False |
| sample-06 | explanation/ru + kk | 9999.1 | pass | ru: pass, kk: pass | False | False |
| sample-06 | chat/ru | 5795.26 | pass | ru: pass | False | False |
| sample-06 | chat/kk | 6691.06 | pass | kk: pass | False | False |
| sample-07 | explanation/ru + kk | 10098.24 | pass | ru: pass, kk: pass | False | False |
| sample-07 | chat/ru | 5774.25 | pass | ru: pass | False | False |
| sample-07 | chat/kk | 7019.96 | pass | kk: pass | False | False |
| sample-08 | explanation/ru + kk | 10197.04 | pass | ru: pass, kk: pass | False | False |
| sample-08 | chat/ru | 5676.33 | pass | ru: pass | False | False |
| sample-08 | chat/kk | 7048.4 | pass | kk: pass | False | False |
| sample-09 | explanation/ru + kk | 10187.47 | pass | ru: pass, kk: pass | False | False |
| sample-09 | chat/ru | 5785.58 | pass | ru: pass | False | False |
| sample-09 | chat/kk | 6068.46 | pass | kk: pass | False | False |
| sample-10 | explanation/ru + kk | 9235.51 | pass | ru: pass, kk: pass | False | False |
| sample-10 | chat/ru | 5327.73 | pass | ru: pass | False | False |
| sample-10 | chat/kk | 6792.89 | pass | kk: pass | False | False |

UI artifact SHA-256: `9cc6d368331e00e9f039ecc871c57247aa6e9aa1a732f374c98374914e69f2c2`.
Saved CV protocol: `strictly_causal_4fold_temporal_unseen_v8_grand`.

Model load latency: 6966.24 ms.

## Anonymized returned-answer example

These are returned answers after the guardrail. The source and fallback flag identify whether each example came from native inference or the deterministic template.

**explanation / ru** · source `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf` · fallback `False` · numeric pass `True`

Высокая вероятность «Расцентровка валов» (риск 99.8%) (нагрузка 78.7%, воздух 22.0°C, 235 дн. после ремонта). Ключевые отклонения от нормы для текущей нагрузки: Вибрация на 2-й гармонике (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, за 7д +1.75 мм/с); Пиковая вибрация: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, за 7д +3.2 мм/с).

**explanation / kk** · source `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf` · fallback `False` · numeric pass `True`

«Біліктердің осьтен ауытқуы» ықтималдығы жоғары (қауіп 99.8%) (жүктеме 78.7%, ауа 22.0°C, жөндеуден кейін 235 күн). Ағымдағы жүктеме нормасынан негізгі ауытқулар: 2-гармоникадағы діріл (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, 7 күнде +1.75 мм/с); Шыңдық діріл: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, 7 күнде +3.2 мм/с).

**chat / ru** · source `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf` · fallback `False` · numeric pass `True`

Высокая вероятность «Расцентровка валов» (риск 99.8%) (нагрузка 78.7%, воздух 22.0°C, 235 дн. после ремонта). Ключевые отклонения от нормы для текущей нагрузки: Вибрация на 2-й гармонике (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, за 7д +1.75 мм/с); Пиковая вибрация: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, за 7д +3.2 мм/с). Главные отклонения: Вибрация на 2-й гармонике (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, за 7д +1.75 мм/с); Пиковая вибрация: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, за 7д +3.2 мм/с).

**chat / kk** · source `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf` · fallback `False` · numeric pass `True`

Жеделдігі: 48 сағат ішінде лазерлік осьтеу және муфтаның серпімді элементтерін тозуға, жарықтарға және қызу іздеріне тексеру. «Біліктердің осьтен ауытқуы» ықтималдығы жоғары (қауіп 99.8%) (жүктеме 78.7%, ауа 22.0°C, жөндеуден кейін 235 күн). Негізгі датчиктер: 2-гармоникадағы діріл (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, 7 күнде +1.75 мм/с); Шыңдық діріл: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, 7 күнде +3.2 мм/с). Тексеру жоспары: 1) Муфтаның серпімді элементтерін тозуға және жарықтарға тексеру. 2) Жетек пен орындаушы механизм біліктеріне лазерлік осьтеу жүргізу.
