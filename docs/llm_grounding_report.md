# Local GGUF numeric grounding report

Generated: 2026-11-29T20:04:17.230607+00:00

Active backend: `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf`. Model: `leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf`. Acceleration: `gpu_offload`; requested GPU layers: -1.

Native inference exercised: **True**. Evaluation completed: **True**.

Load error: none.

Selected 10 distinct highest-risk assets from `ui_bundle.parquet`. One bilingual explanation plus RU and KK chat per asset: 30 calls, 40 language checks.

| Metric | Observed |
| --- | ---: |
| Raw candidate numeric pass | 100.0% (30/30) |
| First raw candidate numeric pass | 100.0% |
| Returned language numeric pass | 100.0% (40/40) |
| Retried calls | 0 (0.0%) |
| Deterministic fallback calls | 0 (0.0%) |
| Generation errors | 0 |
| Median / maximum call latency, ms | 12100.86 / 28464.02 |

Raw rates count candidates actually received, including retries. Failed or empty generation has no numeric pass result; generation errors are reported separately. Returned rates include deterministic fallbacks. A fallback is not a successful raw model answer.

Numeric grounding only; rounding tolerance and approved domain constants apply. These observations do not measure semantic correctness or guarantee future responses.

Anonymous sample IDs, metrics and one anonymized returned-answer example; no source rows, fact JSON, prompts or raw generated candidates.

| Sample | Call | Latency, ms | Raw pass by attempt | Returned checks | Retry | Fallback |
| --- | --- | ---: | --- | --- | --- | --- |
| sample-01 | explanation/ru + kk | 28464.02 | pass | ru: pass, kk: pass | False | False |
| sample-01 | chat/ru | 16269.3 | pass | ru: pass | False | False |
| sample-01 | chat/kk | 20583.32 | pass | kk: pass | False | False |
| sample-02 | explanation/ru + kk | 27001.92 | pass | ru: pass, kk: pass | False | False |
| sample-02 | chat/ru | 16116.92 | pass | ru: pass | False | False |
| sample-02 | chat/kk | 20232.42 | pass | kk: pass | False | False |
| sample-03 | explanation/ru + kk | 26883.13 | pass | ru: pass, kk: pass | False | False |
| sample-03 | chat/ru | 16400.95 | pass | ru: pass | False | False |
| sample-03 | chat/kk | 21108.36 | pass | kk: pass | False | False |
| sample-04 | explanation/ru + kk | 25347.83 | pass | ru: pass, kk: pass | False | False |
| sample-04 | chat/ru | 20870.04 | pass | ru: pass | False | False |
| sample-04 | chat/kk | 12406.0 | pass | kk: pass | False | False |
| sample-05 | explanation/ru + kk | 12122.16 | pass | ru: pass, kk: pass | False | False |
| sample-05 | chat/ru | 7100.68 | pass | ru: pass | False | False |
| sample-05 | chat/kk | 8579.56 | pass | kk: pass | False | False |
| sample-06 | explanation/ru + kk | 12257.06 | pass | ru: pass, kk: pass | False | False |
| sample-06 | chat/ru | 6963.15 | pass | ru: pass | False | False |
| sample-06 | chat/kk | 7322.14 | pass | kk: pass | False | False |
| sample-07 | explanation/ru + kk | 12184.79 | pass | ru: pass, kk: pass | False | False |
| sample-07 | chat/ru | 6914.38 | pass | ru: pass | False | False |
| sample-07 | chat/kk | 8056.06 | pass | kk: pass | False | False |
| sample-08 | explanation/ru + kk | 12045.16 | pass | ru: pass, kk: pass | False | False |
| sample-08 | chat/ru | 6816.56 | pass | ru: pass | False | False |
| sample-08 | chat/kk | 8023.18 | pass | kk: pass | False | False |
| sample-09 | explanation/ru + kk | 12079.57 | pass | ru: pass, kk: pass | False | False |
| sample-09 | chat/ru | 6922.94 | pass | ru: pass | False | False |
| sample-09 | chat/kk | 7246.44 | pass | kk: pass | False | False |
| sample-10 | explanation/ru + kk | 10972.92 | pass | ru: pass, kk: pass | False | False |
| sample-10 | chat/ru | 6326.69 | pass | ru: pass | False | False |
| sample-10 | chat/kk | 7699.72 | pass | kk: pass | False | False |

Model load latency: 8654.2 ms.

## Anonymized returned-answer example

These are returned answers after the guardrail. The source and fallback flag identify whether each example came from native inference or the deterministic template.

**explanation / ru** · source `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf` · fallback `False` · numeric pass `True`

Высокая вероятность «Расцентровка валов» (риск 99.9%) (нагрузка 78.7%, воздух 22.0°C, 235 дн. после ремонта). Ключевые отклонения от нормы для текущей нагрузки: Вибрация на 2-й гармонике (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, за 7д +1.75 мм/с); Пиковая вибрация: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, за 7д +3.2 мм/с).

**explanation / kk** · source `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf` · fallback `False` · numeric pass `True`

«Біліктердің осьтен ауытқуы» ықтималдығы жоғары (қауіп 99.9%) (жүктеме 78.7%, ауа 22.0°C, жөндеуден кейін 235 күн). Ағымдағы жүктеме нормасынан негізгі ауытқулар: 2-гармоникадағы діріл (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, 7 күнде +1.75 мм/с); Шыңдық діріл: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, 7 күнде +3.2 мм/с).

**chat / ru** · source `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf` · fallback `False` · numeric pass `True`

Высокая вероятность «Расцентровка валов» (риск 99.9%) (нагрузка 78.7%, воздух 22.0°C, 235 дн. после ремонта). Ключевые отклонения от нормы для текущей нагрузки: Вибрация на 2-й гармонике (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, за 7д +1.75 мм/с); Пиковая вибрация: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, за 7д +3.2 мм/с). Главные отклонения: Вибрация на 2-й гармонике (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, за 7д +1.75 мм/с); Пиковая вибрация: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, за 7д +3.2 мм/с).

**chat / kk** · source `soup_gguf:leafguard-explainer-qwen25-3b-v2.q4_k_m.gguf` · fallback `False` · numeric pass `True`

Жеделдігі: 48 сағат ішінде лазерлік осьтеу және муфтаның серпімді элементтерін тозуға, жарықтарға және қызу іздеріне тексеру. «Біліктердің осьтен ауытқуы» ықтималдығы жоғары (қауіп 99.9%) (жүктеме 78.7%, ауа 22.0°C, жөндеуден кейін 235 күн). Ағымдағы жүктеме нормасынан негізгі ауытқулар: 2-гармоникадағы діріл (2X): 4.23 мм/с (норма 0.22 мм/с, +4.01 мм/с / +1823.2%, 7 күнде +1.75 мм/с); Шыңдық діріл: 6.94 мм/с (норма 0.61 мм/с, +6.33 мм/с / +1035.5%, 7 күнде +3.2 мм/с). Тексеру жоспары: 1) Муфтаның серпімді элементтерін тозуға және жарықтарға тексеру. 2) Жетек пен орындаушы механизм біліктеріне лазерлік осьтеу жүргізу.
