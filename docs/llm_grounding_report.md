# Local GGUF numeric grounding report

Generated: 2026-11-30T09:49:02.606711+00:00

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
| Median / maximum call latency, ms | 6223.38 / 10416.74 |

Raw rates count candidates actually received, including retries. Failed or empty generation has no numeric pass result; generation errors are reported separately. Returned rates include deterministic fallbacks. A fallback is not a successful raw model answer.

Numeric grounding only; rounding tolerance and approved domain constants apply. These observations do not measure semantic correctness or guarantee future responses.

Anonymous sample IDs, metrics and one anonymized returned-answer example; no source rows, fact JSON, prompts or raw generated candidates.

| Sample | Call | Latency, ms | Raw pass by attempt | Returned checks | Retry | Fallback |
| --- | --- | ---: | --- | --- | --- | --- |
| sample-01 | explanation/ru + kk | 10416.74 | pass | ru: pass, kk: pass | False | False |
| sample-01 | chat/ru | 5617.04 | pass | ru: pass | False | False |
| sample-01 | chat/kk | 6807.66 | pass | kk: pass | False | False |
| sample-02 | explanation/ru + kk | 9361.13 | pass | ru: pass, kk: pass | False | False |
| sample-02 | chat/ru | 5210.55 | pass | ru: pass | False | False |
| sample-02 | chat/kk | 5850.13 | pass | kk: pass | False | False |
| sample-03 | explanation/ru + kk | 8787.95 | pass | ru: pass, kk: pass | False | False |
| sample-03 | chat/ru | 5092.96 | pass | ru: pass | False | False |
| sample-03 | chat/kk | 6292.48 | pass | kk: pass | False | False |
| sample-04 | explanation/ru + kk | 9177.12 | pass | ru: pass, kk: pass | False | False |
| sample-04 | chat/ru | 5243.65 | pass | ru: pass | False | False |
| sample-04 | chat/kk | 6302.76 | pass | kk: pass | False | False |
| sample-05 | explanation/ru + kk | 9282.79 | pass | ru: pass, kk: pass | False | False |
| sample-05 | chat/ru | 5252.96 | pass | ru: pass | False | False |
| sample-05 | chat/kk | 6150.3 | pass | kk: pass | False | False |
| sample-06 | explanation/ru + kk | 9222.76 | pass | ru: pass, kk: pass | False | False |
| sample-06 | chat/ru | 5225.18 | pass | ru: pass | False | False |
| sample-06 | chat/kk | 6154.28 | pass | kk: pass | False | False |
| sample-07 | explanation/ru + kk | 9274.99 | pass | ru: pass, kk: pass | False | False |
| sample-07 | chat/ru | 5367.22 | pass | ru: pass | False | False |
| sample-07 | chat/kk | 5872.28 | pass | kk: pass | False | False |
| sample-08 | explanation/ru + kk | 9563.0 | pass | ru: pass, kk: pass | False | False |
| sample-08 | chat/ru | 5418.28 | pass | ru: pass | False | False |
| sample-08 | chat/kk | 6728.6 | pass | kk: pass | False | False |
| sample-09 | explanation/ru + kk | 8735.66 | pass | ru: pass, kk: pass | False | False |
| sample-09 | chat/ru | 4950.73 | pass | ru: pass | False | False |
| sample-09 | chat/kk | 6032.57 | pass | kk: pass | False | False |
| sample-10 | explanation/ru + kk | 9629.64 | pass | ru: pass, kk: pass | False | False |
| sample-10 | chat/ru | 5458.99 | pass | ru: pass | False | False |
| sample-10 | chat/kk | 6651.44 | pass | kk: pass | False | False |

UI artifact SHA-256: `98099cb9f3ca65c1e5097e297e758c2aceb19500a054f02f74c61eb28e19cf03`.
Saved CV protocol: `causal_4fold_v7_fault_transfer_on_saved_v6_risk`.

Model load latency: 2275.12 ms.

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
