# Local GGUF numeric grounding report

Generated: 2026-11-29T10:15:18.189897+00:00

Active backend: `soup_gguf:leafguard-explainer-qwen25-3b.q4_k_m.gguf`. Model: `leafguard-explainer-qwen25-3b.q4_k_m.gguf`. Acceleration: `gpu_offload`; requested GPU layers: 12.

Native inference exercised: **True**. Evaluation completed: **True**.

Load error: none.

Selected 10 distinct highest-risk assets from `ui_bundle.parquet`. One bilingual explanation plus RU and KK chat per asset: 30 calls, 40 language checks.

| Metric | Observed |
| --- | ---: |
| Raw candidate numeric pass | 66.7% (28/42) |
| First raw candidate numeric pass | 60.0% |
| Returned language numeric pass | 100.0% (40/40) |
| Retried calls | 12 (40.0%) |
| Deterministic fallback calls | 9 (30.0%) |
| Generation errors | 0 |
| Median / maximum call latency, ms | 26659.31 / 68913.23 |

Raw rates count candidates actually received, including retries. Failed or empty generation has no numeric pass result; generation errors are reported separately. Returned rates include deterministic fallbacks. A fallback is not a successful raw model answer.

Numeric grounding only; rounding tolerance and approved domain constants apply. These observations do not measure semantic correctness or guarantee future responses.

Anonymous sample IDs, metrics and one anonymized returned-answer example; no source rows, fact JSON, prompts or raw generated candidates.

| Sample | Call | Latency, ms | Raw pass by attempt | Returned checks | Retry | Fallback |
| --- | --- | ---: | --- | --- | --- | --- |
| sample-01 | explanation/ru + kk | 68913.23 | fail, pass | ru: pass, kk: pass | True | True |
| sample-01 | chat/ru | 10640.18 | pass | ru: pass | False | False |
| sample-01 | chat/kk | 19234.99 | pass | kk: pass | False | False |
| sample-02 | explanation/ru + kk | 29071.21 | pass | ru: pass, kk: pass | False | True |
| sample-02 | chat/ru | 10049.67 | fail, pass | ru: pass | True | False |
| sample-02 | chat/kk | 28355.01 | pass | kk: pass | False | False |
| sample-03 | explanation/ru + kk | 56213.52 | fail, fail | ru: pass, kk: pass | True | True |
| sample-03 | chat/ru | 8100.03 | pass | ru: pass | False | False |
| sample-03 | chat/kk | 20255.75 | pass | kk: pass | False | False |
| sample-04 | explanation/ru + kk | 51599.12 | fail, pass | ru: pass, kk: pass | True | False |
| sample-04 | chat/ru | 7636.06 | pass | ru: pass | False | False |
| sample-04 | chat/kk | 26790.63 | fail, fail | kk: pass | True | True |
| sample-05 | explanation/ru + kk | 26716.12 | pass | ru: pass, kk: pass | False | True |
| sample-05 | chat/ru | 14551.66 | fail, pass | ru: pass | True | False |
| sample-05 | chat/kk | 24971.55 | pass | kk: pass | False | False |
| sample-06 | explanation/ru + kk | 57280.15 | fail, pass | ru: pass, kk: pass | True | False |
| sample-06 | chat/ru | 5767.87 | pass | ru: pass | False | False |
| sample-06 | chat/kk | 9442.57 | pass | kk: pass | False | False |
| sample-07 | explanation/ru + kk | 54033.42 | fail, pass | ru: pass, kk: pass | True | True |
| sample-07 | chat/ru | 11737.87 | fail, pass | ru: pass | True | False |
| sample-07 | chat/kk | 44572.59 | fail, pass | kk: pass | True | False |
| sample-08 | explanation/ru + kk | 27467.53 | pass | ru: pass, kk: pass | False | True |
| sample-08 | chat/ru | 14614.73 | fail, pass | ru: pass | True | False |
| sample-08 | chat/kk | 20250.62 | pass | kk: pass | False | False |
| sample-09 | explanation/ru + kk | 30580.78 | pass | ru: pass, kk: pass | False | True |
| sample-09 | chat/ru | 22696.18 | fail, pass | ru: pass | True | False |
| sample-09 | chat/kk | 28203.57 | pass | kk: pass | False | False |
| sample-10 | explanation/ru + kk | 26635.67 | pass | ru: pass, kk: pass | False | True |
| sample-10 | chat/ru | 29434.13 | pass | ru: pass | False | False |
| sample-10 | chat/kk | 26682.94 | pass | kk: pass | False | False |

Model load latency: 1621.15 ms.

## Anonymized returned-answer example

These are returned answers after the guardrail. The source and fallback flag identify whether each example came from native inference or the deterministic template.

**explanation / ru** · source `deterministic_grounded` · fallback `True` · numeric pass `True`

Высокая вероятность «Расцентровка валов» (риск 99.9%) (нагрузка 78.3%, воздух 19.7°C, 291 дн. после ремонта). Ключевые отклонения от нормы для текущей нагрузки: Вибрация на 2-й гармонике (2X): 3.35 мм/с (норма 0.24 мм/с, +3.11 мм/с / +1309.7%, за 7д +1.76 мм/с); Общая вибрация: 3.36 мм/с (норма 0.49 мм/с, +2.86 мм/с / +578.9%, за 7д +1.75 мм/с).

**explanation / kk** · source `deterministic_grounded` · fallback `True` · numeric pass `True`

«Біліктердің осьтен ауытқуы» ықтималдығы жоғары (қауіп 99.9%) (жүктеме 78.3%, ауа 19.7°C, жөндеуден кейін 291 күн). Ағымдағы жүктеме нормасынан негізгі ауытқулар: 2-гармоникадағы діріл (2X): 3.35 мм/с (норма 0.24 мм/с, +3.11 мм/с / +1309.7%, 7 күнде +1.76 мм/с); Жалпы діріл: 3.36 мм/с (норма 0.49 мм/с, +2.86 мм/с / +578.9%, 7 күнде +1.75 мм/с).

**chat / ru** · source `soup_gguf:leafguard-explainer-qwen25-3b.q4_k_m.gguf` · fallback `False` · numeric pass `True`

1 и 2 сильнее всего отклонились от нормы с показателями вибрации на 2-й гармонике (2X) (3.35 мм/с / Норма 0.24 мм/с, +3.11 мм/с / +1309.7 %) и общая вибрация (3.36 мм/с / Норма 0.49 мм/с, +2.86 мм/с / +578.9 %).

**chat / kk** · source `soup_gguf:leafguard-explainer-qwen25-3b.q4_k_m.gguf` · fallback `False` · numeric pass `True`

{"repair_recommendation": 2, "reasoning": "Ауыз шайтатын шағымдагы тіркейіптерді тексеру ықтималыгы жоғары (99.9%) (жүктемегі 78.3%, ауандар 19.7°C). Ауыз шайтатын негізінде жүктемегінөйлік шалтудан кұттығы аралас болып, жалғыптарды ауытқу және жалғыздықтарды тексеру ықтималыгы жоғары. Жалғыптарды тексеру ықтималыгы: 99.9% (жүктемегі 78.3%, ауандар 19.7°C)."}
