# Demo, grounded local LLM and pitch implementation plan

> **For agentic workers:** use superpowers:subagent-driven-development. The user supplied the scope, output files and verification commands; implement in the existing workspace without changing live-training files.

**Goal:** demonstrate native Soup GGUF RU/KZ inference with verified deterministic fallback, honest evaluation, presentation charts, a three-minute demo kit, Telegram offline tests and reproducible documentation.

**Architecture:** retain the existing FastAPI/dashboard and Fact-JSON boundary. Verify every returned explanation/chat response, retry a rejected native generation once, and expose measured status without claiming that numeric token matching proves semantic correctness. Read derived artifacts for presentation outputs; never write the live ML inputs or run artifacts.

## Constraints

- Locked: `src/train.py`, `src/features.py`, `src/models_gbdt.py`, `src/models_sota.py`, `src/models_nn.py`, `src/postprocess.py`, `src/blend_versions.py`, `configs/ml_config_brev_max.yaml`, `scripts/*brev*`, `.cache/brev_upload/*`, `predictions.csv`, `data/*`.
- Snapshot recorded in ignored `.cache/demo_hardening/locked_before.json`; compare hashes at completion. Do not stage/commit data, CSVs, GGUF or LLM outputs.
- Keep CUDA/CPU native loading optional; missing/broken models must retain a checked RU/KZ deterministic path. Do not require Ollama.
- Report raw generation acceptance separately from guarded returned-response pass rates. Token accuracy and training loss are reported training results, not independent grounding evidence.

## Work units

- [ ] **Native explainer:** tests in `tests/test_llm_local.py` and `tests/test_guardrail.py` first; implement discovery, bounded retry, error handling, serialized inference and `LocalExplainerEngine.status()` in `llm/inference_local.py`; harden numeric matching as needed in `llm/guardrail.py`. Root installs the official CUDA 12.4 wheel, falling back to an official CPU wheel only if necessary.
- [ ] **Live evaluation:** `llm/eval_live_gguf.py` evaluates ten distinct highest-risk assets in both languages, records backend and latency, saves sanitized `docs/llm_grounding_report.md` plus JSON and distinguishes model rejections/retries/fallbacks.
- [ ] **Backend/UI:** first test `/api/health`, overview/meta status and badge behavior; add an `ai_backend` object and an accessible badge in `app/backend.py` / `app/static/index.html`. Health must remain available without UI artifacts. Test fake status must not require loading native weights.
- [ ] **Pitch charts:** `scripts/make_pitch_charts.py` reads available version summaries and UI artifacts, handles absent V4, flags optimistic/unaudited metrics and unknown baseline provenance, renders four named 300-DPI PNGs in `docs/charts/`. Add fixture-based tests and inspect rendered images.
- [ ] **Demo and Telegram:** `docs/demo_script_3min_ru.md` uses observed UI controls, exact RU/KZ questions and print-to-PDF work order steps; expose testable bot handlers/formatters and cover their behavior in `tests/test_tg_bot.py` without tokens/network.
- [ ] **README:** explain the architecture, reported Soup training numbers, measured live guardrail results, local reproduction, optional native runtime, demo launch, limitations and an explicit pending V4-MAX metrics line.

## Review and verification

- [ ] Native real GGUF load/generation or explicit clean fallback, both languages; no numeric failures in final returned responses on the evaluation sample.
- [ ] Four 300-DPI PNGs inspected for readability and honest labels.
- [ ] `.venv\Scripts\python.exe llm/eval_live_gguf.py`
- [ ] `.venv\Scripts\python.exe scripts/make_pitch_charts.py`
- [ ] `.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_guardrail.py tests/test_tg_bot.py tests/test_dashboard_summary.py -v`
- [ ] `node --test tests/dashboard.test.cjs`
- [ ] Relevant new tests and the full Python suite when changes stabilize; compare locked-file hashes and inspect `git status`/ignore rules.

## Review focus

Missing DLL/model/OOM, hallucinated numeric tokens and identifier/date tolerance poisoning, failed retry/invalid JSON, Kazakh fallback, non-thread-safe native generation, missing or optimistic metric sources, stale UI backend badges, Telegram HTML escaping and malformed callbacks, and accidental locked-file changes.
