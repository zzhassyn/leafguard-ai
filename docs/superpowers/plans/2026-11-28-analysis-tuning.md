# Error analysis and tuning implementation plan

**Goal:** Add diagnostic and fast tuning commands while preserving prediction, training, and API contracts.

**Design:** Reuse the existing temporal/unseen splitter, feature engine, masks, and metric definitions. Cache features independently within each fold. Tune binary risk and conditional fault models with one multi-objective study per GBDT family, retaining AP and macro-F1 on the Pareto front. Keep tuning separate from production training and never load test data. Use bounded rounds, early stopping, one seed, and limited threads. Do not fit calibration or class multipliers on scored OOF rows.

**Approaches:** Wrapping full ensemble training would repeatedly build features and fit unrelated models. A standalone two-head tuner avoids that cost and handles classes missing from individual folds. This is an implementation choice within the requested scope.

**Compatibility:** Existing CV summaries contain aggregate scores only, so they cannot recover per-class errors. New training runs add OOF CSV and detailed analysis to the summary without removing existing fields. Analysis also accepts standalone OOF CSV/parquet and labeled confusion matrices. Old summaries without OOF receive an actionable diagnostic.

**Execution:** Implement in the current workspace, preserving pre-existing uncommitted work. No branch, commit, dependency installation, or production artifact replacement is required.

- [x] Add hand-checked metric/report tests, temporal/unseen fold checks, and real model smoke tests including absent classes.
- [x] Implement `src/error_analysis.py`, OOF exports in `src/train.py`, and report loading/printing.
- [x] Implement `src/tune_optuna.py` with cached fold-local features, bounded multi-objective studies, and reproducible JSON results.
- [x] Batch UI/history columns with `pd.concat(axis=1)` and migrate FastAPI initialization to lifespan.
- [x] Document commands, run focused tests and the full suite, and inspect the final changes.

**Review focus:** Never infer detailed errors from scalar metrics; include healthy false positives in all-row precision; keep absent classes in macro averaging; align fold-local class probabilities; retain embargo and unseen assets; preserve UI row alignment and column dtypes.

**Verification:** Full suite: 31 passed. Real small studies cover all three model families; isolated training verifies OOF export and existing bundle output. The wide-frame regression first reproduced the fragmentation warning and now passes. Metric-mode override regression first failed and now passes. CLI help and the legacy-summary diagnostic were checked. Independent tuning review reported no material findings. LightGBM 4.7 emits 16 `eval_set` deprecation warnings; FastAPI startup no longer uses the deprecated event decorator. Existing production artifacts were not replaced.
