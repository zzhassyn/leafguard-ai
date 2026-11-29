# V4-MAX on Brev

Use a Linux instance with an L40S 48 GB, A100 80 GB, or H100 80 GB, at least 16 vCPUs and 64 GB RAM. Copy this updated repository, the existing `predictions.csv`, and `artifacts/v2_backup/` and `artifacts/v3_backup/` to the instance. Place the official `train.csv`, `test.csv`, and `assets.csv` in `data/` separately. Never add them to Git. Do not copy the Windows `.venv`.

From the repository directory on Brev:

```bash
bash scripts/setup_brev.sh
bash scripts/run_brev_v4_max.sh
```

For the optional 80-trial-per-family GPU search followed by nested tuning inside each outer training fold:

```bash
bash scripts/run_brev_v4_max.sh --tune --n-trials 80
```

Nested search also uses 80 trials per family (`tuning.nested_n_trials`). This is a very expensive run. The default command skips search and trains the full configured ensemble. The outer evaluation always uses four expanding temporal folds, a seven-day embargo, and an asset-type-stratified 20% unseen-asset holdout. Early stopping never consults outer validation labels.

Optuna searches a representative seed per family; fixed CatBoost depth bags are evaluated together. Saved winners include the evaluated iteration budgets, and the production ensemble bags them over its configured seeds. Search scores are diagnostics; the pipeline's nested outer-fold results supply the promotion score.

Read-only configuration checks:

```bash
.venv/bin/python run_pipeline.py --config configs/ml_config_brev_max.yaml --dry-run
bash scripts/run_brev_v4_max.sh --dry-run
```

Setup installs Python 3.12, CUDA PyTorch, the project dependencies, pytabkit and TabICL, and prefetches the official TabICL checkpoint to `artifacts/pretrained/tabicl.ckpt`. Training and inference then run offline. Sources: [uv installer](https://docs.astral.sh/uv/getting-started/installation/), [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/), [TabICL](https://github.com/soda-inria/tabicl). `artifacts/brev_requirements.txt` records the resolved environment.

The runner writes V4 candidates, probability exports, OOF predictions and model bundles under `artifacts/v4_max/`. It preserves the root submission until the promotion gate passes **both** AP > 0.86227 and fault-only macro-F1 >= 0.965. It runs the official validator on the candidate before atomically replacing `predictions.csv`. A failed metric gate leaves V3 in place and still packages the run for inspection. See `artifacts/blend_report.json` for the promotion decision.

To inspect the V4 dashboard cache on Brev:

```bash
LEAFGUARD_CONFIG=configs/ml_config_brev_max.yaml .venv/bin/uvicorn app.backend:app --host 127.0.0.1 --port 8000
```

Missing or incomplete requested version backups refuse automatic promotion; the runner still packages the diagnostics.

V2/V3 backups contain hard fault decisions and were postprocessed using all OOF labels. The blender aligns their IDs, folds and labels, reports them, and excludes them from automatic promotion without a complete LOFO audit and class probabilities. Their optimistic postprocessing cannot be reversed from the saved CSVs. When V4 is the only auditable version, the gate evaluates its existing cross-fitted predictions directly, without fitting an additional layer on those labels. Regenerated auditable versions can be blended with separate LOFO-selected risk and fault weights.

Copy the result back from a local PowerShell terminal (replace the SSH endpoint and remote directory):

```powershell
scp USER@BREV_HOST:~/hack-f38b0b5a-leaf/brev_v4_artifacts.tar.gz C:\Users\zhasy\Desktop\hack-f38b0b5a-leaf\
```

The archive contains only `predictions.csv` and files under `artifacts/`; the packager refuses data directories, raw input CSV filenames and symlinks. After downloading and checking the archive, delete confidential `data/` from the Brev instance.

No benchmark improvement is claimed until the GPU run produces its honest OOF report. The lightweight `configs/ml_config.yaml`, UI threshold 0.30, and `llm/` remain unchanged.
