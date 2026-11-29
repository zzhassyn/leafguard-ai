#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON=.venv/bin/python
CONFIG=configs/ml_config_brev_max.yaml
TUNE=0
TRIALS=80
DRY_RUN=0
while (($#)); do
  case "$1" in
    --tune) TUNE=1; shift ;;
    --n-trials) TRIALS="${2:?missing trial count}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -x "$PYTHON" ]] || { echo 'Run bash scripts/setup_brev.sh first.' >&2; exit 1; }
"$PYTHON" run_pipeline.py --config "$CONFIG" --dry-run
((DRY_RUN == 0)) || exit 0
for input in data/train.csv data/test.csv data/assets.csv predictions.csv; do
  [[ -f "$input" ]] || { echo "Missing required input: $input" >&2; exit 1; }
done
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_DISABLED=true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "Brev Max requires CUDA"; print(torch.cuda.get_device_name(0))'

# Preserve before training; never overwrite an earlier backup.
"$PYTHON" - <<'PY'
from pathlib import Path
import shutil
destination = Path('artifacts/v3_backup')
destination.mkdir(parents=True, exist_ok=True)
for source in map(Path, ['predictions.csv', 'artifacts/cv_summary.json', 'artifacts/oof_predictions.csv', 'artifacts/error_analysis.json']):
    target = destination / source.name
    if source.is_file() and not target.exists():
        shutil.copy2(source, target)
PY

OPTUNA_ARGS=()
if ((TUNE)); then
  "$PYTHON" -m src.tune_optuna --config "$CONFIG" --n-trials "$TRIALS" --out artifacts/optuna_best_brev.json
  OPTUNA_ARGS=(--optuna-best artifacts/optuna_best_brev.json)
fi
"$PYTHON" run_pipeline.py --config "$CONFIG" "${OPTUNA_ARGS[@]}"
"$PYTHON" -m src.error_analysis --summary artifacts/v4_max/cv_summary.json --oof artifacts/v4_max/oof_predictions.csv --out artifacts/v4_max/error_analysis.json
"$PYTHON" -m src.blend_versions --v4-dir artifacts/v4_max --test-path data/test.csv
"$PYTHON" starter/validate.py predictions.csv data/test.csv
"$PYTHON" scripts/package_brev_artifacts.py
echo 'Created brev_v4_artifacts.tar.gz. Read artifacts/blend_report.json to see whether V4 was promoted.'
echo 'After downloading the archive, delete confidential data/ from the Brev instance.'
