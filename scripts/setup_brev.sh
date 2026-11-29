#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ "$(uname -s)" == Linux ]] || { echo 'Run setup_brev.sh on the Brev Linux GPU instance.' >&2; exit 1; }

# Official installers: docs.astral.sh/uv/getting-started/installation/
# CUDA wheel: pytorch.org/get-started/previous-versions/ (PyTorch 2.8.0, cu128).
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/0.13.10/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv python install 3.12
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 .venv
fi
PYTHON=.venv/bin/python
uv pip install --python "$PYTHON" 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$PYTHON" -r pyproject.toml --extra dl 'tabicl>=2.0.0' huggingface-hub
"$PYTHON" - <<'PY'
import sys
import torch
assert sys.version_info[:2] == (3, 12), 'Expected Python 3.12; recreate .venv on Linux.'
assert torch.cuda.is_available(), 'CUDA is unavailable. Check the NVIDIA driver and CUDA wheel.'
print('GPU:', torch.cuda.get_device_name(0), '| torch:', torch.__version__, '| bf16:', torch.cuda.is_bf16_supported())
PY

# Fetch official pretrained weights once during setup, before offline training.
# Source: github.com/soda-inria/tabicl (no auth token or external datasets).
"$PYTHON" - <<'PY'
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download
destination = Path('artifacts/pretrained/tabicl.ckpt')
if not destination.is_file():
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = hf_hub_download(repo_id='jingang/TabICL', filename='tabicl-classifier-v2-20260212.ckpt', token=False)
    shutil.copyfile(checkpoint, destination)
print('Local TabICL checkpoint:', destination.resolve())
PY
mkdir -p artifacts
uv pip freeze --python "$PYTHON" > artifacts/brev_requirements.txt
"$PYTHON" run_pipeline.py --config configs/ml_config_brev_max.yaml --dry-run
echo 'Setup complete. Put official CSVs in data/, then: bash scripts/run_brev_v4_max.sh'
