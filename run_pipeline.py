"""One-command reproducible LeafGuard Predictive Maintenance orchestrator.

Examples:
  # Official hackathon data (placed in data/ and starter/):
  python run_pipeline.py --data-dir data --starter-dir starter

  # Full end-to-end sandbox verification (generates physics-based data_synth/ first):
  python run_pipeline.py --sandbox --fast
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import json
import os
import shlex
from pathlib import Path

from src.utils import load_config
from src.config_validation import validate_ml_config


def main() -> None:
    parser = argparse.ArgumentParser(description="LeafGuard Predictive Maintenance End-to-End Pipeline")
    parser.add_argument("--data-dir", help="Directory with train.csv, test.csv, assets.csv")
    parser.add_argument("--starter-dir", help="Directory with validate.py & evaluate.py")
    parser.add_argument("--artifacts-dir", help="Directory for model artifacts & UI cache")
    parser.add_argument("--out", help="Output predictions CSV path")
    parser.add_argument("--config", default="configs/ml_config.yaml")
    parser.add_argument("--sandbox", action="store_true", help="Generate synthetic data in data_synth/ and run full e2e check")
    parser.add_argument("--fast", action="store_true", help="Fast mode (fewer seeds/epochs)")
    parser.add_argument("--build-sft", action="store_true", help="Also build RU/KZ SFT JSONL dataset for Soup LLM")
    parser.add_argument('--dry-run', action='store_true', help='Validate resolved configuration without training or changing artifacts')
    parser.add_argument('--optuna-best', help='Explicit local best-parameter JSON overlay')
    args = parser.parse_args()
    cfg = load_config(args.config, best_params_path=args.optuna_best)
    report = validate_ml_config(cfg)
    paths = cfg.get('paths', {})
    args.data_dir = args.data_dir or paths.get('data_dir', 'data')
    args.starter_dir = args.starter_dir or paths.get('starter_dir', 'starter')
    args.artifacts_dir = args.artifacts_dir or paths.get('candidate_artifacts_dir', '.cache/pipeline_candidate/artifacts')
    args.out = args.out or str(Path(args.artifacts_dir) / 'predictions.csv')
    if args.dry_run:
        print(json.dumps({**report, 'data_dir': args.data_dir, 'artifacts_dir': args.artifacts_dir,
                          'predictions_out': args.out, 'optuna_best': args.optuna_best}, indent=2))
        return
    root = Path(__file__).resolve().parent
    out, artifacts = Path(args.out).resolve(), Path(args.artifacts_dir).resolve()
    protected = (root / 'predictions.csv', root / 'artifacts', root / 'data')
    if any(path == item or path.is_relative_to(item) for path in (out, artifacts) for item in protected):
        parser.error('The promoted V6 output is protected. Choose an isolated --out and --artifacts-dir.')
    from src.eda import run_eda
    from src.predict import run_predict_pipeline
    from src.synth_data import generate_synthetic_hackathon_data
    from src.train import train_pipeline

    data_dir = Path(args.data_dir)
    starter_dir = Path(args.starter_dir)
    if args.sandbox:
        data_dir = Path("data_synth")
        starter_dir = Path("starter_synth")
        generate_synthetic_hackathon_data(
            out_data_dir=data_dir,
            out_starter_dir=starter_dir,
            n_train_assets=80 if args.fast else 120,
            n_unseen_test_assets=20 if args.fast else 30,
            n_train_days=160 if args.fast else 240,
            n_test_days=60 if args.fast else 80,
        )

    if not (data_dir / "train.csv").exists():
        print(
            f"[ERROR] {data_dir / 'train.csv'} not found!\n"
            "Copy the official starter data into data/ OR run with --sandbox to verify end-to-end."
        )
        sys.exit(1)

    print("\n=== [1/4] EDA & Schema Auto-Resolution ===")
    run_eda(data_dir, args.config, args.artifacts_dir)

    print("\n=== [2/4] Strictly Causal Training + Temporal/Unseen CV ===")
    train_pipeline(data_dir=data_dir, cfg_path=args.config, artifacts_dir=args.artifacts_dir, fast=args.fast,
                   optuna_best_path=args.optuna_best)

    print("\n=== [3/4] Local Inference -> predictions.csv + UI Cache ===")
    run_predict_pipeline(
        data_dir=data_dir,
        artifacts_dir=args.artifacts_dir,
        predictions_out=args.out,
        build_ui_cache=True,
    )

    print("\n=== [4/4] Validation & Evaluation ===")
    val_script = starter_dir / "validate.py"
    if val_script.exists():
        # Support both official validate.py (validate(pred_path, test_path=...)) and CLI validate.py
        check_code = (
            f"import importlib.util; "
            f"spec = importlib.util.spec_from_file_location('starter_val', r'{val_script.resolve()}'); "
            f"mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            f"mod.validate(r'{Path(args.out).resolve()}', r'{(data_dir / 'test.csv').resolve()}'); "
            f"print('OFFICIAL VALIDATION PASSED!')"
        )
        try:
            subprocess.run([sys.executable, "-c", check_code], check=True)
        except subprocess.CalledProcessError:
            subprocess.run([sys.executable, str(val_script), args.out, str(data_dir / "test.csv")], check=True)
    eval_script = starter_dir / "evaluate.py"
    sandbox_labels = data_dir / "test_labels_sandbox.csv"
    if eval_script.exists() and sandbox_labels.exists():
        subprocess.run([sys.executable, str(eval_script), args.out, str(sandbox_labels)], check=True)

    if args.build_sft:
        from llm.build_sft_dataset import build_sft_dataset
        print("\n=== [Bonus] Building 100%-Grounded RU/KZ SFT Dataset for Soup ===")
        build_sft_dataset(data_dir=data_dir, artifacts_dir=args.artifacts_dir, out_path="llm/data/train.jsonl")

    dashboard = 'uvicorn app.backend:app --host 127.0.0.1 --port 8000'
    safe_config = args.config.replace("'", "''")
    safe_artifacts = str(Path(args.artifacts_dir).resolve())
    if os.name == 'nt':
        dashboard = (f"$env:LEAFGUARD_CONFIG='{safe_config}'; "
                     f"$env:LEAFGUARD_ARTIFACTS='{safe_artifacts.replace(chr(39), chr(39) * 2)}'; {dashboard}")
    else:
        dashboard = (f'LEAFGUARD_CONFIG={shlex.quote(args.config)} '
                     f'LEAFGUARD_ARTIFACTS={shlex.quote(safe_artifacts)} {dashboard}')
    print(
        "\n[DONE] Pipeline completed successfully!\n"
        f"  - Launch Engineer Dashboard: {dashboard}\n"
    )


if __name__ == "__main__":
    main()
