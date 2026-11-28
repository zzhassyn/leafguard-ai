"""Auto-inspector for official hackathon starter files (starter/evaluate.py, validate.py, data/).

Run immediately after copying the official starter repo into data/ and starter/:
    python -m src.inspect_starter --data-dir data --starter-dir starter
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.eda import run_eda
from src.schema import merge_assets, resolve_schema
from src.utils import load_config


def inspect_starter(data_dir: str | Path = "data", starter_dir: str | Path = "starter") -> None:
    data_dir = Path(data_dir)
    starter_dir = Path(starter_dir)

    print("=== 1. CHECKING REQUIRED FILES ===")
    for name in ["train.csv", "test.csv", "assets.csv"]:
        p = data_dir / name
        print(f"  {p}: {'OK' if p.exists() else 'MISSING'}")
    for name in ["validate.py", "evaluate.py"]:
        p = starter_dir / name
        print(f"  {p}: {'OK' if p.exists() else 'MISSING'}")

    eval_p = starter_dir / "evaluate.py"
    if eval_p.exists():
        print("\n=== 2. INSPECTING evaluate.py (CRITICAL FOR macro_f1_mode) ===")
        code = eval_p.read_text(encoding="utf-8", errors="replace")
        print(code[:2500])
        if "!= 'healthy'" in code or '!= "healthy"' in code or "fault_mask" in code or "mask" in code:
            print("\n>>> DETECTED: evaluate.py likely filters fault rows (macro_f1_mode: fault_only).")
        else:
            print("\n>>> CHECK MANUALLY: verify whether evaluate.py filters healthy rows or evaluates all rows!")

    if (data_dir / "train.csv").exists() and (data_dir / "test.csv").exists():
        print("\n=== 3. SCHEMA RESOLUTION & EDA ===")
        cfg = load_config("configs/ml_config.yaml")
        train_df = pd.read_csv(data_dir / "train.csv")
        assets_p = data_dir / "assets.csv"
        assets_df = pd.read_csv(assets_p) if assets_p.exists() else None
        merged = merge_assets(train_df, assets_df, cfg)
        schema = resolve_schema(merged, cfg)
        print("Canonical column mapping:")
        for k, v in schema.mapping.items():
            print(f"  {k:22s} -> {v}")
        if schema.extra_numeric_sensors:
            print(f"Auto-detected extra numeric sensors: {schema.extra_numeric_sensors}")
        unmapped = [c for c in merged.columns if c not in schema.mapping.values() and c not in schema.extra_numeric_sensors]
        if unmapped:
            print(f"Unmapped columns (review if needed): {unmapped}")
        run_eda(data_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--starter-dir", default="starter")
    args = parser.parse_args()
    inspect_starter(args.data_dir, args.starter_dir)
