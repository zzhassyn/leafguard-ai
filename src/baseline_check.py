"""Simple threshold baseline mirroring the hackathon starter baseline for local benchmarking."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.schema import merge_assets, resolve_schema
from src.utils import load_config
from src.validation import evaluate_predictions


def run_threshold_baseline(data_dir: str | Path, cfg_path: str | Path = "configs/ml_config.yaml") -> dict:
    cfg = load_config(cfg_path)
    data_dir = Path(data_dir)
    assets_path = data_dir / "assets.csv"
    assets_df = pd.read_csv(assets_path) if assets_path.exists() else None
    train_df = merge_assets(pd.read_csv(data_dir / "train.csv"), assets_df, cfg)
    test_df = merge_assets(pd.read_csv(data_dir / "test.csv"), assets_df, cfg)
    schema = resolve_schema(train_df, cfg)

    # Compute naive global z-scores on bearing_temp, winding_temp, vib_mean strictly from train
    sensors = [
        schema.col(r)
        for r in ("bearing_temp_mean", "winding_temp_mean", "vib_mean", "current")
        if schema.has(r)
    ]
    z_list = []
    for c in sensors:
        mu = float(train_df[c].mean())
        sd = max(1e-6, float(train_df[c].std()))
        z_list.append((test_df[c].fillna(mu).to_numpy(dtype=float) - mu) / sd)
    max_z = np.max(np.column_stack(z_list), axis=1)
    risk = 1.0 / (1.0 + np.exp(-(max_z - 1.5)))

    # Naive rule-based fault guess
    fault_pred = np.full(len(test_df), "bearing_wear", dtype=object)
    if schema.has("winding_temp_mean") and schema.has("bearing_temp_mean"):
        wt_z = z_list[1] if len(z_list) > 1 else np.zeros(len(test_df))
        bt_z = z_list[0]
        fault_pred = np.where(wt_z > bt_z + 0.5, "winding_overheat", fault_pred)

    out = pd.DataFrame(
        {
            "row_id": test_df[schema.col("row_id")],
            "risk_7d": np.round(np.clip(risk, 0.0, 1.0), 6),
            "fault_type": fault_pred,
        }
    )

    labels_path = data_dir / "test_labels_sandbox.csv"
    if labels_path.exists():
        truth = pd.read_csv(labels_path).merge(out, on="row_id")
        metrics = evaluate_predictions(
            truth["fault_7d"],
            truth["risk_7d"].to_numpy(),
            truth["fault_type"].to_numpy(),
            schema.fault_classes,
            schema.healthy_label,
        )
        print(
            f"[threshold_baseline] AP={metrics['ap']:.5f} | "
            f"macro-F1 (fault_only)={metrics['macro_f1_fault_only']:.5f} | "
            f"macro-F1 (all)={metrics['macro_f1_all_rows']:.5f}"
        )
        return metrics
    return {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data_synth")
    args = parser.parse_args()
    run_threshold_baseline(args.data_dir)
