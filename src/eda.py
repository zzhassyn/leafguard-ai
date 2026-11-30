"""Comprehensive EDA & starter-data inspector."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.schema import merge_assets, resolve_schema
from src.utils import ensure_dir, load_config, save_json


def run_eda(data_dir: str | Path, cfg_path: str | Path = "configs/ml_config.yaml",
            artifacts_dir: str | Path | None = None) -> dict:
    cfg = load_config(cfg_path)
    data_dir = Path(data_dir)
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    assets_path = data_dir / "assets.csv"
    assets_df = pd.read_csv(assets_path) if assets_path.exists() else None

    train_m = merge_assets(train_df, assets_df, cfg)
    test_m = merge_assets(test_df, assets_df, cfg)
    schema = resolve_schema(train_m, cfg)

    date_col = schema.col("date")
    aid_col = schema.col("asset_id")
    atype_col = schema.col("asset_type")
    target_col = schema.col("target")
    ws_col = schema.col("workshop")

    train_dates = pd.to_datetime(train_m[date_col])
    test_dates = pd.to_datetime(test_m[date_col])

    train_assets = set(train_m[aid_col].unique())
    test_assets = set(test_m[aid_col].unique())
    unseen_assets = test_assets - train_assets

    report = {
        "data_dir": str(data_dir),
        "n_train_rows": int(len(train_m)),
        "n_test_rows": int(len(test_m)),
        "n_assets_catalog": int(len(assets_df)) if assets_df is not None else 0,
        "resolved_schema": schema.to_dict(),
        "train_date_range": [str(train_dates.min().date()), str(train_dates.max().date())],
        "test_date_range": [str(test_dates.min().date()), str(test_dates.max().date())],
        "date_gap_days": int((test_dates.min() - train_dates.max()).days),
        "n_train_assets": len(train_assets),
        "n_test_assets": len(test_assets),
        "n_unseen_test_assets": len(unseen_assets),
        "unseen_test_row_fraction": float(test_m[aid_col].isin(unseen_assets).mean()),
        "fault_rate": float((train_m[target_col] != schema.healthy_label).mean()),
        "fault_counts": train_m[target_col].value_counts().to_dict(),
        "fault_by_asset_type": (
            pd.crosstab(train_m[atype_col], train_m[target_col]).to_dict()
            if atype_col
            else {}
        ),
        "missing_fraction_train": {
            c: round(float(v), 4)
            for c, v in train_m.isna().mean().items()
            if v > 0
        },
        "missing_fraction_test": {
            c: round(float(v), 4)
            for c, v in test_m.isna().mean().items()
            if v > 0
        },
    }

    if ws_col and ws_col in train_m.columns and ws_col in test_m.columns:
        report["train_workshops"] = sorted(train_m[ws_col].dropna().astype(str).unique().tolist())
        report["test_workshops"] = sorted(test_m[ws_col].dropna().astype(str).unique().tolist())
        report["unseen_workshops"] = sorted(set(report["test_workshops"]) - set(report["train_workshops"]))

    out_dir = ensure_dir(artifacts_dir or cfg["paths"]["artifacts_dir"])
    save_json(report, out_dir / "eda_report.json")

    print("=== LEAFGUARD EDA SUMMARY ===")
    print(f"Train: {report['n_train_rows']:,} rows ({report['train_date_range'][0]} .. {report['train_date_range'][1]})")
    print(f"Test:  {report['n_test_rows']:,} rows ({report['test_date_range'][0]} .. {report['test_date_range'][1]}) | gap={report['date_gap_days']}d")
    print(
        f"Unseen test assets: {report['n_unseen_test_assets']}/{report['n_test_assets']} "
        f"({report['unseen_test_row_fraction']*100:.1f}% of test rows)"
    )
    print(f"Fault rate: {report['fault_rate']*100:.2f}%")
    print(f"Extra auto-detected sensors: {schema.extra_numeric_sensors}")
    if atype_col:
        print("\nFault x AssetType:")
        print(pd.crosstab(train_m[atype_col], train_m[target_col]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config", default="configs/ml_config.yaml")
    args = parser.parse_args()
    run_eda(args.data_dir, args.config)
