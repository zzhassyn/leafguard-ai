"""Bitwise anti-leakage causality test.

Proves Requirement #2 ("Только прошлое"): modifying sensor values on future day t+1
MUST produce bitwise-identical features for every day <= t!
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import CausalFeatureEngine
from src.schema import merge_assets, resolve_schema
from src.synth_data import generate_synthetic_hackathon_data
from src.utils import load_config


def test_strictly_causal_features_no_future_leakage(tmp_path) -> None:
    data_dir = tmp_path / "data"
    starter_dir = tmp_path / "starter"
    generate_synthetic_hackathon_data(
        out_data_dir=data_dir,
        out_starter_dir=starter_dir,
        n_train_assets=12,
        n_unseen_test_assets=4,
        n_train_days=45,
        n_test_days=20,
        seed=7,
    )
    cfg = load_config("configs/ml_config.yaml")
    assets = pd.read_csv(data_dir / "assets.csv")
    train_df = merge_assets(pd.read_csv(data_dir / "train.csv"), assets, cfg)
    test_df = merge_assets(pd.read_csv(data_dir / "test.csv"), assets, cfg)
    schema = resolve_schema(train_df, cfg)

    fe = CausalFeatureEngine(schema=schema, cfg=cfg)
    fe.fit_transform(train_df, seed=7)

    # Original causal test features
    X_orig, _ = fe.transform(test_df, history_df=train_df)

    # Corrupt ALL sensor values strictly AFTER cutoff date t0 in test_df!
    dates = pd.to_datetime(test_df[schema.col("date")])
    t0 = sorted(dates.unique())[10]
    test_corrupted = test_df.copy()
    future_mask = dates > t0
    for col in schema.primary_sensor_cols:
        if col in test_corrupted.columns:
            test_corrupted.loc[future_mask, col] = 99999.0

    X_corrupted, _ = fe.transform(test_corrupted, history_df=train_df)

    past_or_eq_mask = (dates <= t0).to_numpy()
    orig_vals = X_orig.loc[past_or_eq_mask].to_numpy(dtype=np.float64)
    corr_vals = X_corrupted.loc[past_or_eq_mask].to_numpy(dtype=np.float64)

    # NaN positions and finite values must match BIT-FOR-BIT!
    assert np.array_equal(np.isnan(orig_vals), np.isnan(corr_vals)), "NaN pattern changed from future modification!"
    finite = ~np.isnan(orig_vals)
    np.testing.assert_allclose(
        orig_vals[finite],
        corr_vals[finite],
        rtol=0.0,
        atol=0.0,
        err_msg="FUTURE DATA LEAKAGE DETECTED: modifying day > t0 altered features at day <= t0!",
    )


def test_repair_reset_isolates_rolling_windows(tmp_path) -> None:
    data_dir = tmp_path / "data"
    starter_dir = tmp_path / "starter"
    generate_synthetic_hackathon_data(
        out_data_dir=data_dir,
        out_starter_dir=starter_dir,
        n_train_assets=8,
        n_unseen_test_assets=2,
        n_train_days=35,
        n_test_days=15,
        seed=11,
    )
    cfg = load_config("configs/ml_config.yaml")
    assets = pd.read_csv(data_dir / "assets.csv")
    train_df = merge_assets(pd.read_csv(data_dir / "train.csv"), assets, cfg)
    schema = resolve_schema(train_df, cfg)
    fe = CausalFeatureEngine(schema=schema, cfg=cfg)
    X_tr, _ = fe.fit_transform(train_df, seed=11)

    # Wherever days_since_repair == 0 (repair reset), lag delta_1d MUST be NaN (never crosses into pre-repair history!)
    dsr_zero = train_df[schema.col("days_since_repair")] == 0
    delta_cols = [c for c in X_tr.columns if c.endswith("__delta_1d")]
    if dsr_zero.any() and delta_cols:
        assert X_tr.loc[dsr_zero, delta_cols[0]].isna().all()


def test_temporal_nn_sequences_strictly_causal(tmp_path) -> None:
    from src.models_nn import build_causal_sequences, select_sequence_columns

    data_dir = tmp_path / "data"
    starter_dir = tmp_path / "starter"
    generate_synthetic_hackathon_data(
        out_data_dir=data_dir,
        out_starter_dir=starter_dir,
        n_train_assets=10,
        n_unseen_test_assets=2,
        n_train_days=40,
        n_test_days=18,
        seed=13,
    )
    cfg = load_config("configs/ml_config.yaml")
    assets = pd.read_csv(data_dir / "assets.csv")
    train_df = merge_assets(pd.read_csv(data_dir / "train.csv"), assets, cfg)
    test_df = merge_assets(pd.read_csv(data_dir / "test.csv"), assets, cfg)
    schema = resolve_schema(train_df, cfg)

    fe = CausalFeatureEngine(schema=schema, cfg=cfg)
    X_tr, _ = fe.fit_transform(train_df, seed=13)
    X_te, _ = fe.transform(test_df, history_df=train_df)
    seq_cols = select_sequence_columns(X_tr)

    _, mean_, std_ = build_causal_sequences(train_df, X_tr, seq_cols, schema, seq_len=14)
    seq_orig, _, _ = build_causal_sequences(
        test_df, X_te, seq_cols, schema, seq_len=14, history_df=train_df, history_X=X_tr, scaler_mean=mean_, scaler_std=std_
    )

    dates = pd.to_datetime(test_df[schema.col("date")])
    t0 = sorted(dates.unique())[9]
    test_corr = test_df.copy()
    future_mask = dates > t0
    for col in schema.primary_sensor_cols:
        if col in test_corr.columns:
            test_corr.loc[future_mask, col] = -77777.0
    X_te_corr, _ = fe.transform(test_corr, history_df=train_df)
    seq_corr, _, _ = build_causal_sequences(
        test_corr, X_te_corr, seq_cols, schema, seq_len=14, history_df=train_df, history_X=X_tr, scaler_mean=mean_, scaler_std=std_
    )

    past_mask = (dates <= t0).to_numpy()
    np.testing.assert_allclose(seq_orig[past_mask], seq_corr[past_mask], rtol=0.0, atol=0.0)


def test_l2_causal_stacker_features_no_future_leakage() -> None:
    from src.postprocess import build_l2_causal_features

    rng = np.random.default_rng(99)
    dates = pd.date_range("2026-01-01", periods=25, freq="D")
    meta = pd.DataFrame(
        {
            "asset_id": ["A1"] * 25 + ["A2"] * 25,
            "date": list(dates) + list(dates),
            "days_since_repair": list(range(10, 35)) + list(range(5, 15)) + list(range(0, 15)),
        }
    )
    l1_orig = rng.normal(0.0, 1.5, size=len(meta))
    snap_orig = rng.normal(0.0, 1.5, size=len(meta))
    ovr_orig = rng.uniform(0.01, 0.9, size=(len(meta), 7))
    obs = np.concatenate([np.arange(25), np.arange(25)]).astype(np.float32)

    X_orig = build_l2_causal_features(l1_orig, snap_orig, ovr_orig, meta, "asset_id", "date", "days_since_repair", obs)

    # Corrupt everything strictly AFTER day 12!
    t0 = dates[12]
    future = (meta["date"] > t0).to_numpy()
    l1_corr = l1_orig.copy()
    snap_corr = snap_orig.copy()
    ovr_corr = ovr_orig.copy()
    l1_corr[future] = 50.0
    snap_corr[future] = -50.0
    ovr_corr[future] = 0.999

    X_corr = build_l2_causal_features(l1_corr, snap_corr, ovr_corr, meta, "asset_id", "date", "days_since_repair", obs)
    past_eq = (meta["date"] <= t0).to_numpy()
    np.testing.assert_allclose(X_orig[past_eq], X_corr[past_eq], rtol=0.0, atol=0.0)
