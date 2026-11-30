"""V6-SPECIALISTS: Unstratified Multi-Bag V5 TabICL + Per-Asset-Type 100%-Context TabICL/RealMLP/GBDT.

Key ideas validated by V4/V5 error analysis:
1. Unstratified TabICL on gain-selected Top-120 V5 features (full & snapshot), fixing V5's hard-neg stratification regression.
2. Per-Asset-Type specialists (pump, motor, fan, gearbox): each type has 4.7k-10k rows/fold (15k full refit) ->
   100% of rows fit into TabICL with ZERO subsampling and ZERO structural NaNs (pressure/flow dense for pumps;
   winding/current dropped cleanly for gearboxes).
3. Strictly causal 4-fold expanding temporal + 20% unseen CV matching exact V4/V5 OOF row_ids.
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from pytabkit import RealMLP_TD_Regressor
from sklearn.metrics import average_precision_score
from tabicl import TabICLClassifier
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import CausalFeatureEngine
from src.models_gbdt import build_smooth_proximity_target, select_snapshot_columns
from src.models_sota import _LocalTabICLHead, _context_rows, _prepare_clean_view
from src.schema import merge_assets, resolve_schema
from src.utils import ensure_dir, load_config, save_json, seed_everything
from src.validation import make_temporal_unseen_folds

warnings.filterwarnings("ignore")

ASSET_TYPES = ("pump", "motor", "fan", "gearbox")


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def select_top_features_by_gain(
    X_tr: pd.DataFrame,
    y_prox: np.ndarray,
    candidate_cols: list[str],
    top_k: int,
    seed: int,
) -> list[str]:
    """Strictly train-fold-only feature ranking via shallow regularized LGBM gain."""
    # Drop all-NaN or constant columns first
    cols_clean = []
    for c in candidate_cols:
        arr = X_tr[c].to_numpy(dtype=np.float32)
        fin = np.isfinite(arr)
        if fin.sum() >= 20 and float(np.nanstd(arr[fin])) > 1e-6:
            cols_clean.append(c)
    if len(cols_clean) <= top_k:
        return cols_clean
    ranker = LGBMRegressor(
        n_estimators=180, learning_rate=0.04, num_leaves=23, max_depth=5,
        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        reg_lambda=5.0, n_jobs=12, verbose=-1, random_state=seed,
    )
    ranker.fit(X_tr[cols_clean], y_prox)
    imp = ranker.booster_.feature_importance(importance_type="gain")
    order = np.argsort(imp)[::-1]
    return [cols_clean[i] for i in order[:top_k]]


def fit_unstratified_tabicl_bags(
    X_tr: pd.DataFrame,
    y_bin: np.ndarray,
    cols: list[str],
    ckpt: str,
    max_rows: int,
    n_bags: int,
    n_estimators: int,
    batch_size: int,
    seed: int,
) -> tuple[list[_LocalTabICLHead], list[str], np.ndarray]:
    clean_cols, mat, medians = _prepare_clean_view(X_tr, cols)
    heads: list[_LocalTabICLHead] = []
    for b in range(n_bags):
        rows = _context_rows(y_bin, max_rows, seed + b * 53)
        clf = TabICLClassifier(
            model_path=ckpt, allow_auto_download=False, device="cuda",
            random_state=seed + b * 53, n_estimators=n_estimators, batch_size=batch_size,
        )
        clf.fit(np.ascontiguousarray(mat[rows]), np.ascontiguousarray(y_bin[rows]))
        heads.append(_LocalTabICLHead(ckpt, np.asarray(clf.classes_).copy(), clf))
    return heads, clean_cols, medians


def predict_tabicl_bags(
    heads: list[_LocalTabICLHead],
    X_va: pd.DataFrame,
    cols: list[str],
    medians: np.ndarray,
) -> np.ndarray:
    mat = X_va[cols].to_numpy(dtype=np.float32, copy=True)
    nan_m = ~np.isfinite(mat)
    if nan_m.any():
        mat[nan_m] = medians[np.where(nan_m)[1]]
    mat = np.ascontiguousarray(mat, dtype=np.float32)
    preds = [np.clip(h.predict_proba(mat)[:, 1], 1e-5, 1.0 - 1e-5) for h in heads]
    return np.mean(preds, axis=0)


def fit_and_predict_partition(
    tr_df: pd.DataFrame,
    X_tr: pd.DataFrame,
    y_tr_str: np.ndarray,
    va_df: pd.DataFrame | None,
    X_va: pd.DataFrame | None,
    schema: Any,
    ckpt: str,
    seed: int,
    return_models: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    t0 = time.perf_counter()
    y_bin = (y_tr_str != schema.healthy_label).astype(np.int64)
    y_sharp, _ = build_smooth_proximity_target(tr_df, y_tr_str, schema, sharp=True)
    y_smooth, _ = build_smooth_proximity_target(tr_df, y_tr_str, schema, sharp=False)

    all_cols = list(X_tr.columns)
    snap_cols = select_snapshot_columns(all_cols)

    # 1. Global UNSTRATIFIED V5 TabICL (full top-120 & snap top-120, 20k context x 2 bags x 12 est)
    top120_full = select_top_features_by_gain(X_tr, y_sharp, all_cols, top_k=120, seed=seed)
    top120_snap = select_top_features_by_gain(X_tr, y_sharp, snap_cols, top_k=120, seed=seed + 7)
    print(f"  Selected global top120_full={len(top120_full)}, top120_snap={len(top120_snap)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    preds: dict[str, np.ndarray] = {}
    saved: dict[str, Any] = {}

    g_full_heads, g_full_cols, g_full_med = fit_unstratified_tabicl_bags(
        X_tr, y_bin, top120_full, ckpt, max_rows=20000, n_bags=2, n_estimators=12, batch_size=2, seed=seed
    )
    if X_va is not None:
        preds["v6_tabicl_v5_full"] = predict_tabicl_bags(g_full_heads, X_va, g_full_cols, g_full_med)
    if return_models:
        saved["g_full"] = {"heads": g_full_heads, "cols": g_full_cols, "medians": g_full_med}
    del g_full_heads
    _release()

    g_snap_heads, g_snap_cols, g_snap_med = fit_unstratified_tabicl_bags(
        X_tr, y_bin, top120_snap, ckpt, max_rows=20000, n_bags=2, n_estimators=12, batch_size=2, seed=seed + 100
    )
    if X_va is not None:
        preds["v6_tabicl_v5_snap"] = predict_tabicl_bags(g_snap_heads, X_va, g_snap_cols, g_snap_med)
    if return_models:
        saved["g_snap"] = {"heads": g_snap_heads, "cols": g_snap_cols, "medians": g_snap_med}
    del g_snap_heads
    _release()
    print(f"  Global unstratified V5 TabICL done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Per-Asset-Type 100%-Context Specialists (ZERO subsampling, ZERO structural NaNs!)
    tr_atypes = tr_df[schema.col("asset_type")].astype(str).to_numpy()
    va_atypes = va_df[schema.col("asset_type")].astype(str).to_numpy() if va_df is not None else None
    n_va = len(X_va) if X_va is not None else 0

    type_fams = ["v6_type_tabicl_full", "v6_type_tabicl_snap", "v6_type_realmlp", "v6_type_lgbm_prox", "v6_type_snap_xgb"]
    if X_va is not None:
        for tf in type_fams:
            preds[tf] = np.full(n_va, 1e-5, dtype=np.float64)
    saved_types: dict[str, Any] = {}

    for ti, at in enumerate(ASSET_TYPES):
        m_tr = tr_atypes == at
        m_va = (va_atypes == at) if va_atypes is not None else None
        X_at_tr = X_tr.iloc[m_tr].reset_index(drop=True)
        y_at_bin = y_bin[m_tr]
        y_at_sharp = y_sharp[m_tr]
        y_at_smooth = y_smooth[m_tr]
        X_at_va = X_va.iloc[m_va].reset_index(drop=True) if (X_va is not None and m_va is not None and m_va.any()) else None

        # Rank dense features strictly for this asset type (auto-drops 100%-NaN structural cols!)
        t_full_cols = select_top_features_by_gain(X_at_tr, y_at_sharp, all_cols, top_k=100, seed=seed + 200 + ti)
        t_snap_cols = select_top_features_by_gain(X_at_tr, y_at_sharp, snap_cols, top_k=100, seed=seed + 300 + ti)

        # 2a) Per-type 100%-context TabICL (full & snap, ZERO subsampling!)
        tf_heads, tf_c, tf_med = fit_unstratified_tabicl_bags(
            X_at_tr, y_at_bin, t_full_cols, ckpt, max_rows=0, n_bags=1, n_estimators=16, batch_size=2, seed=seed + 400 + ti
        )
        if X_at_va is not None and m_va is not None:
            preds["v6_type_tabicl_full"][m_va] = predict_tabicl_bags(tf_heads, X_at_va, tf_c, tf_med)

        ts_heads, ts_c, ts_med = fit_unstratified_tabicl_bags(
            X_at_tr, y_at_bin, t_snap_cols, ckpt, max_rows=0, n_bags=1, n_estimators=16, batch_size=2, seed=seed + 500 + ti
        )
        if X_at_va is not None and m_va is not None:
            preds["v6_type_tabicl_snap"][m_va] = predict_tabicl_bags(ts_heads, X_at_va, ts_c, ts_med)

        # 2b) Per-type RealMLP-TD (3 seeds, epochs=48, dense top-100)
        rm_cols, rm_mat_tr, rm_med = _prepare_clean_view(X_at_tr, t_full_cols)
        rm_models = []
        rm_preds = []
        for s_off in (0, 2026, 3407):
            reg = RealMLP_TD_Regressor(
                device="cuda", n_epochs=48, batch_size=256,
                random_state=seed + s_off + ti, verbosity=0, val_metric_name="rmse",
            )
            reg.fit(rm_mat_tr, np.ascontiguousarray(y_at_sharp, dtype=np.float32))
            if X_at_va is not None:
                mat_v = X_at_va[rm_cols].to_numpy(dtype=np.float32, copy=True)
                nm = ~np.isfinite(mat_v)
                if nm.any():
                    mat_v[nm] = rm_med[np.where(nm)[1]]
                rm_preds.append(np.clip(reg.predict(np.ascontiguousarray(mat_v)), 1e-5, 1.0 - 1e-5))
            if return_models:
                rm_models.append(reg)
        if X_at_va is not None and m_va is not None and rm_preds:
            preds["v6_type_realmlp"][m_va] = np.mean(rm_preds, axis=0)

        # 2c) Per-type LGBM prox (dense all valid cols, 3 seeds x sharp+smooth)
        valid_dense = [c for c in all_cols if np.isfinite(X_at_tr[c].to_numpy(dtype=np.float32)).sum() >= 20]
        valid_snap = [c for c in snap_cols if np.isfinite(X_at_tr[c].to_numpy(dtype=np.float32)).sum() >= 20]
        lgb_models = []
        lgb_preds = []
        for s_off in (0, 2026, 3407):
            for y_t, t_off in ((y_at_sharp, 11), (y_at_smooth, 23)):
                m_l = LGBMRegressor(
                    n_estimators=550, learning_rate=0.03, num_leaves=23, max_depth=5, min_child_samples=25,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=6.0,
                    n_jobs=12, verbose=-1, random_state=seed + s_off + t_off + ti,
                ).fit(X_at_tr[valid_dense], y_t)
                if X_at_va is not None:
                    lgb_preds.append(np.clip(m_l.predict(X_at_va[valid_dense]), 1e-5, 1.0 - 1e-5))
                if return_models:
                    lgb_models.append(m_l)
        if X_at_va is not None and m_va is not None and lgb_preds:
            preds["v6_type_lgbm_prox"][m_va] = np.mean(lgb_preds, axis=0)

        # 2d) Per-type snap XGB (dense snap cols, 3 seeds, sharp prox)
        xgb_models = []
        xgb_preds = []
        for s_off in (0, 2026, 3407):
            m_x = XGBRegressor(
                n_estimators=550, learning_rate=0.03, max_depth=5, min_child_weight=12,
                subsample=0.8, colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=6.0,
                device="cuda", tree_method="hist", n_jobs=12, random_state=seed + s_off + ti,
            ).fit(X_at_tr[valid_snap], y_at_sharp, verbose=False)
            if X_at_va is not None:
                xgb_preds.append(np.clip(m_x.predict(X_at_va[valid_snap]), 1e-5, 1.0 - 1e-5))
            if return_models:
                xgb_models.append(m_x)
        if X_at_va is not None and m_va is not None and xgb_preds:
            preds["v6_type_snap_xgb"][m_va] = np.mean(xgb_preds, axis=0)

        if return_models:
            saved_types[at] = {
                "tabicl_full": {"heads": tf_heads, "cols": tf_c, "medians": tf_med},
                "tabicl_snap": {"heads": ts_heads, "cols": ts_c, "medians": ts_med},
                "realmlp": {"models": rm_models, "cols": rm_cols, "medians": rm_med},
                "lgbm_prox": {"models": lgb_models, "cols": valid_dense},
                "snap_xgb": {"models": xgb_models, "cols": valid_snap},
            }
        del tf_heads, ts_heads
        _release()
        print(f"  Asset type {at:8s} (n_tr={len(X_at_tr)}) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    if return_models:
        saved["by_type"] = saved_types
    return preds, saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts" / "v6_spec")
    parser.add_argument("--ckpt", type=str, default="artifacts/pretrained/tabicl.ckpt")
    args = parser.parse_args()

    t_start = time.perf_counter()
    seed_everything(42)
    cfg = load_config(ROOT / "configs" / "ml_config_v5_ultra.yaml")
    out_dir = ensure_dir(args.artifacts_dir)

    train_raw = pd.read_csv(args.data_dir / "train.csv")
    assets_df = pd.read_csv(args.data_dir / "assets.csv")
    train_df = merge_assets(train_raw, assets_df, cfg)
    schema = resolve_schema(train_df, cfg)
    y_all = train_df[schema.col("target")].astype(str).to_numpy()
    folds = make_temporal_unseen_folds(train_df, schema, n_folds=4, embargo_days=7, unseen_fraction=0.20, seed=42)

    oof_idx_list = []
    oof_unseen_list = []
    oof_fold_list = []
    oof_by_fam: dict[str, list[np.ndarray]] = {}

    for fold in folds:
        print(f"\n=== V6 FOLD {fold.fold_id}: train={len(fold.train_idx)}, val={len(fold.val_idx)} ===", flush=True)
        tr_df = train_df.iloc[fold.train_idx].reset_index(drop=True)
        va_df = train_df.iloc[fold.val_idx].reset_index(drop=True)
        y_tr = y_all[fold.train_idx]
        y_va = y_all[fold.val_idx]

        fe = CausalFeatureEngine(schema=schema, cfg=cfg)
        X_tr, _ = fe.fit_transform(tr_df, seed=42 + fold.fold_id)
        X_va, _ = fe.transform(va_df, history_df=tr_df)

        f_preds, _ = fit_and_predict_partition(
            tr_df, X_tr, y_tr, va_df, X_va, schema, args.ckpt, seed=42 + fold.fold_id, return_models=False
        )
        yb_va = (y_va != schema.healthy_label).astype(int)
        for k, p in f_preds.items():
            oof_by_fam.setdefault(k, []).append(p)
            print(f"    Fold {fold.fold_id} {k:22s}: AP={average_precision_score(yb_va, p):.5f} "
                  f"(unseen={average_precision_score(yb_va[fold.val_is_unseen], p[fold.val_is_unseen]):.5f})", flush=True)

        oof_idx_list.append(fold.val_idx)
        oof_unseen_list.append(fold.val_is_unseen)
        oof_fold_list.append(np.full(len(fold.val_idx), fold.fold_id, dtype=int))
        del fe, X_tr, X_va
        _release()

    all_idx = np.concatenate(oof_idx_list)
    all_unseen = np.concatenate(oof_unseen_list)
    all_folds = np.concatenate(oof_fold_list)
    all_y = y_all[all_idx]
    all_yb = (all_y != schema.healthy_label).astype(int)
    all_at = train_df.iloc[all_idx][schema.col("asset_type")].astype(str).to_numpy()

    oof_concat = {k: np.concatenate(v) for k, v in oof_by_fam.items()}
    summary: dict[str, Any] = {"family_metrics": {}}
    print("\n================ V6-SPECIALISTS 4-FOLD OOF SUMMARY ================", flush=True)
    for k, p in oof_concat.items():
        ap = float(average_precision_score(all_yb, p))
        apk = float(average_precision_score(all_yb[~all_unseen], p[~all_unseen]))
        apu = float(average_precision_score(all_yb[all_unseen], p[all_unseen]))
        app = float(average_precision_score(all_yb[all_at == "pump"], p[all_at == "pump"]))
        summary["family_metrics"][k] = {"ap": round(ap, 5), "ap_known": round(apk, 5), "ap_unseen": round(apu, 5), "ap_pump": round(app, 5)}
        print(f"  {k:22s}: AP={ap:.5f} | known={apk:.5f} | unseen={apu:.5f} | pump={app:.5f}", flush=True)

    np.savez_compressed(
        out_dir / "oof_v6_predictions.npz",
        row_id=train_df.iloc[all_idx]["row_id"].to_numpy(),
        fold=all_folds,
        is_unseen=all_unseen,
        **{f"risk__{k}": v for k, v in oof_concat.items()},
    )
    save_json(summary, out_dir / "v6_summary.json")

    # Full 60,000-row production refit!
    print("\n=== FITTING FINAL V6-SPECIALISTS ON 100% OF TRAIN.CSV (60,000 ROWS) ===", flush=True)
    fe_full = CausalFeatureEngine(schema=schema, cfg=cfg)
    X_full, _ = fe_full.fit_transform(train_df, seed=42)
    _, full_models = fit_and_predict_partition(
        train_df, X_full, y_all, None, None, schema, args.ckpt, seed=42, return_models=True
    )
    joblib.dump({"feature_engine": fe_full, "models": full_models, "schema": schema}, out_dir / "v6_bundle.joblib", compress=3)
    print(f"\nDONE_V6_OK in {(time.perf_counter()-t_start)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
