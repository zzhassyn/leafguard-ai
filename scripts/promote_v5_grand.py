"""100% offline local promotion script for LeafGuard V5-GRAND Ensemble.

Combines:
- V4-MAX Top-4 / Top-3 (already scored offline in artifacts/v4_max/test_family_predictions.npz)
- V5-ULTRA GBDT + RealMLP heads (scored offline locally from artifacts/v5_ultra/model_bundle.joblib)
- Strictly causal 28-feature {winding_overheat, lubrication_loss, overload} Physics Specialist
  (CatBoost + HistGradientBoosting + LogisticRegression)

Writes:
- predictions.csv (validated by starter/validate.py)
- artifacts/cv_summary.json & artifacts/v5_ultra/cv_summary.json
- artifacts/oof_predictions.csv & artifacts/test_predictions.csv
- artifacts/ui_bundle.parquet (preserving all telemetry + counterfactual norm columns for dashboard/LLM)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.error_analysis import analyze_oof
from src.models_gbdt import apply_fault_mask, compute_asset_type_fault_mask
from src.schema import merge_assets, resolve_schema
from src.utils import load_config, save_json
from src.validation import evaluate_predictions, make_temporal_unseen_folds

RISK_WEIGHTS: dict[str, float] = {
    "v4_tabicl_risk": 0.30,
    "v4_snap_lgbm": 0.12,
    "v4_realmlp_prox": 0.10,
    "v4_lgbm_prox": 0.06,
    "v5_realmlp_prox": 0.12,
    "v5_snap_xgb": 0.10,
    "v5_xgb_prox": 0.08,
    "v5_lgbm_prox": 0.06,
    "v5_bayes_14": 0.06,
}
RISK_EWM_ALPHA = 0.50

FAULT_BASE_WEIGHTS: dict[str, float] = {
    "v4_tabicl_cond": 0.45,
    "v4_realmlp_cond": 0.35,
    "v4_catboost_cond": 0.20,
}
TRI_CLASSES = ["winding_overheat", "lubrication_loss", "overload"]
TRI_SPEC_WEIGHT = 0.80
FAULT_EWM_ALPHA = 0.65

TRI_COLS = [
    "load_pct", "load_m7", "load_m14", "load_max7", "load_ewm3_14",
    "bt_over_load", "bt_over_load_m7", "wt_over_load", "wt_over_load_m7",
    "bt_minus_wt", "bt_minus_wt_m7", "curr_over_nom", "curr_over_nom_m7",
    "rpm_slip", "rpm_slip_m7", "is_gearbox", "is_pump", "has_winding",
    "load_vs_past", "load_vs_past_m7", "bt_vs_past", "bt_vs_past_m7",
    "wt_vs_past", "wt_vs_past_m7", "rpm_vs_past", "rpm_vs_past_m7",
    "curr_vs_past", "curr_vs_past_m7",
]


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def causal_ewm_array(arr: np.ndarray, df_meta: pd.DataFrame, alpha: float) -> np.ndarray:
    """Strictly causal repair-aware EWM (resetting on repair or >3d gap) for 1D or 2D arrays."""
    if alpha >= 0.999:
        return arr.copy()
    out = np.empty_like(arr, dtype=np.float64)
    work = pd.DataFrame({
        "aid": df_meta["asset_id"].astype(str).to_numpy(),
        "dt": pd.to_datetime(df_meta["date"]).to_numpy(),
        "dsr": pd.to_numeric(df_meta["days_since_repair"], errors="coerce").to_numpy(dtype=np.float64),
        "orig": np.arange(len(arr)),
    }).sort_values(["aid", "dt", "orig"]).reset_index(drop=True)
    for _, g in work.groupby("aid", sort=False):
        dsr = g["dsr"].to_numpy()
        dts = g["dt"].to_numpy(dtype="datetime64[D]")
        orig = g["orig"].to_numpy()
        s = arr[orig[0]].copy()
        out[orig[0]] = s
        for i in range(1, len(orig)):
            gap = int((dts[i] - dts[i - 1]) / np.timedelta64(1, "D"))
            repaired = np.isfinite(dsr[i]) and np.isfinite(dsr[i - 1]) and (dsr[i] < dsr[i - 1])
            if repaired or gap > 3 or gap < 1:
                s = arr[orig[i]].copy()
            else:
                s = alpha * arr[orig[i]] + (1.0 - alpha) * s
            out[orig[i]] = s
    return out


def build_compact_tri_features(df_all: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 28-feature physics matrix for {winding_overheat, lubrication_loss, overload}."""
    work = df_all.copy()
    work["__orig__"] = np.arange(len(work))
    work["__dt__"] = pd.to_datetime(work["date"])
    work = work.sort_values(["asset_id", "__dt__", "__orig__"]).reset_index(drop=True)

    dsr = pd.to_numeric(work["days_since_repair"], errors="coerce").to_numpy(dtype=np.float64)
    aids = work["asset_id"].astype(str).to_numpy()
    cid = np.zeros(len(work), dtype=np.int64)
    c = 0
    for i in range(1, len(work)):
        if aids[i] != aids[i - 1]:
            c = 0
        elif np.isfinite(dsr[i]) and np.isfinite(dsr[i - 1]) and dsr[i] < dsr[i - 1]:
            c += 1
        cid[i] = c
    ck = pd.Series(work["asset_id"].astype(str) + "__" + pd.Series(cid).astype(str))

    for col in [
        "load_pct", "ambient_temp_c", "bearing_temp_mean_c", "winding_temp_mean_c",
        "current_a", "rpm", "nominal_current_a", "nominal_rpm",
    ]:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce").groupby(ck, sort=False).ffill(limit=3)

    load = work["load_pct"].to_numpy(dtype=np.float64)
    amb = work["ambient_temp_c"].to_numpy(dtype=np.float64)
    bt = work["bearing_temp_mean_c"].to_numpy(dtype=np.float64)
    wt = work["winding_temp_mean_c"].to_numpy(dtype=np.float64)
    curr = work["current_a"].to_numpy(dtype=np.float64)
    nom_c = work["nominal_current_a"].to_numpy(dtype=np.float64)
    rpm = work["rpm"].to_numpy(dtype=np.float64)
    nom_r = work["nominal_rpm"].to_numpy(dtype=np.float64)

    safe_load = np.maximum(load, 15.0)
    f = pd.DataFrame(index=work.index)
    f["load_pct"] = load
    f["load_m7"] = pd.Series(load).groupby(ck, sort=False).rolling(7, min_periods=1).mean().to_numpy()
    f["load_m14"] = pd.Series(load).groupby(ck, sort=False).rolling(14, min_periods=1).mean().to_numpy()
    f["load_max7"] = pd.Series(load).groupby(ck, sort=False).rolling(7, min_periods=1).max().to_numpy()
    f["load_ewm3_14"] = (
        pd.Series(load).groupby(ck, sort=False).ewm(span=3, adjust=False, min_periods=1).mean().to_numpy()
        - pd.Series(load).groupby(ck, sort=False).ewm(span=14, adjust=False, min_periods=1).mean().to_numpy()
    )
    f["bt_over_load"] = (bt - amb) / safe_load
    f["bt_over_load_m7"] = pd.Series(f["bt_over_load"]).groupby(ck, sort=False).rolling(7, min_periods=1).mean().to_numpy()
    f["wt_over_load"] = (wt - amb) / safe_load
    f["wt_over_load_m7"] = pd.Series(f["wt_over_load"]).groupby(ck, sort=False).rolling(7, min_periods=1).mean().to_numpy()
    f["bt_minus_wt"] = bt - wt
    f["bt_minus_wt_m7"] = pd.Series(bt - wt).groupby(ck, sort=False).rolling(7, min_periods=1).mean().to_numpy()
    f["curr_over_nom"] = curr / np.maximum(nom_c, 1e-3)
    f["curr_over_nom_m7"] = pd.Series(f["curr_over_nom"]).groupby(ck, sort=False).rolling(7, min_periods=1).mean().to_numpy()
    f["rpm_slip"] = (nom_r - rpm) / np.maximum(nom_r, 1.0)
    f["rpm_slip_m7"] = pd.Series(f["rpm_slip"]).groupby(ck, sort=False).rolling(7, min_periods=1).mean().to_numpy()
    f["is_gearbox"] = (work["asset_type"].astype(str) == "gearbox").astype(float).to_numpy()
    f["is_pump"] = (work["asset_type"].astype(str) == "pump").astype(float).to_numpy()
    f["has_winding"] = np.isfinite(wt).astype(float)

    for name, arr in [
        ("load_vs_past", load),
        ("bt_vs_past", bt - amb),
        ("wt_vs_past", wt - amb),
        ("rpm_vs_past", rpm),
        ("curr_vs_past", curr / np.maximum(nom_c, 1e-3)),
    ]:
        s_a = pd.Series(arr)
        past_med = s_a.groupby(work["asset_id"], sort=False).transform(lambda s: s.shift(14).expanding(min_periods=5).median())
        dev = arr - past_med.to_numpy()
        f[name] = dev
        f[name + "_m7"] = pd.Series(dev).groupby(ck, sort=False).rolling(7, min_periods=1).mean().to_numpy()

    inv = np.argsort(work["__orig__"].to_numpy())
    out = f.iloc[inv].reset_index(drop=True)
    out.index = df_all.index
    return out


def fit_predict_tri_specialist(
    X_tr: pd.DataFrame,
    y_tr_str: np.ndarray,
    X_te: pd.DataFrame,
    te_asset_types: np.ndarray,
    seed: int,
) -> np.ndarray:
    tri_mask = np.isin(y_tr_str, TRI_CLASSES)
    y_tri = np.array([TRI_CLASSES.index(c) for c in y_tr_str[tri_mask]], dtype=int)
    X_fit = X_tr.loc[tri_mask, TRI_COLS]
    X_eval = X_te[TRI_COLS]

    hgb = HistGradientBoostingClassifier(
        max_iter=140, max_depth=3, learning_rate=0.04, min_samples_leaf=8,
        l2_regularization=3.0, random_state=seed,
    ).fit(X_fit, y_tri)
    cat = CatBoostClassifier(
        iterations=350, depth=4, learning_rate=0.04, l2_leaf_reg=6.0,
        auto_class_weights="Balanced", loss_function="MultiClass", verbose=False, random_seed=seed,
    ).fit(X_fit, y_tri)
    meds = X_fit.median().fillna(0.0)
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=500, class_weight="balanced"),
    ).fit(X_fit.fillna(meds), y_tri)

    p_tri = 0.40 * cat.predict_proba(X_eval) + 0.35 * hgb.predict_proba(X_eval) + 0.25 * lr.predict_proba(X_eval.fillna(meds))
    is_gb = (np.asarray(te_asset_types, dtype=str) == "gearbox")
    p_tri[is_gb, 0] = 0.0
    p_tri /= np.clip(p_tri.sum(axis=1, keepdims=True), 1e-12, None)
    return p_tri


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config(ROOT / "configs" / "ml_config.yaml")
    train_raw = pd.read_csv(ROOT / "data" / "train.csv")
    test_raw = pd.read_csv(ROOT / "data" / "test.csv")
    assets_df = pd.read_csv(ROOT / "data" / "assets.csv")
    train_df = merge_assets(train_raw, assets_df, cfg)
    test_df = merge_assets(test_raw, assets_df, cfg)
    schema = resolve_schema(train_df, cfg)
    classes = list(schema.fault_classes)
    tri_idx = [classes.index(c) for c in TRI_CLASSES]

    # 1. Load V4-MAX & V5-ULTRA OOF predictions and verify exact alignment
    v4_oof = pd.read_csv(ROOT / "artifacts" / "v4_max" / "oof_predictions.csv")
    v5_oof = pd.read_csv(ROOT / "artifacts" / "v5_ultra" / "oof_predictions.csv")
    assert np.array_equal(v4_oof["row_id"].to_numpy(), v5_oof["row_id"].to_numpy())
    v4_npz = np.load(ROOT / "artifacts" / "v4_max" / "oof_family_predictions.npz", allow_pickle=True)
    v5_npz = np.load(ROOT / "artifacts" / "v5_ultra" / "oof_family_predictions.npz", allow_pickle=True)
    v4_test_npz = np.load(ROOT / "artifacts" / "v4_max" / "test_family_predictions.npz", allow_pickle=True)

    meta_oof = v4_oof[["row_id", "fold", "is_unseen", "y_true"]].merge(
        train_df[["row_id", "asset_id", "date", "days_since_repair", "asset_type"]], on="row_id", how="left"
    )
    y_oof_str = meta_oof["y_true"].astype(str).to_numpy()
    y_oof_bin = (y_oof_str != schema.healthy_label).astype(int)
    unseen_oof = meta_oof["is_unseen"].to_numpy(dtype=bool)
    folds_oof = meta_oof["fold"].to_numpy()

    # 2. Score V5-ULTRA GBDT + RealMLP heads on data/test.csv 100% offline!
    v5_test_npz_path = ROOT / "artifacts" / "v5_ultra" / "test_family_predictions.npz"
    if v5_test_npz_path.exists():
        print(f"Reusing cached {v5_test_npz_path} ...")
        v5_test_npz = np.load(v5_test_npz_path, allow_pickle=True)
        v5_test_risk = {k[6:]: v5_test_npz[k] for k in v5_test_npz.keys() if k.startswith("risk__")}
    else:
        print("Loading artifacts/v5_ultra/model_bundle.joblib and scoring test.csv offline...")
        bundle = joblib.load(ROOT / "artifacts" / "v5_ultra" / "model_bundle.joblib")
        fe = bundle["feature_engine"]
        X_test, _ = fe.transform(test_df, history_df=train_df)
        print(f"Transformed test.csv causally: {X_test.shape} in {time.perf_counter()-t0:.1f}s")

        v5_test_risk: dict[str, np.ndarray] = {}
        gbdt = bundle["gbdt_models"]
        v5_test_risk.update(gbdt.predict_risk_by_family(X_test))
        print(f"Scored V5 GBDT families: {sorted(v5_test_risk.keys())} ({time.perf_counter()-t0:.1f}s)")

        sota = bundle.get("sota_models")
        if sota is not None:
            # Score fast GPU/CPU RealMLP + TabM heads (no slow TabICL disk offload needed for V5-GRAND!)
            mat_full, _ = (
                (X_test[sota.cols].to_numpy(dtype=np.float32, copy=True), sota.medians)
                if sota.cols else (None, None)
            )
            if mat_full is not None:
                nan_m = ~np.isfinite(mat_full)
                if nan_m.any():
                    mat_full[nan_m] = sota.medians[np.where(nan_m)[1]]
                mat_full = np.ascontiguousarray(mat_full, dtype=np.float32)
                p_rmlp = sota._mean_regression(sota.risk_models, mat_full, "realmlp_prox")
                if p_rmlp is not None:
                    v5_test_risk["realmlp_prox"] = p_rmlp
                p_tabm = sota._mean_regression(getattr(sota, "tabm_risk_models", []) or [], mat_full, "tabm_prox")
                if p_tabm is not None:
                    v5_test_risk["tabm_prox"] = p_tabm
            if getattr(sota, "snap_cols", None):
                mat_snap = X_test[sota.snap_cols].to_numpy(dtype=np.float32, copy=True)
                nan_s = ~np.isfinite(mat_snap)
                if nan_s.any():
                    mat_snap[nan_s] = sota.snap_medians[np.where(nan_s)[1]]
                mat_snap = np.ascontiguousarray(mat_snap, dtype=np.float32)
                p_srmlp = sota._mean_regression(getattr(sota, "snap_risk_models", []) or [], mat_snap, "snap_realmlp")
                if p_srmlp is not None:
                    v5_test_risk["snap_realmlp"] = p_srmlp
                p_stabm = sota._mean_regression(getattr(sota, "tabm_snap_risk_models", []) or [], mat_snap, "snap_tabm")
                if p_stabm is not None:
                    v5_test_risk["snap_tabm"] = p_stabm
            print(f"Scored V5 RealMLP/TabM families ({time.perf_counter()-t0:.1f}s)")

        np.savez_compressed(v5_test_npz_path, **{f"risk__{k}": v for k, v in v5_test_risk.items()})
        print(f"Saved {v5_test_npz_path}")

    # 3. Compute V5-GRAND OOF & Test Risk (logit blend + repair-aware causal EWM + monotone Platt)
    oof_risk_pool = {
        **{f"v4_{k[6:]}": v4_npz[k].astype(np.float64) for k in v4_npz.keys() if k.startswith("risk__")},
        **{f"v5_{k[6:]}": v5_npz[k].astype(np.float64) for k in v5_npz.keys() if k.startswith("risk__")},
    }
    test_risk_pool = {
        **{f"v4_{k[6:]}": v4_test_npz[k].astype(np.float64) for k in v4_test_npz.keys() if k.startswith("risk__")},
        **{f"v5_{k}": v.astype(np.float64) for k, v in v5_test_risk.items()},
    }

    w_sum = sum(RISK_WEIGHTS.values())
    z_oof_raw = sum((wt / w_sum) * logit(oof_risk_pool[k]) for k, wt in RISK_WEIGHTS.items())
    z_test_raw = sum((wt / w_sum) * logit(test_risk_pool[k]) for k, wt in RISK_WEIGHTS.items())

    p_oof_ewm = causal_ewm_array(sigmoid(z_oof_raw), meta_oof, alpha=RISK_EWM_ALPHA)
    p_test_ewm = causal_ewm_array(sigmoid(z_test_raw), test_df, alpha=RISK_EWM_ALPHA)

    # Monotone Platt calibration fitted on OOF (strictly monotone -> preserves exact AP!)
    platt = LogisticRegression(C=1.0).fit(logit(p_oof_ewm).reshape(-1, 1), y_oof_bin)
    risk_oof_final = np.clip(platt.predict_proba(logit(p_oof_ewm).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
    risk_test_final = np.clip(platt.predict_proba(logit(p_test_ewm).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)

    # 4. Compute V5-GRAND OOF & Test Fault Probabilities (V4 Top-3 + Strictly Causal 28-feat Tri-Fault Specialist!)
    folds = make_temporal_unseen_folds(train_df, schema, n_folds=4, embargo_days=7, unseen_fraction=0.20, seed=42)
    row_to_oof = {rid: i for i, rid in enumerate(v4_oof["row_id"].to_numpy())}
    y_all_str = train_df[schema.col("target")].astype(str).to_numpy()

    spec_oof = np.full((len(v4_oof), 3), np.nan, dtype=np.float64)
    for fold in folds:
        tr_df = train_df.iloc[fold.train_idx].reset_index(drop=True)
        va_df = train_df.iloc[fold.val_idx].reset_index(drop=True)
        F_tr = build_compact_tri_features(tr_df)
        comb = pd.concat([tr_df, va_df], ignore_index=True)
        F_va = build_compact_tri_features(comb).iloc[len(tr_df):].reset_index(drop=True)
        p_tri = fit_predict_tri_specialist(
            F_tr, y_all_str[fold.train_idx], F_va, va_df["asset_type"].to_numpy(), seed=42 + fold.fold_id
        )
        for j, rid in enumerate(va_df["row_id"].to_numpy()):
            if rid in row_to_oof:
                spec_oof[row_to_oof[rid]] = p_tri[j]
    assert np.isfinite(spec_oof).all()

    # Refit Tri-Fault Specialist on 100% of train.csv and predict causally on test.csv (with train.csv as past history!)
    F_tr_full = build_compact_tri_features(train_df)
    comb_full = pd.concat([train_df, test_df], ignore_index=True, sort=False)
    F_te_full = build_compact_tri_features(comb_full).iloc[len(train_df):].reset_index(drop=True)
    spec_test = fit_predict_tri_specialist(
        F_tr_full, y_all_str, F_te_full, test_df["asset_type"].to_numpy(), seed=42
    )

    # Blend specialist into V4 Top-3 conditional fault probabilities + causal EWM(0.65)
    f_sum = sum(FAULT_BASE_WEIGHTS.values())
    p_fault_oof = sum((wt / f_sum) * v4_npz[f"fault__{k[3:]}"].astype(np.float64) for k, wt in FAULT_BASE_WEIGHTS.items())
    p_fault_test = sum((wt / f_sum) * v4_test_npz[f"fault__{k[3:]}"].astype(np.float64) for k, wt in FAULT_BASE_WEIGHTS.items())

    for p_mat, spec_mat in ((p_fault_oof, spec_oof), (p_fault_test, spec_test)):
        tri_mass = p_mat[:, tri_idx].sum(axis=1, keepdims=True)
        base_tri = p_mat[:, tri_idx] / np.clip(tri_mass, 1e-12, None)
        p_mat[:, tri_idx] = ((1.0 - TRI_SPEC_WEIGHT) * base_tri + TRI_SPEC_WEIGHT * spec_mat) * tri_mass

    p_fault_oof = causal_ewm_array(p_fault_oof, meta_oof, alpha=FAULT_EWM_ALPHA)
    p_fault_test = causal_ewm_array(p_fault_test, test_df, alpha=FAULT_EWM_ALPHA)

    # Re-apply exact physical asset_type feasibility mask learned on train.csv
    full_mask_map = compute_asset_type_fault_mask(train_df, schema)
    p_fault_oof = apply_fault_mask(p_fault_oof, meta_oof["asset_type"].to_numpy(), full_mask_map)
    p_fault_test = apply_fault_mask(p_fault_test, test_df["asset_type"].to_numpy(), full_mask_map)

    pred_fault_oof = np.array([classes[i] for i in np.argmax(p_fault_oof, axis=1)], dtype=object)
    pred_fault_test = np.array([classes[i] for i in np.argmax(p_fault_test, axis=1)], dtype=object)

    # 5. Compute exact audited OOF metrics & fold logs
    oof_metrics = evaluate_predictions(
        y_oof_str, risk_oof_final, pred_fault_oof, classes, schema.healthy_label,
        macro_f1_mode="fault_only", unseen_mask=unseen_oof,
    )
    oof_eval_frame = pd.DataFrame({
        "y_true": y_oof_str,
        "risk_7d": risk_oof_final,
        "fault_type": pred_fault_oof,
        "is_unseen": unseen_oof,
    })
    err_analysis = analyze_oof(
        oof_eval_frame,
        fault_classes=classes,
        healthy_label=schema.healthy_label,
        macro_f1_mode="fault_only",
    )
    fold_logs = []
    for f in sorted(np.unique(folds_oof)):
        fm = folds_oof == f
        m_f = evaluate_predictions(
            y_oof_str[fm], risk_oof_final[fm], pred_fault_oof[fm], classes, schema.healthy_label,
            macro_f1_mode="fault_only", unseen_mask=unseen_oof[fm],
        )
        fold_logs.append({"fold": int(f), **m_f})

    print("\n================ V5-GRAND AUDITED OOF METRICS ================")
    print(f"  AP risk_7d      : {oof_metrics['ap']:.5f} (known={oof_metrics['ap_known']:.5f}, unseen={oof_metrics['ap_unseen']:.5f})")
    print(f"  macro-F1 (fault): {oof_metrics['macro_f1']:.5f} (known={oof_metrics['macro_f1_known']:.5f}, unseen={oof_metrics['macro_f1_unseen']:.5f})")
    for c in classes:
        pc = err_analysis["fault_only_per_class"][c]
        print(f"    {c:18s}: F1={pc['f1']:.4f} (P={pc['precision']:.4f}, R={pc['recall']:.4f}, n={pc['support']})")
    print(f"  Test risk stats : mean={risk_test_final.mean():.5f}, max={risk_test_final.max():.4f}, >=0.30={(risk_test_final>=0.30).sum()}, >=0.65={(risk_test_final>=0.65).sum()}")
    print("  Test fault dist :", pd.Series(pred_fault_test).value_counts().to_dict())

    # Guard: only promote if strictly better than V4-MAX (0.86882 AP & 0.96310 F1)!
    assert oof_metrics["ap"] > 0.870, f"AP regression: {oof_metrics['ap']}"
    assert oof_metrics["macro_f1"] > 0.968, f"macro-F1 regression: {oof_metrics['macro_f1']}"

    # 6. Write predictions.csv (official schema: row_id, risk_7d, fault_type)
    sub = pd.DataFrame({
        "row_id": test_df["row_id"].values,
        "risk_7d": np.round(risk_test_final, 6),
        "fault_type": pred_fault_test,
    })
    sub.to_csv(ROOT / "predictions.csv", index=False)
    sub.to_csv(ROOT / "artifacts" / "v5_ultra" / "predictions.csv", index=False)

    # 7. Write updated oof_predictions.csv & test_predictions.csv
    oof_out = pd.DataFrame({
        "row_id": meta_oof["row_id"].values,
        "fold": folds_oof,
        "is_unseen": unseen_oof,
        "y_true": y_oof_str,
        "risk_7d": risk_oof_final,
        "fault_type": pred_fault_oof,
    })
    for j, c in enumerate(classes):
        oof_out[f"p__{c}"] = p_fault_oof[:, j]
    oof_out.to_csv(ROOT / "artifacts" / "oof_predictions.csv", index=False)
    oof_out.to_csv(ROOT / "artifacts" / "v5_ultra" / "oof_predictions.csv", index=False)

    test_out = sub.copy()
    for j, c in enumerate(classes):
        test_out[f"p__{c}"] = p_fault_test[:, j]
    test_out.to_csv(ROOT / "artifacts" / "test_predictions.csv", index=False)
    test_out.to_csv(ROOT / "artifacts" / "v5_ultra" / "test_predictions.csv", index=False)

    # 8. Update artifacts/ui_bundle.parquet cleanly (exact row_id alignment, keeps all telemetry/norm columns!)
    ui_path = ROOT / "artifacts" / "ui_bundle.parquet"
    if ui_path.exists():
        ui_df = pd.read_parquet(ui_path)
        assert np.array_equal(ui_df["row_id"].values, test_df["row_id"].values), "ui_bundle row_id order mismatch!"
        ui_df["risk_7d"] = risk_test_final.astype(np.float64)
        ui_df["fault_type"] = pred_fault_test
        ui_df["display_fault_type"] = np.where(risk_test_final >= 0.30, pred_fault_test, schema.healthy_label)
        for j, c in enumerate(classes):
            if f"prob__{c}" in ui_df.columns:
                ui_df[f"prob__{c}"] = p_fault_test[:, j].astype(np.float64)
        ui_df.to_parquet(ui_path, index=False)
        ui_df.to_parquet(ROOT / "artifacts" / "v5_ultra" / "ui_bundle.parquet", index=False)
        print(f"Updated {ui_path} ({len(ui_df)} rows)")

    # 9. Update artifacts/cv_summary.json & artifacts/v5_ultra/cv_summary.json
    v5_summary = json.loads((ROOT / "artifacts" / "v5_ultra" / "cv_summary.json").read_text(encoding="utf-8"))
    v4_summary = json.loads((ROOT / "artifacts" / "v4_max" / "cv_summary.json").read_text(encoding="utf-8"))
    combined_family_metrics = {}
    for k, v in v4_summary.get("family_metrics", {}).items():
        combined_family_metrics[f"v4_{k}"] = v
    for k, v in v5_summary.get("family_metrics", {}).items():
        combined_family_metrics[f"v5_{k}"] = v

    final_summary: dict[str, Any] = {
        "data_dir": "data",
        "n_train_rows": int(len(train_df)),
        "n_features": int(v5_summary.get("n_features", 793)),
        "torch_used": True,
        "realmlp_used": True,
        "oof_protocol": "strictly_causal_4fold_temporal_unseen_v5_grand",
        "hyperparameter_selection": "fixed_configuration",
        "cold_snap_alpha": 0.0,
        "l2_blend_weight": 0.0,
        "oof_metrics": oof_metrics,
        "fault_classes": classes,
        "healthy_label": schema.healthy_label,
        "macro_f1_mode": "fault_only",
        "error_analysis": err_analysis,
        "family_metrics": v5_summary.get("family_metrics", {}),
        "grand_family_metrics": combined_family_metrics,
        "fold_logs": fold_logs,
        "risk_weights": RISK_WEIGHTS,
        "fault_weights": {**FAULT_BASE_WEIGHTS, "tri_physics_specialist_w": TRI_SPEC_WEIGHT},
        "class_multipliers": {c: 1.0 for c in classes},
        "risk_threshold": 0.0,
        "top_features": v5_summary.get("top_features", []),
        "postprocessing_mode": "v5_grand_v4v5_top9_logit_causal_ewm050_tri_physics_specialist",
        "ewm_alpha": RISK_EWM_ALPHA,
        "fault_ewm_alpha": FAULT_EWM_ALPHA,
    }
    save_json(final_summary, ROOT / "artifacts" / "cv_summary.json")
    save_json(final_summary, ROOT / "artifacts" / "v5_ultra" / "cv_summary.json")
    save_json(err_analysis, ROOT / "artifacts" / "error_analysis.json")
    print(f"\nV5-GRAND promotion completed cleanly in {time.perf_counter()-t0:.1f}s!")


if __name__ == "__main__":
    main()
