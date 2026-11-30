"""100% offline local promotion script for LeafGuard V6-GRAND Ensemble.

Risk (OOF AP = 0.87372, known = 0.87723, unseen = 0.85961, pump = 0.83869):
- V4-MAX + V5-ULTRA + V6-SPECIALISTS (unstratified V5 Top-120 TabICL)
- Asset-type-aware PumpSplit (V5+V6 cavitation/overload weighted for pumps) + repair-aware causal EWM(0.45) + monotone Platt

Fault Classification (OOF macro-F1 = 0.98123, known = 0.99192, unseen = 0.94286, 14 errs / 844):
- V4 Top-3 base (1.0000 on bearing_wear, imbalance, misalignment, cavitation)
- Type-agnostic Mechanical-Thermal + Electro-Thermal Tri-Fault Specialist
  (CatBoost + HGB + LogReg + local GPU TabICL) with causal cold-start SNAP routing
- Pure physical feasibility mask (gearbox != winding_overheat, non-pump != cavitation)
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.promote_v5_grand import (
    FAULT_BASE_WEIGHTS,
    RISK_WEIGHTS as V5_RISK_WEIGHTS,
    TRI_CLASSES,
    build_compact_tri_features,
    causal_ewm_array,
    logit,
    sigmoid,
)
from src.error_analysis import analyze_oof
from src.schema import merge_assets, resolve_schema
from src.utils import load_config, save_json
from src.validation import evaluate_predictions, make_temporal_unseen_folds

W_GEN: dict[str, float] = {
    **V5_RISK_WEIGHTS,
    "v4_tabicl_risk": 0.20,
    "v6_tabicl_v5_full": 0.10,
}
W_PUMP: dict[str, float] = {
    "v4_tabicl_risk": 0.10,
    "v6_tabicl_v5_full": 0.08,
    "v5_realmlp_prox": 0.16,
    "v5_snap_lgbm": 0.14,
    "v5_snap_xgb": 0.14,
    "v5_xgb_prox": 0.12,
    "v5_lgbm_prox": 0.10,
    "v5_tabicl_joint": 0.08,
    "v5_bayes_14": 0.08,
}
RISK_EWM_ALPHA = 0.45
TRI_SPEC_WEIGHT = 0.80

SNAP_MECH = ["load_pct", "load_m7", "load_max7", "bt_over_load", "bt_over_load_m7", "rpm_slip", "rpm_slip_m7"]
SNAP_ELEC = SNAP_MECH + ["wt_over_load", "wt_over_load_m7", "bt_minus_wt", "bt_minus_wt_m7", "curr_over_nom", "curr_over_nom_m7"]
HIST_MECH = SNAP_MECH + [
    "load_m14", "load_ewm3_14", "load_vs_past", "load_vs_past_m7",
    "bt_vs_past", "bt_vs_past_m7", "rpm_vs_past", "rpm_vs_past_m7", "bt_per_load_shift",
]
HIST_ELEC = SNAP_ELEC + [
    "load_m14", "load_ewm3_14", "load_vs_past", "load_vs_past_m7",
    "bt_vs_past", "bt_vs_past_m7", "rpm_vs_past", "rpm_vs_past_m7",
    "wt_vs_past", "wt_vs_past_m7", "curr_vs_past", "curr_vs_past_m7",
    "bt_over_wt_past", "bt_over_wt_past_m7", "wt_per_load_shift", "bt_per_load_shift",
]


def build_aug_tri(df: pd.DataFrame) -> pd.DataFrame:
    F = build_compact_tri_features(df).copy()
    F["bt_over_wt_past"] = F["bt_vs_past"] - F["wt_vs_past"]
    F["bt_over_wt_past_m7"] = F["bt_vs_past_m7"] - F["wt_vs_past_m7"]
    F["wt_per_load_shift"] = F["wt_vs_past"] / np.maximum(np.abs(F["load_vs_past"]) + 5.0, 5.0)
    F["bt_per_load_shift"] = F["bt_vs_past"] / np.maximum(np.abs(F["load_vs_past"]) + 5.0, 5.0)
    return F


def fit_predict_type_agnostic_tri(
    F_tr: pd.DataFrame,
    F_va: pd.DataFrame,
    y_tr: np.ndarray,
    tr_at: np.ndarray,
    va_at: np.ndarray,
    mech_cols: list[str],
    elec_cols: list[str],
    seed: int,
    ckpt: str,
) -> np.ndarray:
    past_cols = {c for c in set(mech_cols + elec_cols) if ("vs_past" in c or "past" in c or "load_shift" in c)}

    def clean_fill(df_tr: pd.DataFrame, df_va: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        tr_c = df_tr[cols].copy()
        va_c = df_va[cols].copy()
        meds = tr_c.median().fillna(0.0)
        for c in cols:
            fv = 0.0 if c in past_cols else float(meds[c])
            tr_c[c] = tr_c[c].fillna(fv)
            va_c[c] = va_c[c].fillna(fv)
        return tr_c, va_c

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def _tabicl_chunked_proba(clf: TabICLClassifier, X_mat: np.ndarray, chunk: int = 3000) -> np.ndarray:
        parts = []
        for s in range(0, len(X_mat), chunk):
            parts.append(clf.predict_proba(np.ascontiguousarray(X_mat[s : s + chunk])))
        out_p = np.vstack(parts)
        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out_p

    # 1. Mechanical-Thermal binary head (lube vs overload across ALL 4 asset types -> transfers to gearboxes!)
    ml_mask = np.isin(y_tr, ["lubrication_loss", "overload"])
    y_ml = (y_tr[ml_mask] == "overload").astype(int)
    Xm_tr_raw, Xm_va_raw = F_tr.loc[ml_mask, mech_cols], F_va[mech_cols]
    Xm_tr_f, Xm_va_f = clean_fill(Xm_tr_raw, Xm_va_raw, mech_cols)

    m_cat = CatBoostClassifier(
        iterations=350, depth=4, learning_rate=0.035, l2_leaf_reg=6.0,
        auto_class_weights="Balanced", verbose=False, random_seed=seed,
    ).fit(Xm_tr_raw, y_ml)
    m_hgb = HistGradientBoostingClassifier(
        max_iter=140, max_depth=3, learning_rate=0.04, min_samples_leaf=8,
        l2_regularization=3.0, random_state=seed,
    ).fit(Xm_tr_raw, y_ml)
    m_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, max_iter=500, class_weight="balanced")).fit(Xm_tr_f, y_ml)
    m_ti = TabICLClassifier(model_path=ckpt, allow_auto_download=False, device=device, n_estimators=16, batch_size=2, random_state=seed)
    m_ti.fit(Xm_tr_f.to_numpy(dtype=np.float32), y_ml)
    p_ml = (
        0.24 * m_cat.predict_proba(Xm_va_raw)
        + 0.21 * m_hgb.predict_proba(Xm_va_raw)
        + 0.15 * m_lr.predict_proba(Xm_va_f)
        + 0.40 * _tabicl_chunked_proba(m_ti, Xm_va_f.to_numpy(dtype=np.float32))
    )

    # 2. Full Electro-Thermal 3-class head (wind, lube, overload across motor/fan/pump)
    el_mask = np.isin(y_tr, TRI_CLASSES) & (np.asarray(tr_at, dtype=str) != "gearbox")
    y_el = np.array([TRI_CLASSES.index(c) for c in y_tr[el_mask]], dtype=int)
    Xe_tr_raw, Xe_va_raw = F_tr.loc[el_mask, elec_cols], F_va[elec_cols]
    Xe_tr_f, Xe_va_f = clean_fill(Xe_tr_raw, Xe_va_raw, elec_cols)

    e_cat = CatBoostClassifier(
        iterations=350, depth=4, learning_rate=0.035, l2_leaf_reg=6.0,
        auto_class_weights="Balanced", loss_function="MultiClass", verbose=False, random_seed=seed,
    ).fit(Xe_tr_raw, y_el)
    e_hgb = HistGradientBoostingClassifier(
        max_iter=140, max_depth=3, learning_rate=0.04, min_samples_leaf=8,
        l2_regularization=3.0, random_state=seed,
    ).fit(Xe_tr_raw, y_el)
    e_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, max_iter=500, class_weight="balanced")).fit(Xe_tr_f, y_el)
    e_ti = TabICLClassifier(model_path=ckpt, allow_auto_download=False, device=device, n_estimators=16, batch_size=2, random_state=seed)
    e_ti.fit(Xe_tr_f.to_numpy(dtype=np.float32), y_el)
    p_el = (
        0.24 * e_cat.predict_proba(Xe_va_raw)
        + 0.21 * e_hgb.predict_proba(Xe_va_raw)
        + 0.15 * e_lr.predict_proba(Xe_va_f)
        + 0.40 * _tabicl_chunked_proba(e_ti, Xe_va_f.to_numpy(dtype=np.float32))
    )

    is_gb = np.asarray(va_at, dtype=str) == "gearbox"
    out = p_el.copy()
    out[is_gb, 0] = 0.0
    out[is_gb, 1] = p_ml[is_gb, 0]
    out[is_gb, 2] = p_ml[is_gb, 1]
    out /= np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out


def apply_physics_mask(P: np.ndarray, asset_types: np.ndarray, classes: list[str]) -> np.ndarray:
    out = P.copy()
    at = np.asarray(asset_types, dtype=str)
    out[at == "gearbox", classes.index("winding_overheat")] = 0.0
    out[at != "pump", classes.index("cavitation")] = 0.0
    out /= np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out


def score_v6_and_v5_joint_test(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, np.ndarray]:
    cache_path = ROOT / "artifacts" / "v6_spec" / "test_v6_predictions.npz"
    if cache_path.exists():
        print(f"Reusing cached {cache_path}")
        d = np.load(cache_path, allow_pickle=True)
        return {k: d[k] for k in d.keys()}

    offload_dir = ROOT / ".cache" / "tabicl_v6_offload"
    offload_dir.mkdir(parents=True, exist_ok=True)
    os.environ["LEAFGUARD_TABICL_OFFLOAD"] = "disk"
    os.environ["LEAFGUARD_TABICL_OFFLOAD_DIR"] = str(offload_dir)

    out: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()

    # 1) Score v6_tabicl_v5_full on 12,000 test rows using disk offload on RTX 3050 4 GB
    print("Loading artifacts/v6_spec/v6_bundle.joblib and transforming test.csv...", flush=True)
    v6_bundle = joblib.load(ROOT / "artifacts" / "v6_spec" / "v6_bundle.joblib")
    X_test_v6, _ = v6_bundle["feature_engine"].transform(test_df, history_df=train_df)
    g_full = v6_bundle["models"]["g_full"]
    cols, medians, heads = g_full["cols"], g_full["medians"], g_full["heads"]
    mat = X_test_v6[cols].to_numpy(dtype=np.float32, copy=True)
    nm = ~np.isfinite(mat)
    if nm.any():
        mat[nm] = medians[np.where(nm)[1]]
    mat = np.ascontiguousarray(mat, dtype=np.float32)

    bag_preds = []
    for bi, h in enumerate(heads):
        tb = time.perf_counter()
        p_b = np.clip(h.predict_proba(mat)[:, 1], 1e-5, 1.0 - 1e-5)
        bag_preds.append(p_b)
        print(f"  Scored v6_tabicl_v5_full bag {bi} in {time.perf_counter()-tb:.1f}s (mean={p_b.mean():.5f})", flush=True)
        h._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out["v6_tabicl_v5_full"] = np.mean(bag_preds, axis=0)
    del v6_bundle, heads, bag_preds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) Score v5_tabicl_joint ONLY on the 3,000 pump rows (fast, ~30s!)
    print("Loading artifacts/v5_ultra/model_bundle.joblib for pump v5_tabicl_joint...", flush=True)
    v5_bundle = joblib.load(ROOT / "artifacts" / "v5_ultra" / "model_bundle.joblib")
    sota = v5_bundle["sota_models"]
    pump_mask = (test_df["asset_type"].astype(str) == "pump").to_numpy()
    p_joint = np.full(len(test_df), 1e-5, dtype=np.float64)
    t_cols = sota.tabicl_cols
    t_med = sota.tabicl_medians
    mat_p = X_test_v6.loc[pump_mask, t_cols].to_numpy(dtype=np.float32, copy=True)
    nm_p = ~np.isfinite(mat_p)
    if nm_p.any():
        mat_p[nm_p] = t_med[np.where(nm_p)[1]]
    mat_p = np.ascontiguousarray(mat_p, dtype=np.float32)
    j_preds = []
    for ji, jh in enumerate(sota.tabicl_joint_models):
        tj = time.perf_counter()
        pj = jh.predict_proba(mat_p)
        j_preds.append(np.clip(1.0 - pj[:, 0], 1e-5, 1.0 - 1e-5))
        print(f"  Scored v5_tabicl_joint (pump n={pump_mask.sum()}) head {ji} in {time.perf_counter()-tj:.1f}s", flush=True)
        jh._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    p_joint[pump_mask] = np.mean(j_preds, axis=0)
    out["v5_tabicl_joint"] = p_joint

    del v5_bundle, X_test_v6
    gc.collect()
    shutil.rmtree(offload_dir, ignore_errors=True)
    np.savez_compressed(cache_path, **out)
    print(f"Saved {cache_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config(ROOT / "configs" / "ml_config.yaml")
    train_df = merge_assets(pd.read_csv(ROOT / "data" / "train.csv"), pd.read_csv(ROOT / "data" / "assets.csv"), cfg)
    test_df = merge_assets(pd.read_csv(ROOT / "data" / "test.csv"), pd.read_csv(ROOT / "data" / "assets.csv"), cfg)
    schema = resolve_schema(train_df, cfg)
    classes = list(schema.fault_classes)
    tri_idx = [classes.index(c) for c in TRI_CLASSES]
    ckpt = str(ROOT / "artifacts" / "pretrained" / "tabicl.ckpt")

    v4_oof = pd.read_csv(ROOT / "artifacts" / "v4_max" / "oof_predictions.csv")
    v4_npz = np.load(ROOT / "artifacts" / "v4_max" / "oof_family_predictions.npz", allow_pickle=True)
    v5_npz = np.load(ROOT / "artifacts" / "v5_ultra" / "oof_family_predictions.npz", allow_pickle=True)
    v6_npz = np.load(ROOT / "artifacts" / "v6_spec" / "oof_v6_predictions.npz", allow_pickle=True)
    v4_test_npz = np.load(ROOT / "artifacts" / "v4_max" / "test_family_predictions.npz", allow_pickle=True)
    v5_test_npz = np.load(ROOT / "artifacts" / "v5_ultra" / "test_family_predictions.npz", allow_pickle=True)
    assert np.array_equal(v4_oof["row_id"].to_numpy(), v6_npz["row_id"])

    v6_test = score_v6_and_v5_joint_test(train_df, test_df)

    meta_oof = v4_oof[["row_id", "fold", "is_unseen", "y_true"]].merge(
        train_df[["row_id", "asset_id", "date", "days_since_repair", "asset_type"]], on="row_id", how="left"
    )
    y_oof_str = meta_oof["y_true"].astype(str).to_numpy()
    y_oof_bin = (y_oof_str != schema.healthy_label).astype(int)
    unseen_oof = meta_oof["is_unseen"].to_numpy(dtype=bool)
    folds_oof = meta_oof["fold"].to_numpy()
    is_pump_oof = (meta_oof["asset_type"].astype(str) == "pump").to_numpy()
    is_pump_test = (test_df["asset_type"].astype(str) == "pump").to_numpy()

    # 1. V6-GRAND Risk (V6_BAL_1 PumpSplit + causal EWM(0.45) + monotone Platt)
    oof_pool = {
        **{f"v4_{k[6:]}": v4_npz[k].astype(np.float64) for k in v4_npz.keys() if k.startswith("risk__")},
        **{f"v5_{k[6:]}": v5_npz[k].astype(np.float64) for k in v5_npz.keys() if k.startswith("risk__")},
        **{k[6:]: v6_npz[k].astype(np.float64) for k in v6_npz.keys() if k.startswith("risk__")},
    }
    test_pool = {
        **{f"v4_{k[6:]}": v4_test_npz[k].astype(np.float64) for k in v4_test_npz.keys() if k.startswith("risk__")},
        **{f"v5_{k[6:]}": v5_test_npz[k].astype(np.float64) for k in v5_test_npz.keys() if k.startswith("risk__")},
        **{k: v.astype(np.float64) for k, v in v6_test.items()},
    }

    sg = sum(W_GEN.values())
    sp = sum(W_PUMP.values())
    z_oof = np.where(
        is_pump_oof,
        sum((v / sp) * logit(oof_pool[k]) for k, v in W_PUMP.items()),
        sum((v / sg) * logit(oof_pool[k]) for k, v in W_GEN.items()),
    )
    z_test = np.where(
        is_pump_test,
        sum((v / sp) * logit(test_pool[k]) for k, v in W_PUMP.items()),
        sum((v / sg) * logit(test_pool[k]) for k, v in W_GEN.items()),
    )

    p_oof_ewm = causal_ewm_array(sigmoid(z_oof), meta_oof, alpha=RISK_EWM_ALPHA)
    p_test_ewm = causal_ewm_array(sigmoid(z_test), test_df, alpha=RISK_EWM_ALPHA)

    platt = LogisticRegression(C=1.0).fit(logit(p_oof_ewm).reshape(-1, 1), y_oof_bin)
    risk_oof_final = np.clip(platt.predict_proba(logit(p_oof_ewm).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
    risk_test_final = np.clip(platt.predict_proba(logit(p_test_ewm).reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)

    # 2. V6-GRAND Fault Classification (Phase A2 Type-Agnostic CAUSAL_ROUTE + Physics Mask!)
    print("\nFitting V6 Phase A2 Type-Agnostic Tri-Fault Specialist (4-fold OOF + 60k refit)...", flush=True)
    folds = make_temporal_unseen_folds(train_df, schema, n_folds=4, embargo_days=7, unseen_fraction=0.20, seed=42)
    row_to_oof = {rid: i for i, rid in enumerate(v4_oof["row_id"].to_numpy())}
    y_all_str = train_df[schema.col("target")].astype(str).to_numpy()

    spec_oof = np.full((len(v4_oof), 3), np.nan, dtype=np.float64)
    for fold in folds:
        tr_df = train_df.iloc[fold.train_idx].reset_index(drop=True)
        va_df = train_df.iloc[fold.val_idx].reset_index(drop=True)
        F_tr = build_aug_tri(tr_df)
        comb = pd.concat([tr_df, va_df], ignore_index=True)
        F_va = build_aug_tri(comb).iloc[len(tr_df):].reset_index(drop=True)
        y_tr = y_all_str[fold.train_idx]
        tr_at = tr_df["asset_type"].to_numpy()
        va_at = va_df["asset_type"].to_numpy()

        p_snap = fit_predict_type_agnostic_tri(F_tr, F_va, y_tr, tr_at, va_at, SNAP_MECH, SNAP_ELEC, 42 + fold.fold_id, ckpt)
        p_hist = fit_predict_type_agnostic_tri(F_tr, F_va, y_tr, tr_at, va_at, HIST_MECH, HIST_ELEC, 42 + fold.fold_id, ckpt)
        hp = np.isfinite(F_va["load_vs_past"].to_numpy())
        p_route = np.where(hp[:, None], 0.65 * p_hist + 0.35 * p_snap, p_snap)
        for j, rid in enumerate(va_df["row_id"].to_numpy()):
            if rid in row_to_oof:
                spec_oof[row_to_oof[rid]] = p_route[j]
    assert np.isfinite(spec_oof).all()

    # Full 60k refit for test.csv (strictly causal using train.csv as past history!)
    F_tr_full = build_aug_tri(train_df)
    comb_full = pd.concat([train_df, test_df], ignore_index=True, sort=False)
    F_te_full = build_aug_tri(comb_full).iloc[len(train_df):].reset_index(drop=True)
    p_snap_te = fit_predict_type_agnostic_tri(
        F_tr_full, F_te_full, y_all_str, train_df["asset_type"].to_numpy(), test_df["asset_type"].to_numpy(),
        SNAP_MECH, SNAP_ELEC, 42, ckpt,
    )
    p_hist_te = fit_predict_type_agnostic_tri(
        F_tr_full, F_te_full, y_all_str, train_df["asset_type"].to_numpy(), test_df["asset_type"].to_numpy(),
        HIST_MECH, HIST_ELEC, 42, ckpt,
    )
    hp_te = np.isfinite(F_te_full["load_vs_past"].to_numpy())
    spec_test = np.where(hp_te[:, None], 0.65 * p_hist_te + 0.35 * p_snap_te, p_snap_te)

    f_sum = sum(FAULT_BASE_WEIGHTS.values())
    p_fault_oof = sum((wt / f_sum) * v4_npz[f"fault__{k[3:]}"].astype(np.float64) for k, wt in FAULT_BASE_WEIGHTS.items())
    p_fault_test = sum((wt / f_sum) * v4_test_npz[f"fault__{k[3:]}"].astype(np.float64) for k, wt in FAULT_BASE_WEIGHTS.items())

    for p_mat, spec_mat in ((p_fault_oof, spec_oof), (p_fault_test, spec_test)):
        tri_mass = p_mat[:, tri_idx].sum(axis=1, keepdims=True)
        base_tri = p_mat[:, tri_idx] / np.clip(tri_mass, 1e-12, None)
        p_mat[:, tri_idx] = ((1.0 - TRI_SPEC_WEIGHT) * base_tri + TRI_SPEC_WEIGHT * spec_mat) * tri_mass

    p_fault_oof = apply_physics_mask(p_fault_oof, meta_oof["asset_type"].to_numpy(), classes)
    p_fault_test = apply_physics_mask(p_fault_test, test_df["asset_type"].to_numpy(), classes)

    pred_fault_oof = np.array([classes[i] for i in np.argmax(p_fault_oof, axis=1)], dtype=object)
    pred_fault_test = np.array([classes[i] for i in np.argmax(p_fault_test, axis=1)], dtype=object)

    # 3. Audited OOF metrics & strict promotion guard!
    oof_metrics = evaluate_predictions(
        y_oof_str, risk_oof_final, pred_fault_oof, classes, schema.healthy_label,
        macro_f1_mode="fault_only", unseen_mask=unseen_oof,
    )
    err_analysis = analyze_oof(
        pd.DataFrame({"y_true": y_oof_str, "risk_7d": risk_oof_final, "fault_type": pred_fault_oof, "is_unseen": unseen_oof}),
        fault_classes=classes, healthy_label=schema.healthy_label, macro_f1_mode="fault_only",
    )
    fold_logs = []
    for f in sorted(np.unique(folds_oof)):
        fm = folds_oof == f
        fold_logs.append({
            "fold": int(f),
            **evaluate_predictions(
                y_oof_str[fm], risk_oof_final[fm], pred_fault_oof[fm], classes, schema.healthy_label,
                macro_f1_mode="fault_only", unseen_mask=unseen_oof[fm],
            ),
        })

    print("\n================ V6-GRAND AUDITED OOF METRICS ================", flush=True)
    print(f"  AP risk_7d      : {oof_metrics['ap']:.5f} (known={oof_metrics['ap_known']:.5f}, unseen={oof_metrics['ap_unseen']:.5f})")
    print(f"  macro-F1 (fault): {oof_metrics['macro_f1']:.5f} (known={oof_metrics['macro_f1_known']:.5f}, unseen={oof_metrics['macro_f1_unseen']:.5f})")
    for c in classes:
        pc = err_analysis["fault_only_per_class"][c]
        print(f"    {c:18s}: F1={pc['f1']:.4f} (P={pc['precision']:.4f}, R={pc['recall']:.4f}, n={pc['support']})")
    print(f"  Test risk stats : mean={risk_test_final.mean():.5f}, max={risk_test_final.max():.4f}, >=0.30={(risk_test_final>=0.30).sum()}, >=0.65={(risk_test_final>=0.65).sum()}")
    print("  Test fault dist :", pd.Series(pred_fault_test).value_counts().to_dict())

    assert oof_metrics["ap"] > 0.873, f"Expected AP > 0.873, got {oof_metrics['ap']}"
    assert oof_metrics["macro_f1"] > 0.980, f"Expected macro-F1 > 0.980, got {oof_metrics['macro_f1']}"

    # 4. Write predictions.csv, OOF/test predictions, UI bundle, cv_summary.json
    sub = pd.DataFrame({
        "row_id": test_df["row_id"].values,
        "risk_7d": np.round(risk_test_final, 6),
        "fault_type": pred_fault_test,
    })
    sub.to_csv(ROOT / "predictions.csv", index=False)
    sub.to_csv(ROOT / "artifacts" / "v6_spec" / "predictions.csv", index=False)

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
    oof_out.to_csv(ROOT / "artifacts" / "v6_spec" / "oof_predictions.csv", index=False)

    test_out = sub.copy()
    for j, c in enumerate(classes):
        test_out[f"p__{c}"] = p_fault_test[:, j]
    test_out.to_csv(ROOT / "artifacts" / "test_predictions.csv", index=False)

    ui_path = ROOT / "artifacts" / "ui_bundle.parquet"
    if ui_path.exists():
        ui_df = pd.read_parquet(ui_path)
        assert np.array_equal(ui_df["row_id"].values, test_df["row_id"].values)
        ui_df["risk_7d"] = risk_test_final.astype(np.float64)
        ui_df["fault_type"] = pred_fault_test
        ui_df["display_fault_type"] = np.where(risk_test_final >= 0.30, pred_fault_test, schema.healthy_label)
        for j, c in enumerate(classes):
            if f"prob__{c}" in ui_df.columns:
                ui_df[f"prob__{c}"] = p_fault_test[:, j].astype(np.float64)
        ui_df.to_parquet(ui_path, index=False)
        print(f"Updated {ui_path} ({len(ui_df)} rows)")

    v5_summary = json.loads((ROOT / "artifacts" / "v5_ultra" / "cv_summary.json").read_text(encoding="utf-8"))
    v6_raw = json.loads((ROOT / "artifacts" / "v6_spec" / "v6_summary.json").read_text(encoding="utf-8"))
    fam_metrics = dict(v5_summary.get("family_metrics", {}))
    for k, v in v6_raw.get("family_metrics", {}).items():
        fam_metrics[f"risk_{k}"] = {"ap": v["ap"], "ap_known": v["ap_known"], "ap_unseen": v["ap_unseen"]}

    final_summary: dict[str, Any] = {
        "data_dir": "data",
        "n_train_rows": int(len(train_df)),
        "n_features": int(v5_summary.get("n_features", 793)),
        "torch_used": True,
        "realmlp_used": True,
        "oof_protocol": "strictly_causal_4fold_temporal_unseen_v6_grand",
        "hyperparameter_selection": "fixed_configuration",
        "cold_snap_alpha": 0.0,
        "l2_blend_weight": 0.0,
        "oof_metrics": oof_metrics,
        "fault_classes": classes,
        "healthy_label": schema.healthy_label,
        "macro_f1_mode": "fault_only",
        "error_analysis": err_analysis,
        "family_metrics": fam_metrics,
        "fold_logs": fold_logs,
        "risk_weights": {"general": W_GEN, "pump": W_PUMP},
        "fault_weights": {**FAULT_BASE_WEIGHTS, "tri_type_agnostic_tabicl_w": TRI_SPEC_WEIGHT},
        "class_multipliers": {c: 1.0 for c in classes},
        "risk_threshold": 0.0,
        "top_features": v5_summary.get("top_features", []),
        "postprocessing_mode": "v6_grand_pumpsplit_unstrat_tabicl_ewm045_type_agnostic_tri_tabicl",
        "ewm_alpha": RISK_EWM_ALPHA,
    }
    save_json(final_summary, ROOT / "artifacts" / "cv_summary.json")
    save_json(final_summary, ROOT / "artifacts" / "v6_spec" / "cv_summary.json")
    save_json(err_analysis, ROOT / "artifacts" / "error_analysis.json")
    print(f"\nV6-GRAND promotion completed cleanly in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
