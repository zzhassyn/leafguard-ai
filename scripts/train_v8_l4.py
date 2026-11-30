"""V8-L4 Grandmaster GPU Training Suite for LeafGuard AI.

Trained strictly on the exact same 4 causal temporal + 20% unseen folds (34,800 OOF rows)
and full 60,000-row refit (12,000 test rows), with ZERO leakage:
1. V8 Hydraulic Pump Affinity-Law Counterfactual Curves (fit strictly on healthy pump train rows)
   + Thermal/Vibration Crest Factors + Coupling Temp + V7 Thermal Velocities.
2. Global Unstratified 8-Class Joint TabICL (1 - p_healthy + 7-class proba) on V5+V7+V8 Top-130.
3. Global Asset-Invariant Unseen-Specialist TabICL on V5+V7+V8 snapshot/physics Top-110.
4. Per-Asset-Type 100%-Context 8-Class Joint TabICL (ZERO subsampling, ZERO structural NaNs).
5. Pure-Pump 100%-Context Hydraulic Suite (TabICL-8cls, TabICL-bin, CatBoost GPU, LGBM, XGB, TabM-D, RealMLP)
   with in-fold early-ramp interpolation for cavitation & overload.
6. Global Multi-Seed GBDT (LGBM/CatBoost/XGB with mild in-fold dropout + early-ramp aug) + TabM-D on V5+V7+V8.
7. V8 Super GPU Transfer Tri-Fault Specialist (CatBoost GPU + LGBM + XGB + HGB + LogReg + TabICL).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from pytabkit import RealMLP_TD_Regressor, TabM_D_Regressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.causal import past_history_mask, repair_cycle_ids
from src.features import CausalFeatureEngine
from src.models_gbdt import build_smooth_proximity_target, select_snapshot_columns
from src.models_sota import _LocalTabICLHead, _context_rows, _prepare_clean_view
from src.schema import merge_assets, resolve_schema
from src.utils import ensure_dir, load_config, seed_everything
from src.v7_physics import augmented_tri, v7_features
from src.validation import make_temporal_unseen_folds

warnings.filterwarnings("ignore")

ASSET_TYPES = ("pump", "motor", "fan", "gearbox")
TRI_CLASSES = ("winding_overheat", "lubrication_loss", "overload")


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class PumpHydraulicCurveModel:
    """Counterfactual centrifugal pump affinity-law residual estimator (strictly train-fold healthy pumps)."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.p_model: HistGradientBoostingRegressor | None = None
        self.q_model: HistGradientBoostingRegressor | None = None
        self.eff_model: HistGradientBoostingRegressor | None = None
        self.stats: dict[str, tuple[float, float]] = {}

    @staticmethod
    def _base_pump_cols(df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        p = pd.to_numeric(df.get("pressure_bar", np.nan), errors="coerce")
        q = pd.to_numeric(df.get("flow_m3_h", np.nan), errors="coerce")
        rpm = pd.to_numeric(df.get("rpm", np.nan), errors="coerce")
        load = pd.to_numeric(df.get("load_pct", np.nan), errors="coerce")
        curr = pd.to_numeric(df.get("current_a", np.nan), errors="coerce")
        amb = pd.to_numeric(df.get("ambient_temp_c", np.nan), errors="coerce")
        vhf = pd.to_numeric(df.get("vibration_high_mm_s", np.nan), errors="coerce")
        krpm = rpm.clip(lower=100.0) / 1000.0
        out["p"] = p
        out["q"] = q
        out["rpm"] = rpm
        out["load"] = load
        out["curr"] = curr
        out["amb"] = amb
        out["vhf"] = vhf
        out["p_over_rpm2"] = p / (krpm ** 2)
        out["q_over_rpm"] = q / krpm
        out["hyd_power"] = p * q
        out["hyd_eff"] = (p * q) / (curr.clip(lower=1.0) * load.clip(lower=10.0) / 100.0)
        out["p_over_q"] = p / q.clip(lower=1.0)
        return out

    def fit(self, tr_df: pd.DataFrame, y_tr_str: np.ndarray, healthy_label: str) -> "PumpHydraulicCurveModel":
        is_pump = tr_df["asset_type"].astype(str).str.lower().eq("pump").to_numpy()
        is_ok = (y_tr_str == healthy_label) & is_pump
        sub = self._base_pump_cols(tr_df.iloc[is_ok])
        valid_p = sub[["p", "q", "rpm", "load", "amb"]].notna().all(axis=1)
        if valid_p.sum() >= 50:
            self.p_model = HistGradientBoostingRegressor(
                max_iter=120, max_depth=4, learning_rate=0.05, l2_regularization=2.0, random_state=self.seed
            ).fit(sub.loc[valid_p, ["q", "rpm", "load", "amb"]], sub.loc[valid_p, "p"])
            self.q_model = HistGradientBoostingRegressor(
                max_iter=120, max_depth=4, learning_rate=0.05, l2_regularization=2.0, random_state=self.seed + 1
            ).fit(sub.loc[valid_p, ["p", "rpm", "load", "amb"]], sub.loc[valid_p, "q"])
        valid_e = sub[["hyd_eff", "load", "rpm", "amb"]].notna().all(axis=1)
        if valid_e.sum() >= 50:
            self.eff_model = HistGradientBoostingRegressor(
                max_iter=120, max_depth=4, learning_rate=0.05, l2_regularization=2.0, random_state=self.seed + 2
            ).fit(sub.loc[valid_e, ["load", "rpm", "amb"]], sub.loc[valid_e, "hyd_eff"])

        # Compute healthy pump z-score normalization constants strictly on train healthy pumps
        raw_res = self._compute_raw_residuals(sub)
        for col in ("p_curve_res", "q_curve_res", "eff_res", "vhf"):
            vals = raw_res[col].dropna().to_numpy(dtype=np.float64)
            if len(vals) >= 20:
                self.stats[col] = (float(np.median(vals)), float(max(np.std(vals), 1e-4)))
            else:
                self.stats[col] = (0.0, 1.0)
        return self

    def _compute_raw_residuals(self, base: pd.DataFrame) -> pd.DataFrame:
        res = pd.DataFrame(index=base.index)
        res["v8_p_over_rpm2"] = base["p_over_rpm2"]
        res["v8_q_over_rpm"] = base["q_over_rpm"]
        res["v8_hyd_power"] = base["hyd_power"]
        res["v8_hyd_eff"] = base["hyd_eff"]
        res["v8_p_over_q"] = base["p_over_q"]
        res["vhf"] = base["vhf"]
        res["p_curve_res"] = np.nan
        res["q_curve_res"] = np.nan
        res["eff_res"] = np.nan
        if self.p_model is not None:
            m = base[["p", "q", "rpm", "load", "amb"]].notna().all(axis=1)
            if m.any():
                res.loc[m, "p_curve_res"] = base.loc[m, "p"] - self.p_model.predict(base.loc[m, ["q", "rpm", "load", "amb"]])
        if self.q_model is not None:
            m = base[["p", "q", "rpm", "load", "amb"]].notna().all(axis=1)
            if m.any():
                res.loc[m, "q_curve_res"] = base.loc[m, "q"] - self.q_model.predict(base.loc[m, ["p", "rpm", "load", "amb"]])
        if self.eff_model is not None:
            m = base[["hyd_eff", "load", "rpm", "amb"]].notna().all(axis=1)
            if m.any():
                res.loc[m, "eff_res"] = base.loc[m, "hyd_eff"] - self.eff_model.predict(base.loc[m, ["load", "rpm", "amb"]])
        return res

    def transform(self, df: pd.DataFrame, history_df: pd.DataFrame | None = None) -> pd.DataFrame:
        aid, date_col = "asset_id", "date"
        if history_df is not None and len(history_df) > 0:
            h_mask = past_history_mask(df, history_df, aid, date_col)
            past = history_df.iloc[h_mask]
            work = pd.concat([past, df], ignore_index=True)
            n_past = len(past)
        else:
            work = df.reset_index(drop=True).copy()
            n_past = 0

        work["_orig"] = np.arange(len(work))
        work["_date"] = pd.to_datetime(work[date_col])
        work = work.sort_values([aid, "_date", "_orig"], kind="stable")
        cycle = repair_cycle_ids(work, aid, "_date", "days_since_repair")
        keys = [work[aid], cycle]

        base = self._base_pump_cols(work)
        raw_res = self._compute_raw_residuals(base)

        out = pd.DataFrame(index=work.index)
        for col in ("v8_p_over_rpm2", "v8_q_over_rpm", "v8_hyd_power", "v8_hyd_eff", "v8_p_over_q"):
            out[col] = raw_res[col]
        out["v8_pump_p_curve_res"] = raw_res["p_curve_res"]
        out["v8_pump_q_curve_res"] = raw_res["q_curve_res"]
        out["v8_pump_eff_res"] = raw_res["eff_res"]

        # Z-scored cavitation affinity composite
        z_p = (raw_res["p_curve_res"] - self.stats["p_curve_res"][0]) / self.stats["p_curve_res"][1]
        z_q = (raw_res["q_curve_res"] - self.stats["q_curve_res"][0]) / self.stats["q_curve_res"][1]
        z_e = (raw_res["eff_res"] - self.stats["eff_res"][0]) / self.stats["eff_res"][1]
        z_v = (raw_res["vhf"] - self.stats["vhf"][0]) / self.stats["vhf"][1]
        out["v8_cav_affinity_idx"] = z_v - z_p - 0.5 * z_e
        out["v8_cav_pq_drop"] = -(z_p + z_q) * 0.5 + 0.7 * z_v

        # Crest factors & coupling temperature (valid for ALL asset types!)
        bt_m = pd.to_numeric(work.get("bearing_temp_mean_c", np.nan), errors="coerce")
        bt_x = pd.to_numeric(work.get("bearing_temp_max_c", np.nan), errors="coerce")
        wt_m = pd.to_numeric(work.get("winding_temp_mean_c", np.nan), errors="coerce")
        wt_x = pd.to_numeric(work.get("winding_temp_max_c", np.nan), errors="coerce")
        vb_m = pd.to_numeric(work.get("vibration_mean_mm_s", np.nan), errors="coerce")
        vb_x = pd.to_numeric(work.get("vibration_max_mm_s", np.nan), errors="coerce")
        cpl = pd.to_numeric(work.get("coupling_temp_c", np.nan), errors="coerce")
        amb = pd.to_numeric(work.get("ambient_temp_c", np.nan), errors="coerce")
        starts = pd.to_numeric(work.get("starts", np.nan), errors="coerce")
        oph = pd.to_numeric(work.get("operating_hours", np.nan), errors="coerce")

        out["v8_bt_crest"] = bt_x - bt_m
        out["v8_wt_crest"] = wt_x - wt_m
        out["v8_vib_crest_ratio"] = vb_x / vb_m.clip(lower=0.05)
        out["v8_vib_crest_diff"] = vb_x - vb_m
        out["v8_coupling_over_amb"] = cpl - amb
        out["v8_coupling_minus_bt"] = cpl - bt_m
        out["v8_starts_per_hour"] = starts / oph.clip(lower=0.5)

        # Causal rolling / cycle deltas for key V8 physics signals
        dyn_cols = [
            "v8_pump_p_curve_res", "v8_pump_q_curve_res", "v8_pump_eff_res",
            "v8_cav_affinity_idx", "v8_cav_pq_drop",
            "v8_bt_crest", "v8_wt_crest", "v8_vib_crest_ratio", "v8_coupling_minus_bt",
        ]
        for c in dyn_cols:
            grp = out[c].groupby(keys, sort=False)
            m3 = grp.transform(lambda s: s.rolling(3, min_periods=1).mean())
            m7 = grp.transform(lambda s: s.rolling(7, min_periods=1).mean())
            med_past = grp.transform(lambda s: s.shift(1).expanding(min_periods=3).median())
            out[c + "__m3"] = m3
            out[c + "__m7"] = m7
            out[c + "__vs_past"] = out[c] - med_past
            out[c + "__m3_minus_m7"] = m3 - m7

        out = out.loc[work.sort_values("_orig").index].iloc[n_past:].copy()
        out.index = df.index
        return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def build_v8_full_features(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    schema: Any,
    cfg: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build combined V5 CausalFeatureEngine + V7 Physics + V8 Hydraulic/Crest features (strictly causal)."""
    engine = CausalFeatureEngine(schema=schema, cfg=cfg)
    X_tr, _ = engine.fit_transform(tr_df, seed=seed)
    X_va, _ = engine.transform(va_df, history_df=tr_df)

    # Add V7 physics
    v7_tr = v7_features(tr_df, schema).add_prefix("v7__").astype(np.float32)
    v7_va = v7_features(va_df, schema, history=tr_df).add_prefix("v7__").astype(np.float32)

    # Add V8 hydraulic affinity + crest features (fit curve strictly on train healthy pumps)
    y_tr_str = tr_df[schema.col("target")].astype(str).to_numpy()
    hyd = PumpHydraulicCurveModel(seed=seed).fit(tr_df, y_tr_str, schema.healthy_label)
    v8_tr = hyd.transform(tr_df)
    v8_va = hyd.transform(va_df, history_df=tr_df)

    X_tr_full = pd.concat([X_tr.reset_index(drop=True), v7_tr.reset_index(drop=True), v8_tr.reset_index(drop=True)], axis=1)
    X_va_full = pd.concat([X_va.reset_index(drop=True), v7_va.reset_index(drop=True), v8_va.reset_index(drop=True)], axis=1)
    # Deduplicate any column names defensively
    X_tr_full = X_tr_full.loc[:, ~X_tr_full.columns.duplicated()]
    X_va_full = X_va_full.reindex(columns=X_tr_full.columns)
    return X_tr_full, X_va_full


def select_top_features_by_gain(
    X_tr: pd.DataFrame,
    y_prox: np.ndarray,
    candidate_cols: list[str],
    top_k: int,
    seed: int,
) -> list[str]:
    cols_clean = []
    for c in candidate_cols:
        arr = X_tr[c].to_numpy(dtype=np.float32)
        fin = np.isfinite(arr)
        if fin.sum() >= 20 and float(np.nanstd(arr[fin])) > 1e-6:
            cols_clean.append(c)
    if len(cols_clean) <= top_k:
        return cols_clean
    ranker = LGBMRegressor(
        n_estimators=200, learning_rate=0.04, num_leaves=23, max_depth=5,
        min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        reg_lambda=5.0, n_jobs=10, verbose=-1, random_state=seed,
    )
    ranker.fit(X_tr[cols_clean], y_prox)
    imp = ranker.booster_.feature_importance(importance_type="gain")
    order = np.argsort(imp)[::-1]
    return [cols_clean[i] for i in order[:top_k]]


def _chunked_tabicl_proba(clf: TabICLClassifier, mat: np.ndarray, chunk: int = 3000) -> np.ndarray:
    parts = []
    for s in range(0, len(mat), chunk):
        parts.append(clf.predict_proba(np.ascontiguousarray(mat[s : s + chunk])))
    return np.vstack(parts)


def run_tabicl_bags(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    cols: list[str],
    ckpt: str,
    n_classes: int,
    max_rows: int,
    n_bags: int,
    n_estimators: int,
    batch_size: int,
    seed: int,
) -> np.ndarray:
    clean_cols, mat_tr, medians = _prepare_clean_view(X_tr, cols)
    mat_va = X_va[clean_cols].to_numpy(dtype=np.float32, copy=True)
    nan_m = ~np.isfinite(mat_va)
    if nan_m.any():
        mat_va[nan_m] = medians[np.where(nan_m)[1]]
    mat_va = np.ascontiguousarray(mat_va, dtype=np.float32)

    acc = np.zeros((len(X_va), n_classes), dtype=np.float64)
    y_bin_for_ctx = (y_tr > 0).astype(np.int64)
    for b in range(n_bags):
        if max_rows > 0 and len(y_tr) > max_rows:
            rows = _context_rows(y_bin_for_ctx, max_rows, seed + b * 71)
        else:
            rows = np.arange(len(y_tr))
        clf = TabICLClassifier(
            model_path=ckpt, allow_auto_download=False, device="cuda",
            random_state=seed + b * 71, n_estimators=n_estimators, batch_size=batch_size,
        )
        clf.fit(np.ascontiguousarray(mat_tr[rows]), np.ascontiguousarray(y_tr[rows]))
        p = _chunked_tabicl_proba(clf, mat_va, chunk=3000)
        classes_ = np.asarray(clf.classes_, dtype=int)
        for ci, cval in enumerate(classes_):
            acc[:, cval] += p[:, ci] / n_bags
        del clf
        _release()
    return np.clip(acc, 1e-6, 1.0 - 1e-6)


def make_infold_early_ramp_and_dropout_aug(
    df_tr: pd.DataFrame,
    X_tr: pd.DataFrame,
    y_str: np.ndarray,
    y_sharp: np.ndarray,
    y_smooth: np.ndarray,
    y_cls8: np.ndarray,
    cols: list[str],
    seed: int,
    pump_only: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly train-fold-only early-ramp interpolation + mild sensor-dropout augmentation."""
    rng = np.random.default_rng(seed)
    X_base = X_tr[cols].reset_index(drop=True)
    n0 = len(X_base)
    parts_X = [X_base]
    parts_sharp = [y_sharp.astype(np.float32)]
    parts_smooth = [y_smooth.astype(np.float32)]
    parts_cls8 = [y_cls8.astype(np.int64)]
    parts_w = [np.ones(n0, dtype=np.float32)]

    # 1. Early-ramp midpoint interpolation for consecutive positive days of same asset within same repair cycle
    ordered = df_tr.assign(_pos=np.arange(n0)).sort_values(["asset_id", "date"], kind="stable")
    pos = ordered["_pos"].to_numpy()
    dates = pd.to_datetime(ordered["date"]).to_numpy()
    gaps = np.diff(dates).astype("timedelta64[D]").astype(int)
    dsr = pd.to_numeric(ordered["days_since_repair"], errors="coerce").to_numpy()
    aids = ordered["asset_id"].to_numpy()
    target_faults = ["cavitation", "overload", "lubrication_loss", "winding_overheat"] if not pump_only else ["cavitation", "overload", "bearing_wear", "lubrication_loss", "winding_overheat"]
    pairs = (
        (aids[1:] == aids[:-1])
        & (y_str[pos[1:]] == y_str[pos[:-1]])
        & np.isin(y_str[pos[1:]], target_faults)
        & (gaps == 1)
        & (np.diff(dsr) >= gaps)
    )
    sel = np.flatnonzero(pairs)
    if len(sel) > 0:
        l_idx, r_idx = pos[sel], pos[sel + 1]
        arr_l = X_base.iloc[l_idx].to_numpy(dtype=np.float32)
        arr_r = X_base.iloc[r_idx].to_numpy(dtype=np.float32)
        alpha = rng.uniform(0.30, 0.70, size=(len(sel), 1)).astype(np.float32)
        interp = alpha * arr_l + (1.0 - alpha) * arr_r
        parts_X.append(pd.DataFrame(interp, columns=cols))
        parts_sharp.append((alpha[:, 0] * y_sharp[l_idx] + (1.0 - alpha[:, 0]) * y_sharp[r_idx]).astype(np.float32))
        parts_smooth.append((alpha[:, 0] * y_smooth[l_idx] + (1.0 - alpha[:, 0]) * y_smooth[r_idx]).astype(np.float32))
        parts_cls8.append(y_cls8[r_idx].astype(np.int64))
        parts_w.append(np.full(len(sel), 0.35, dtype=np.float32))

    # 2. Mild 10% feature-dropout copy on stratified subsample (25% of train) for robustness & unseen generalization
    sub_n = min(max(len(sel) * 6, n0 // 4), n0)
    sub_idx = rng.choice(n0, size=sub_n, replace=False)
    arr_d = X_base.iloc[sub_idx].to_numpy(dtype=np.float32, copy=True)
    drop_mask = rng.random(arr_d.shape) < 0.10
    arr_d[drop_mask] = np.nan
    parts_X.append(pd.DataFrame(arr_d, columns=cols))
    parts_sharp.append(y_sharp[sub_idx].astype(np.float32))
    parts_smooth.append(y_smooth[sub_idx].astype(np.float32))
    parts_cls8.append(y_cls8[sub_idx].astype(np.int64))
    parts_w.append(np.full(sub_n, 0.22, dtype=np.float32))

    return (
        pd.concat(parts_X, ignore_index=True),
        np.concatenate(parts_sharp),
        np.concatenate(parts_smooth),
        np.concatenate(parts_cls8),
        np.concatenate(parts_w),
    )


def fit_predict_v8_tri_gpu(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    y_tr_str: np.ndarray,
    schema: Any,
    ckpt: str,
    seed: int,
) -> np.ndarray:
    """V8 Super GPU Transfer Tri-Fault Specialist: V7 transfer + Crest/Coupling + Multi-Seed GBDT + TabICL."""
    v7_tr = v7_features(tr_df, schema)
    v7_va = v7_features(va_df, schema, history=tr_df)

    # Append coupling & thermal crest features directly to Tri-Fault feature table
    def _add_crest(df_src: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
        out = F.copy()
        bt_m = pd.to_numeric(df_src.get("bearing_temp_mean_c", np.nan), errors="coerce").to_numpy()
        bt_x = pd.to_numeric(df_src.get("bearing_temp_max_c", np.nan), errors="coerce").to_numpy()
        wt_m = pd.to_numeric(df_src.get("winding_temp_mean_c", np.nan), errors="coerce").to_numpy()
        wt_x = pd.to_numeric(df_src.get("winding_temp_max_c", np.nan), errors="coerce").to_numpy()
        cpl = pd.to_numeric(df_src.get("coupling_temp_c", np.nan), errors="coerce").to_numpy()
        amb = pd.to_numeric(df_src.get("ambient_temp_c", np.nan), errors="coerce").to_numpy()
        out["bt_crest"] = bt_x - bt_m
        out["wt_crest"] = wt_x - wt_m
        out["cpl_over_amb"] = cpl - amb
        out["cpl_minus_bt"] = cpl - bt_m
        out["bt_minus_wt_mean"] = bt_m - wt_m
        out["bt_minus_wt_max"] = bt_x - wt_x
        return out.replace([np.inf, -np.inf], np.nan)

    F_tr = _add_crest(tr_df, v7_tr)
    F_va = _add_crest(va_df, v7_va)

    fit_X, fit_y_str, fit_w = augmented_tri(F_tr, tr_df, y_tr_str, seed=seed, arm="transfer")
    fit_y = np.array([TRI_CLASSES.index(lbl) for lbl in fit_y_str], dtype=np.int64)

    is_gb_va = va_df["asset_type"].astype(str).str.lower().str.strip().eq("gearbox").to_numpy()
    proba = np.zeros((len(va_df), 3), dtype=np.float64)

    for gearbox in (False, True):
        va_sel = is_gb_va == gearbox
        if not va_sel.any():
            continue
        tr_sel = (fit_y != 0) if gearbox else np.ones(len(fit_y), dtype=bool)
        if np.unique(fit_y[tr_sel]).size < 2:
            continue

        X_sub = fit_X.iloc[tr_sel].copy()
        y_sub = fit_y[tr_sel].copy()
        w_sub = fit_w[tr_sel].copy()
        X_val = F_va.iloc[va_sel].copy()

        # Drop all-NaN columns (e.g., winding_temp for gearbox route)
        valid_cols = [c for c in X_sub.columns if X_sub[c].notna().sum() >= 10]
        X_sub = X_sub[valid_cols]
        X_val = X_val[valid_cols]

        # Remap classes to 0..K-1 cleanly
        uniq_cls = np.sort(np.unique(y_sub))
        y_remapped = np.searchsorted(uniq_cls, y_sub)
        n_k = len(uniq_cls)

        med = X_sub.median().fillna(0.0)
        X_sub_f = X_sub.fillna(med)
        X_val_f = X_val.fillna(med)

        preds_list = []
        # 1. Multi-seed LightGBM (3 seeds)
        p_lgb = np.zeros((len(X_val), n_k), dtype=np.float64)
        for s_off in (0, 2026, 3407):
            m = LGBMClassifier(
                n_estimators=260, num_leaves=9, min_child_samples=5, max_depth=5,
                learning_rate=0.032, subsample=0.85, colsample_bytree=0.75,
                reg_lambda=4.0, n_jobs=8, verbosity=-1, random_state=seed + s_off,
            )
            m.fit(X_sub, y_remapped, sample_weight=w_sub)
            p_lgb += m.predict_proba(X_val) / 3.0
        preds_list.append((0.28, p_lgb))

        # 2. Multi-seed CatBoost (2 seeds)
        p_cat = np.zeros((len(X_val), n_k), dtype=np.float64)
        for s_off in (0, 2026):
            m = CatBoostClassifier(
                iterations=420, depth=4, learning_rate=0.035, l2_leaf_reg=5.0,
                verbose=False, random_seed=seed + s_off, allow_writing_files=False,
            )
            m.fit(X_sub, y_remapped, sample_weight=w_sub)
            p_cat += m.predict_proba(X_val) / 2.0
        preds_list.append((0.26, p_cat))

        # 3. XGBoost (2 seeds)
        p_xgb = np.zeros((len(X_val), n_k), dtype=np.float64)
        for s_off in (0, 2026):
            m = XGBClassifier(
                n_estimators=260, max_depth=4, learning_rate=0.035, subsample=0.85,
                colsample_bytree=0.75, reg_lambda=4.0, tree_method="hist",
                eval_metric="mlogloss" if n_k > 2 else "logloss",
                random_state=seed + s_off, n_jobs=8, verbosity=0,
            )
            m.fit(X_sub, y_remapped, sample_weight=w_sub)
            p_xgb += m.predict_proba(X_val) / 2.0
        preds_list.append((0.18, p_xgb))

        # 4. HGB + LogReg
        m_hgb = HistGradientBoostingClassifier(
            max_iter=160, max_depth=3, learning_rate=0.04, min_samples_leaf=6,
            l2_regularization=3.0, random_state=seed,
        ).fit(X_sub, y_remapped, sample_weight=w_sub)
        preds_list.append((0.10, m_hgb.predict_proba(X_val)))

        m_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, max_iter=500)).fit(
            X_sub_f, y_remapped, logisticregression__sample_weight=w_sub
        )
        preds_list.append((0.06, m_lr.predict_proba(X_val_f)))

        # 5. GPU TabICL on real + transfer Tri-Fault examples (n_estimators=24!)
        m_ti = TabICLClassifier(
            model_path=ckpt, allow_auto_download=False, device="cuda",
            n_estimators=24, batch_size=2, random_state=seed,
        )
        m_ti.fit(np.ascontiguousarray(X_sub_f.to_numpy(dtype=np.float32)), y_remapped)
        p_ti = _chunked_tabicl_proba(m_ti, np.ascontiguousarray(X_val_f.to_numpy(dtype=np.float32)), chunk=3000)
        preds_list.append((0.12, p_ti))
        del m_ti
        _release()

        blended = sum(w * p for w, p in preds_list)
        for ci, orig_c in enumerate(uniq_cls):
            proba[va_sel, orig_c] = blended[:, ci]

    return np.clip(proba, 1e-6, 1.0 - 1e-6)


def fit_predict_partition(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    schema: Any,
    cfg: dict[str, Any],
    ckpt: str,
    seed: int,
    label: str,
) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    print(f"\n[{label}] Building V5+V7+V8 Hydraulic/Crest features (train={len(tr_df)}, val={len(va_df)})...", flush=True)
    X_tr, X_va = build_v8_full_features(tr_df, va_df, schema, cfg, seed=seed)
    print(f"[{label}] Features ready: {X_tr.shape[1]} cols ({time.perf_counter()-t0:.1f}s)", flush=True)

    fault_classes = list(schema.fault_classes)
    cls8_names = [schema.healthy_label] + fault_classes
    cls8_map = {name: idx for idx, name in enumerate(cls8_names)}

    y_tr_str = tr_df[schema.col("target")].astype(str).to_numpy()
    y_bin = (y_tr_str != schema.healthy_label).astype(np.int64)
    y_cls8 = np.array([cls8_map[s] for s in y_tr_str], dtype=np.int64)
    y_sharp, _ = build_smooth_proximity_target(tr_df, y_tr_str, schema, sharp=True)
    y_smooth, _ = build_smooth_proximity_target(tr_df, y_tr_str, schema, sharp=False)

    all_cols = list(X_tr.columns)
    snap_cols = select_snapshot_columns(all_cols)
    # Add v7/v8 instantaneous physics to snapshot/unseen-invariant pool
    inv_extra = [c for c in all_cols if (c.startswith("v8_") or c.startswith("v7__")) and ("__vs_past" not in c and "cycle_delta" not in c and "impulse7" not in c)]
    snap_v8_cols = list(dict.fromkeys(snap_cols + inv_extra))

    top130_full = select_top_features_by_gain(X_tr, y_sharp, all_cols, top_k=130, seed=seed)
    top110_inv = select_top_features_by_gain(X_tr, y_sharp, snap_v8_cols, top_k=110, seed=seed + 13)
    out: dict[str, np.ndarray] = {}

    # 1. Global Unstratified 8-Class Joint TabICL (3 bags x 20k x 16 est)
    p8_glob = run_tabicl_bags(
        X_tr, y_cls8, X_va, top130_full, ckpt, n_classes=8,
        max_rows=20000, n_bags=3, n_estimators=16, batch_size=2, seed=seed + 101,
    )
    out["v8_tabicl_8cls_risk"] = 1.0 - p8_glob[:, 0]
    p7_glob = p8_glob[:, 1:]
    out["v8_tabicl_8cls_proba"] = p7_glob / np.maximum(p7_glob.sum(axis=1, keepdims=True), 1e-8)
    print(f"[{label}] 1/6 Global 8-class TabICL done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Global Unstratified Binary Asset-Invariant TabICL (Unseen specialist, 3 bags x 20k x 16 est)
    p2_inv = run_tabicl_bags(
        X_tr, y_bin, X_va, top110_inv, ckpt, n_classes=2,
        max_rows=20000, n_bags=3, n_estimators=16, batch_size=2, seed=seed + 202,
    )
    out["v8_tabicl_unseen_inv"] = p2_inv[:, 1]
    print(f"[{label}] 2/6 Global Asset-Invariant TabICL done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Per-Asset-Type 100%-Context 8-Class Joint TabICL + Pure-Pump Hydraulic Suite
    tr_at = tr_df["asset_type"].astype(str).str.lower().to_numpy()
    va_at = va_df["asset_type"].astype(str).str.lower().to_numpy()
    n_va = len(va_df)
    out["v8_type_tabicl_8cls_risk"] = np.full(n_va, 1e-5, dtype=np.float64)
    out["v8_type_tabicl_8cls_proba"] = np.full((n_va, 7), 1.0 / 7.0, dtype=np.float64)
    out["v8_pump_tabicl_bin"] = np.full(n_va, np.nan, dtype=np.float64)
    out["v8_pump_gbdt_hyd"] = np.full(n_va, np.nan, dtype=np.float64)
    out["v8_pump_gbdt_8cls"] = np.full(n_va, np.nan, dtype=np.float64)
    out["v8_pump_tabm_realmlp"] = np.full(n_va, np.nan, dtype=np.float64)

    for ti, at in enumerate(ASSET_TYPES):
        m_tr = tr_at == at
        m_va = va_at == at
        if not m_va.any():
            continue
        X_at_tr = X_tr.iloc[m_tr].reset_index(drop=True)
        X_at_va = X_va.iloc[m_va].reset_index(drop=True)
        df_at_tr = tr_df.iloc[m_tr].reset_index(drop=True)
        y_at_str = y_tr_str[m_tr]
        y_at_bin = y_bin[m_tr]
        y_at_cls8 = y_cls8[m_tr]
        y_at_sharp = y_sharp[m_tr]
        y_at_smooth = y_smooth[m_tr]

        top_at = select_top_features_by_gain(X_at_tr, y_at_sharp, all_cols, top_k=110, seed=seed + 300 + ti)
        # 100%-context 8-class Joint TabICL (ZERO subsampling!)
        p8_at = run_tabicl_bags(
            X_at_tr, y_at_cls8, X_at_va, top_at, ckpt, n_classes=8,
            max_rows=0, n_bags=1, n_estimators=20 if at != "pump" else 24, batch_size=2, seed=seed + 400 + ti,
        )
        out["v8_type_tabicl_8cls_risk"][m_va] = 1.0 - p8_at[:, 0]
        p7_at = p8_at[:, 1:]
        out["v8_type_tabicl_8cls_proba"][m_va] = p7_at / np.maximum(p7_at.sum(axis=1, keepdims=True), 1e-8)

        if at == "pump":
            # Pure-Pump 100%-context binary TabICL
            p2_pump = run_tabicl_bags(
                X_at_tr, y_at_bin, X_at_va, top_at, ckpt, n_classes=2,
                max_rows=0, n_bags=1, n_estimators=24, batch_size=2, seed=seed + 450,
            )
            out["v8_pump_tabicl_bin"][m_va] = p2_pump[:, 1]

            # Pure-Pump Hydraulic GBDT (LGBM + CatBoost + XGB with early-ramp & dropout aug)
            dense_pump = [c for c in all_cols if np.isfinite(X_at_tr[c].to_numpy(dtype=np.float32)).sum() >= 20]
            X_p_aug, ys_p_aug, ym_p_aug, yc_p_aug, w_p_aug = make_infold_early_ramp_and_dropout_aug(
                df_at_tr, X_at_tr, y_at_str, y_at_sharp, y_at_smooth, y_at_cls8,
                dense_pump, seed=seed + 500, pump_only=True,
            )
            p_preds = []
            for s_off in (0, 2026, 3407):
                m_l = LGBMRegressor(
                    n_estimators=650, learning_rate=0.028, num_leaves=23, max_depth=5, min_child_samples=22,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.50, reg_alpha=1.0, reg_lambda=6.0,
                    n_jobs=10, verbose=-1, random_state=seed + s_off,
                ).fit(X_p_aug, ys_p_aug, sample_weight=w_p_aug)
                p_preds.append(np.clip(m_l.predict(X_at_va[dense_pump]), 1e-5, 1.0 - 1e-5))

                m_x = XGBRegressor(
                    n_estimators=550, learning_rate=0.028, max_depth=4, min_child_weight=15,
                    subsample=0.8, colsample_bytree=0.50, reg_alpha=1.0, reg_lambda=6.0,
                    tree_method="hist", device="cuda", random_state=seed + s_off + 11, verbosity=0,
                ).fit(X_p_aug, ym_p_aug, sample_weight=w_p_aug)
                p_preds.append(np.clip(m_x.predict(X_at_va[dense_pump]), 1e-5, 1.0 - 1e-5))

                m_c = CatBoostRegressor(
                    iterations=750, depth=5, learning_rate=0.035, l2_leaf_reg=6.0,
                    task_type="GPU", verbose=False, random_seed=seed + s_off + 23, allow_writing_files=False,
                ).fit(X_p_aug, ys_p_aug, sample_weight=w_p_aug)
                p_preds.append(np.clip(m_c.predict(X_at_va[dense_pump]), 1e-5, 1.0 - 1e-5))
            out["v8_pump_gbdt_hyd"][m_va] = np.mean(p_preds, axis=0)

            # Pure-Pump 8-Class Joint LGBM + XGB
            p8_gbdt = np.zeros((len(X_at_va), 8), dtype=np.float64)
            uniq_p = np.sort(np.unique(yc_p_aug))
            yc_p_rem = np.searchsorted(uniq_p, yc_p_aug)
            for s_off in (0, 2026):
                mc_l = LGBMClassifier(
                    n_estimators=500, learning_rate=0.03, num_leaves=19, max_depth=5, min_child_samples=20,
                    subsample=0.8, colsample_bytree=0.50, reg_lambda=5.0, n_jobs=10, verbose=-1, random_state=seed + s_off + 41,
                ).fit(X_p_aug, yc_p_rem, sample_weight=w_p_aug)
                pr = mc_l.predict_proba(X_at_va[dense_pump])
                for ci, orig_c in enumerate(uniq_p):
                    p8_gbdt[:, orig_c] += pr[:, ci] / 4.0

                mc_x = XGBClassifier(
                    n_estimators=450, learning_rate=0.03, max_depth=4, min_child_weight=12,
                    subsample=0.8, colsample_bytree=0.50, reg_lambda=5.0, tree_method="hist", device="cuda",
                    random_state=seed + s_off + 53, verbosity=0,
                ).fit(X_p_aug, yc_p_rem, sample_weight=w_p_aug)
                pr = mc_x.predict_proba(X_at_va[dense_pump])
                for ci, orig_c in enumerate(uniq_p):
                    p8_gbdt[:, orig_c] += pr[:, ci] / 4.0
            out["v8_pump_gbdt_8cls"][m_va] = 1.0 - p8_gbdt[:, 0]

            # Pure-Pump Smooth Neural Tabular (TabM-D + RealMLP-TD on GPU)
            p_clean, mat_p_tr, med_p = _prepare_clean_view(X_at_tr, top_at)
            mat_p_va = X_at_va[p_clean].to_numpy(dtype=np.float32, copy=True)
            nm = ~np.isfinite(mat_p_va)
            if nm.any():
                mat_p_va[nm] = med_p[np.where(nm)[1]]
            mat_p_va = np.ascontiguousarray(mat_p_va, dtype=np.float32)

            nn_preds = []
            for s_off in (0, 2026):
                reg_rm = RealMLP_TD_Regressor(
                    device="cuda", n_epochs=40, batch_size=256,
                    random_state=seed + s_off + 71, verbosity=0, val_metric_name="rmse",
                )
                reg_rm.fit(mat_p_tr, np.ascontiguousarray(y_at_sharp, dtype=np.float32))
                nn_preds.append(np.clip(reg_rm.predict(mat_p_va), 1e-5, 1.0 - 1e-5))
                del reg_rm

                reg_tm = TabM_D_Regressor(
                    device="cuda", n_epochs=40, batch_size=256,
                    random_state=seed + s_off + 83, verbosity=0, val_metric_name="rmse",
                )
                reg_tm.fit(mat_p_tr, np.ascontiguousarray(y_at_sharp, dtype=np.float32))
                nn_preds.append(np.clip(reg_tm.predict(mat_p_va), 1e-5, 1.0 - 1e-5))
                del reg_tm
                _release()
            out["v8_pump_tabm_realmlp"][m_va] = np.mean(nn_preds, axis=0)
            _release()

    print(f"[{label}] 3/6 Per-Type 8-cls TabICL + Pure-Pump Hydraulic Suite done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 4. Global V8 Augmented Multi-Seed GBDT (LGBM + CatBoost GPU + XGB GPU) + 8-Class Joint GBDT
    valid_all = [c for c in all_cols if np.isfinite(X_tr[c].to_numpy(dtype=np.float32)).sum() >= 20]
    X_g_aug, ys_g_aug, ym_g_aug, yc_g_aug, w_g_aug = make_infold_early_ramp_and_dropout_aug(
        tr_df, X_tr, y_tr_str, y_sharp, y_smooth, y_cls8, valid_all, seed=seed + 600, pump_only=False
    )

    lgb_p, cat_p, xgb_p = [], [], []
    for s_off in (0, 2026):
        m_l = LGBMRegressor(
            n_estimators=750, learning_rate=0.028, num_leaves=31, max_depth=6, min_child_samples=35,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=8.0,
            n_jobs=10, verbose=-1, random_state=seed + s_off,
        ).fit(X_g_aug, ys_g_aug, sample_weight=w_g_aug)
        lgb_p.append(np.clip(m_l.predict(X_va[valid_all]), 1e-5, 1.0 - 1e-5))

        m_c = CatBoostRegressor(
            iterations=900, depth=6, learning_rate=0.035, l2_leaf_reg=8.0,
            task_type="GPU", verbose=False, random_seed=seed + s_off + 11, allow_writing_files=False,
        ).fit(X_g_aug, ys_g_aug, sample_weight=w_g_aug)
        cat_p.append(np.clip(m_c.predict(X_va[valid_all]), 1e-5, 1.0 - 1e-5))

        m_x = XGBRegressor(
            n_estimators=650, learning_rate=0.028, max_depth=5, min_child_weight=25,
            subsample=0.8, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=8.0,
            tree_method="hist", device="cuda", random_state=seed + s_off + 23, verbosity=0,
        ).fit(X_g_aug, ym_g_aug, sample_weight=w_g_aug)
        xgb_p.append(np.clip(m_x.predict(X_va[valid_all]), 1e-5, 1.0 - 1e-5))

    out["v8_global_lgbm_aug"] = np.mean(lgb_p, axis=0)
    out["v8_global_cat_aug"] = np.mean(cat_p, axis=0)
    out["v8_global_xgb_aug"] = np.mean(xgb_p, axis=0)

    # Global 8-class Joint LGBM + XGB on V5+V7+V8 augmented
    p8_g = np.zeros((n_va, 8), dtype=np.float64)
    uniq_g = np.sort(np.unique(yc_g_aug))
    yc_g_rem = np.searchsorted(uniq_g, yc_g_aug)
    mc_lg = LGBMClassifier(
        n_estimators=600, learning_rate=0.03, num_leaves=23, max_depth=5, min_child_samples=30,
        subsample=0.8, colsample_bytree=0.45, reg_lambda=6.0, n_jobs=10, verbose=-1, random_state=seed + 701,
    ).fit(X_g_aug, yc_g_rem, sample_weight=w_g_aug)
    pr_l = mc_lg.predict_proba(X_va[valid_all])
    for ci, orig_c in enumerate(uniq_g):
        p8_g[:, orig_c] += pr_l[:, ci] * 0.5

    mc_xg = XGBClassifier(
        n_estimators=550, learning_rate=0.03, max_depth=4, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.45, reg_lambda=6.0, tree_method="hist", device="cuda",
        random_state=seed + 709, verbosity=0,
    ).fit(X_g_aug, yc_g_rem, sample_weight=w_g_aug)
    pr_x = mc_xg.predict_proba(X_va[valid_all])
    for ci, orig_c in enumerate(uniq_g):
        p8_g[:, orig_c] += pr_x[:, ci] * 0.5

    out["v8_global_gbdt_8cls_risk"] = 1.0 - p8_g[:, 0]
    p7_gg = p8_g[:, 1:]
    out["v8_global_gbdt_8cls_proba"] = p7_gg / np.maximum(p7_gg.sum(axis=1, keepdims=True), 1e-8)
    del X_g_aug
    _release()
    print(f"[{label}] 4/6 Global V8 Augmented GBDT + 8-cls done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 5. Global TabM-D + RealMLP-TD on Top-130 V5+V7+V8
    g_clean, mat_g_tr, med_g = _prepare_clean_view(X_tr, top130_full)
    mat_g_va = X_va[g_clean].to_numpy(dtype=np.float32, copy=True)
    nm = ~np.isfinite(mat_g_va)
    if nm.any():
        mat_g_va[nm] = med_g[np.where(nm)[1]]
    mat_g_va = np.ascontiguousarray(mat_g_va, dtype=np.float32)

    tm_preds, rm_preds = [], []
    for s_off in (0, 2026):
        reg_tm = TabM_D_Regressor(
            device="cuda", n_epochs=36, batch_size=256,
            random_state=seed + s_off + 801, verbosity=0, val_metric_name="rmse",
        )
        reg_tm.fit(mat_g_tr, np.ascontiguousarray(y_sharp, dtype=np.float32))
        tm_preds.append(np.clip(reg_tm.predict(mat_g_va), 1e-5, 1.0 - 1e-5))
        del reg_tm

        reg_rm = RealMLP_TD_Regressor(
            device="cuda", n_epochs=36, batch_size=256,
            random_state=seed + s_off + 811, verbosity=0, val_metric_name="rmse",
        )
        reg_rm.fit(mat_g_tr, np.ascontiguousarray(y_sharp, dtype=np.float32))
        rm_preds.append(np.clip(reg_rm.predict(mat_g_va), 1e-5, 1.0 - 1e-5))
        del reg_rm
        _release()
    out["v8_global_tabm"] = np.mean(tm_preds, axis=0)
    out["v8_global_realmlp"] = np.mean(rm_preds, axis=0)
    print(f"[{label}] 5/6 Global TabM-D + RealMLP-TD done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 6. V8 Super GPU Transfer Tri-Fault Specialist
    out["v8_tri_gpu_proba"] = fit_predict_v8_tri_gpu(tr_df, va_df, y_tr_str, schema, ckpt=ckpt, seed=seed + 900)
    print(f"[{label}] 6/6 V8 Super GPU Transfer Tri-Fault done ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="cloud_results/v8_l4")
    parser.add_argument("--ckpt", default="artifacts/pretrained/tabicl.ckpt")
    args = parser.parse_args()

    seed_everything(42)
    out_dir = ensure_dir(ROOT / args.out_dir)
    cfg = load_config(ROOT / "configs/ml_config_v5_ultra.yaml")
    train_raw = pd.read_csv(ROOT / "data/train.csv")
    test_raw = pd.read_csv(ROOT / "data/test.csv")
    assets = pd.read_csv(ROOT / "data/assets.csv")
    train_df = merge_assets(train_raw, assets, cfg)
    test_df = merge_assets(test_raw, assets, cfg)
    schema = resolve_schema(train_df, cfg)
    folds = make_temporal_unseen_folds(train_df, schema, n_folds=4, embargo_days=7, unseen_fraction=0.20, seed=42)

    print(f"V8-L4 Training Start | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | folds={len(folds)}", flush=True)

    oof_row_ids, oof_folds, oof_unseen, oof_y_true, oof_atypes = [], [], [], [], []
    oof_dict: dict[str, list[np.ndarray]] = {}

    for fold in folds:
        ckpt_file = out_dir / f"v8_fold_{fold.fold_id}.npz"
        tr_df = train_df.iloc[fold.train_idx].reset_index(drop=True)
        va_df = train_df.iloc[fold.val_idx].reset_index(drop=True)
        va_y = va_df[schema.col("target")].astype(str).to_numpy()
        va_bin = (va_y != schema.healthy_label).astype(int)
        va_at = va_df["asset_type"].astype(str).str.lower().to_numpy()

        if ckpt_file.exists():
            print(f"[Fold {fold.fold_id}] Resuming from checkpoint {ckpt_file}", flush=True)
            loaded = np.load(ckpt_file, allow_pickle=False)
            pred_map = {k: loaded[k] for k in loaded.files}
        else:
            pred_map = fit_predict_partition(
                tr_df, va_df, schema, cfg, ckpt=str(ROOT / args.ckpt),
                seed=42 + fold.fold_id * 1000, label=f"Fold {fold.fold_id}",
            )
            np.savez_compressed(ckpt_file, **pred_map)

        # Print fold diagnostic APs
        print(f"=== FOLD {fold.fold_id} DIAGNOSTICS ===", flush=True)
        for k, v in pred_map.items():
            if v.ndim == 1:
                fin = np.isfinite(v)
                if fin.sum() == len(va_bin):
                    ap_all = average_precision_score(va_bin, v)
                    ap_un = average_precision_score(va_bin[fold.val_is_unseen], v[fold.val_is_unseen]) if va_bin[fold.val_is_unseen].sum() > 0 else float("nan")
                    ap_pm = average_precision_score(va_bin[va_at == "pump"], v[va_at == "pump"]) if va_bin[va_at == "pump"].sum() > 0 else float("nan")
                    print(f"  {k:28s} AP={ap_all:.5f} | unseen={ap_un:.5f} | pump={ap_pm:.5f}", flush=True)
                elif (va_at == "pump").sum() == fin.sum():
                    ap_pm = average_precision_score(va_bin[fin], v[fin])
                    print(f"  {k:28s} pump_only AP={ap_pm:.5f}", flush=True)

        oof_row_ids.append(va_df["row_id"].astype(str).to_numpy())
        oof_folds.append(np.full(len(va_df), fold.fold_id, dtype=np.int32))
        oof_unseen.append(fold.val_is_unseen.astype(bool))
        oof_y_true.append(va_y)
        oof_atypes.append(va_at)
        for k, v in pred_map.items():
            oof_dict.setdefault(k, []).append(v)

    # Assemble full OOF
    oof_save: dict[str, np.ndarray] = {
        "row_id": np.concatenate(oof_row_ids),
        "fold": np.concatenate(oof_folds),
        "is_unseen": np.concatenate(oof_unseen),
        "y_true": np.concatenate(oof_y_true),
        "asset_type": np.concatenate(oof_atypes),
    }
    for k, parts in oof_dict.items():
        oof_save[k] = np.concatenate(parts, axis=0)
    np.savez_compressed(out_dir / "v8_l4_oof.npz", **oof_save)

    # Print Overall 4-fold OOF Summary
    y_bin_all = (oof_save["y_true"] != schema.healthy_label).astype(int)
    un_all = oof_save["is_unseen"]
    pm_all = oof_save["asset_type"] == "pump"
    summary: dict[str, Any] = {}
    print("\n================ OVERALL 4-FOLD V8-L4 OOF SUMMARY ================", flush=True)
    for k in oof_dict:
        v = oof_save[k]
        if v.ndim == 1:
            fin = np.isfinite(v)
            if fin.all():
                ap_all = float(average_precision_score(y_bin_all, v))
                ap_un = float(average_precision_score(y_bin_all[un_all], v[un_all]))
                ap_pm = float(average_precision_score(y_bin_all[pm_all], v[pm_all]))
                summary[k] = {"ap": ap_all, "unseen_ap": ap_un, "pump_ap": ap_pm}
                print(f"  {k:28s} AP={ap_all:.5f} | unseen={ap_un:.5f} | pump={ap_pm:.5f}", flush=True)
            elif fin.sum() == pm_all.sum():
                ap_pm = float(average_precision_score(y_bin_all[pm_all], v[pm_all]))
                summary[k] = {"pump_ap": ap_pm}
                print(f"  {k:28s} pump_only AP={ap_pm:.5f}", flush=True)
    (out_dir / "v8_l4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Full 60,000-row refit for test.csv (12,000 rows)
    test_ckpt = out_dir / "v8_l4_test.npz"
    if not test_ckpt.exists():
        test_preds = fit_predict_partition(
            train_df, test_df, schema, cfg, ckpt=str(ROOT / args.ckpt),
            seed=2026, label="Full-Refit-60k",
        )
        test_preds["row_id"] = test_df["row_id"].astype(str).to_numpy()
        np.savez_compressed(test_ckpt, **test_preds)
    print(f"\nALL DONE! Saved {out_dir / 'v8_l4_oof.npz'} and {test_ckpt}", flush=True)


if __name__ == "__main__":
    main()
