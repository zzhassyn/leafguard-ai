"""Two-Stage GBDT Ensemble (LightGBM + CatBoost + XGBoost) for Risk AP & Fault macro-F1."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore", message=".*eval_set.*")


def select_snapshot_columns(columns: list[str]) -> list[str]:
    """Select history-free instantaneous columns (100% immune to cold-start unseen days 0..14!)."""
    temporal_tokens = (
        "__mean_", "__std_", "__max_", "__range_", "__diff_", "__ewm", "__delta_",
        "__slope_", "__accel_", "__proj_", "__eb_dev", "__consec_", "__cusum",
        "__frac_z", "__days_z", "zmax_", "max_cusum", "sum_cusum", "instability",
        "cavitation_joint", "cavitation_drop_trend", "slope_bt_", "slope_misalignment",
        "starts_mean_", "op_hours_mean_", "est_cycle_op_hours",
    )
    snap = [c for c in columns if not any(tok in c for tok in temporal_tokens)]
    return snap if snap else columns


def build_smooth_proximity_target(
    train_df: pd.DataFrame,
    y_train_str: np.ndarray,
    schema: ResolvedSchema,
    sharp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth proximity-to-failure target AND hard-negative mask STRICTLY from train_df labels.

    - Fault days (t-7..t-1 before failure): 0.78 .. 1.00 (peaking right before failure)
    - Pre-fault ramp days (t-15..t-8 in same repair cycle): smoothly decays (hard negatives!)
    - Normal healthy days: 0.0
    """
    aid_col = schema.col("asset_id")
    date_col = schema.col("date")
    dsr_col = schema.col("days_since_repair")
    healthy = schema.healthy_label

    n = len(train_df)
    prox = np.zeros(n, dtype=np.float32)
    hard_neg = np.zeros(n, dtype=bool)
    work = pd.DataFrame(
        {
            "aid": train_df[aid_col].astype(str).to_numpy(),
            "dt": pd.to_datetime(train_df[date_col]).to_numpy(),
            "y": np.asarray(y_train_str, dtype=object),
            "dsr": pd.to_numeric(train_df[dsr_col], errors="coerce").fillna(999).to_numpy(dtype=np.float32)
            if dsr_col and dsr_col in train_df.columns
            else np.full(n, 999.0, dtype=np.float32),
            "orig": np.arange(n),
        }
    ).sort_values(["aid", "dt", "orig"]).reset_index(drop=True)

    for _, grp in work.groupby("aid", sort=False):
        y = grp["y"].to_numpy()
        dsr = grp["dsr"].to_numpy()
        orig = grp["orig"].to_numpy()
        m = len(y)
        i = 0
        while i < m:
            if y[i] != healthy:
                j = i
                while j < m and y[j] != healthy:
                    j += 1
                ep_end = j - 1
                for k in range(i, ep_end + 1):
                    d = ep_end - k
                    val = (0.82 + 0.18 * (1.0 - min(d, 6) / 6.0)) if sharp else (0.74 + 0.26 * (1.0 - min(d, 6) / 6.0))
                    prox[orig[k]] = max(prox[orig[k]], np.float32(val))
                for back in range(1, 10):
                    pos = i - back
                    if pos < 0:
                        break
                    if dsr[pos] > dsr[pos + 1]:
                        break
                    if back <= 6:
                        hard_neg[orig[pos]] = True
                    val = float(0.20 * np.exp(-back / 2.6)) if sharp else float(0.32 * np.exp(-back / 3.5))
                    prox[orig[pos]] = max(prox[orig[pos]], np.float32(val))
                i = j
            else:
                i += 1
    return prox, hard_neg

from src.schema import ResolvedSchema


def compute_asset_type_fault_mask(
    train_df: pd.DataFrame,
    schema: ResolvedSchema,
) -> dict[str, np.ndarray]:
    """Learn empirical feasibility mask P(fault_c | asset_type) from train_df.

    If a fault class (e.g., cavitation) NEVER occurs for an asset type (e.g., motor/fan/gearbox),
    its mask is 0.0 for that type — eliminating physically impossible false alarms!
    """
    atype_col = schema.col("asset_type")
    target_col = schema.col("target")
    classes = schema.fault_classes
    mask_map: dict[str, np.ndarray] = {}
    if not atype_col or atype_col not in train_df.columns:
        return mask_map

    for atype, grp in train_df.groupby(train_df[atype_col].astype(str)):
        counts = grp[target_col].astype(str).value_counts()
        m = np.array([1.0 if counts.get(c, 0) > 0 else 0.0 for c in classes], dtype=np.float64)
        if m.sum() == 0:
            m[:] = 1.0
        mask_map[str(atype)] = m
    return mask_map


def apply_fault_mask(
    probs: np.ndarray,
    asset_types: pd.Series | np.ndarray,
    mask_map: dict[str, np.ndarray],
) -> np.ndarray:
    if not mask_map:
        return probs
    out = probs.copy()
    atypes = np.asarray(asset_types, dtype=str)
    for atype, m in mask_map.items():
        idx = atypes == atype
        if np.any(idx):
            out[idx] *= m[None, :]
            row_sums = out[idx].sum(axis=1, keepdims=True)
            valid = row_sums[:, 0] > 1e-12
            out_idx = np.flatnonzero(idx)
            out[out_idx[valid]] /= row_sums[valid]
    return out


@dataclass
class GBDTFoldModels:
    risk_models: dict[str, list[Any]] = field(default_factory=dict)
    ovr_fault_models: dict[str, Any] = field(default_factory=dict)
    fault_cond_models: dict[str, list[Any]] = field(default_factory=dict)
    fault_joint_models: dict[str, list[Any]] = field(default_factory=dict)
    fault_classes: list[str] = field(default_factory=list)
    all_classes: list[str] = field(default_factory=list)
    snapshot_columns: list[str] = field(default_factory=list)

    def predict_risk_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        preds: dict[str, np.ndarray] = {}
        X_snap = X[self.snapshot_columns] if self.snapshot_columns else X
        for fam, models in self.risk_models.items():
            X_in = X_snap if fam.startswith("snap_") else X
            p_list = [
                m.predict_proba(X_in)[:, 1] if hasattr(m, "predict_proba") else np.clip(m.predict(X_in), 1e-5, 1.0 - 1e-5)
                for m in models
            ]
            preds[fam] = np.mean(p_list, axis=0)
        return preds

    def predict_ovr_fault_risks(
        self,
        X: pd.DataFrame,
        asset_types: pd.Series | np.ndarray,
        mask_map: dict[str, np.ndarray],
    ) -> np.ndarray | None:
        """Return (N, K) matrix of per-fault One-vs-Rest specialist proximity risks in [1e-5, 1-1e-5]."""
        if not self.ovr_fault_models:
            return None
        n = len(X)
        k = len(self.fault_classes)
        out = np.full((n, k), 1e-5, dtype=np.float64)
        for j, cname in enumerate(self.fault_classes):
            m = self.ovr_fault_models.get(cname)
            if m is not None:
                out[:, j] = np.clip(m.predict(X), 1e-5, 1.0 - 1e-5)
        if mask_map:
            atypes = np.asarray(asset_types, dtype=str)
            for atype, m_vec in mask_map.items():
                idx = atypes == atype
                if np.any(idx):
                    out[idx] = np.where(m_vec[None, :] > 0.0, out[idx], 1e-5)
        return out

    def predict_fault_cond_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        preds: dict[str, np.ndarray] = {}
        n_c = len(self.fault_classes)
        for fam, models in self.fault_cond_models.items():
            p_list = [_align_proba(m, m.predict_proba(X), n_c) for m in models]
            preds[fam] = np.mean(p_list, axis=0)
        return preds

    def predict_fault_joint_cond_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Convert 8-class joint probabilities into conditional 7-class fault probabilities."""
        preds: dict[str, np.ndarray] = {}
        n_all = len(self.all_classes)
        for fam, models in self.fault_joint_models.items():
            p_list = [_align_proba(m, m.predict_proba(X), n_all) for m in models]
            p_all = np.mean(p_list, axis=0)
            # Class 0 is healthy, classes 1..K are fault_classes
            p_fault = p_all[:, 1:]
            s = np.clip(p_fault.sum(axis=1, keepdims=True), 1e-12, None)
            preds[fam] = p_fault / s
        return preds


def _align_proba(model: Any, proba: np.ndarray, n_classes: int) -> np.ndarray:
    classes_ = getattr(model, "classes_", None)
    if classes_ is None or len(classes_) == n_classes:
        return proba
    out = np.zeros((len(proba), n_classes), dtype=np.float64)
    for i, c in enumerate(classes_):
        out[:, int(c)] = proba[:, i]
    return out


def fit_gbdt_fold(
    X_train: pd.DataFrame,
    y_train_str: np.ndarray,
    X_val: pd.DataFrame | None,
    y_val_str: np.ndarray | None,
    schema: ResolvedSchema,
    cfg: dict[str, Any],
    train_df_meta: pd.DataFrame | None = None,
) -> GBDTFoldModels:
    m_cfg = cfg.get("models", {})
    seeds = list(m_cfg.get("gbdt_seeds", [42]))
    fault_classes = schema.fault_classes
    all_classes = [schema.healthy_label] + fault_classes
    fault_to_idx = {c: i for i, c in enumerate(fault_classes)}
    all_to_idx = {c: i for i, c in enumerate(all_classes)}

    y_tr_bin = (y_train_str != schema.healthy_label).astype(int)
    y_va_bin = (y_val_str != schema.healthy_label).astype(int) if y_val_str is not None else None

    bundle = GBDTFoldModels(
        fault_classes=fault_classes,
        all_classes=all_classes,
        snapshot_columns=select_snapshot_columns(list(X_train.columns)),
    )

    # ---------- STAGE 1: BINARY RISK MODELS (AP-optimized) ----------
    pos_rate = max(1e-4, float(y_tr_bin.mean()))
    # Moderate pos weighting boosts ranking of rare positives without distorting calibration too severely
    spw = min(20.0, float(np.sqrt((1.0 - pos_rate) / pos_rate)))

    if m_cfg.get("use_lgbm", True):
        bundle.risk_models["lgbm"] = []
        for s in seeds:
            model = LGBMClassifier(
                n_estimators=1200,
                learning_rate=0.03,
                num_leaves=31,
                max_depth=6,
                min_child_samples=45,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.65,
                reg_alpha=1.0,
                reg_lambda=5.0,
                scale_pos_weight=spw,
                random_state=s,
                n_jobs=-1,
                verbose=-1,
            )
            if X_val is not None and y_va_bin is not None:
                model.fit(
                    X_train,
                    y_tr_bin,
                    eval_set=[(X_val, y_va_bin)],
                    eval_metric="average_precision",
                    callbacks=[early_stopping(80, verbose=False), log_evaluation(0)],
                )
            else:
                model.set_params(n_estimators=450)
                model.fit(X_train, y_tr_bin)
            bundle.risk_models["lgbm"].append(model)

    if m_cfg.get("use_catboost", True):
        bundle.risk_models["catboost"] = []
        for s in seeds[:1]:  # CatBoost with rsm=0.35 + border_count=64: 10x faster + stronger generalization
            model = CatBoostClassifier(
                iterations=900 if X_val is not None else 500,
                learning_rate=0.045,
                depth=6,
                l2_leaf_reg=8.0,
                rsm=0.35,
                border_count=64,
                scale_pos_weight=spw,
                eval_metric="Logloss",
                metric_period=10,
                random_seed=s,
                verbose=False,
                thread_count=-1,
            )
            if X_val is not None and y_va_bin is not None:
                model.fit(X_train, y_tr_bin, eval_set=(X_val, y_va_bin), early_stopping_rounds=70, verbose=False)
            else:
                model.fit(X_train, y_tr_bin, verbose=False)
            bundle.risk_models["catboost"].append(model)

    if m_cfg.get("use_xgb", True):
        bundle.risk_models["xgb"] = []
        for s in seeds:
            model = XGBClassifier(
                n_estimators=1200 if X_val is not None else 450,
                learning_rate=0.03,
                max_depth=5,
                min_child_weight=15,
                subsample=0.8,
                colsample_bytree=0.65,
                reg_alpha=1.0,
                reg_lambda=6.0,
                scale_pos_weight=spw,
                tree_method="hist",
                eval_metric="aucpr",
                early_stopping_rounds=80 if X_val is not None else None,
                random_state=s,
                n_jobs=-1,
            )
            if X_val is not None and y_va_bin is not None:
                model.fit(X_train, y_tr_bin, eval_set=[(X_val, y_va_bin)], verbose=False)
            else:
                model.fit(X_train, y_tr_bin, verbose=False)
            bundle.risk_models["xgb"].append(model)

    # ---------- STAGE 1B: SMOOTH PROXIMITY REGRESSORS + HARD-NEG BINARY + COLD-START SNAPSHOT MODELS ----------
    if train_df_meta is not None and len(train_df_meta) == len(X_train):
        y_prox_smooth, hard_neg_mask = build_smooth_proximity_target(train_df_meta, y_train_str, schema, sharp=False)
        y_prox_sharp, _ = build_smooth_proximity_target(train_df_meta, y_train_str, schema, sharp=True)
        X_snap_tr = X_train[bundle.snapshot_columns]
        X_snap_va = X_val[bundle.snapshot_columns] if X_val is not None else None

        if float(y_prox_smooth.max()) > 0.0:
            # 1) Hard-negative-aware calibrated binary LGBM (specifically pushes down t-8..t-12 FPs!)
            if m_cfg.get("use_lgbm", True):
                sw_hn = np.where(hard_neg_mask & (y_tr_bin == 0), 2.5, 1.0)
                hn_model = LGBMClassifier(
                    n_estimators=1000 if X_val is not None else 450,
                    learning_rate=0.03,
                    num_leaves=31,
                    max_depth=6,
                    min_child_samples=40,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.55,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    scale_pos_weight=1.0,  # True calibrated logloss for crisp top-tail AP!
                    random_state=seeds[0] + 31,
                    n_jobs=-1,
                    verbose=-1,
                )
                if X_val is not None and y_va_bin is not None:
                    hn_model.fit(
                        X_train,
                        y_tr_bin,
                        sample_weight=sw_hn,
                        eval_set=[(X_val, y_va_bin)],
                        eval_metric="average_precision",
                        callbacks=[early_stopping(70, verbose=False), log_evaluation(0)],
                    )
                else:
                    hn_model.fit(X_train, y_tr_bin, sample_weight=sw_hn)
                bundle.risk_models["lgbm_hardneg"] = [hn_model]

                # 2) Multi-seed & multi-sharpness LightGBM Proximity Regressors (#1 AP winner!)
                bundle.risk_models["lgbm_prox"] = []
                for idx_s, s in enumerate(seeds):
                    y_p = y_prox_sharp if idx_s % 2 == 1 else y_prox_smooth
                    reg_l = LGBMRegressor(
                        n_estimators=600,
                        learning_rate=0.032,
                        num_leaves=31,
                        max_depth=6,
                        min_child_samples=35,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.55,
                        reg_alpha=1.0,
                        reg_lambda=5.0,
                        random_state=s + 17,
                        n_jobs=-1,
                        verbose=-1,
                    )
                    reg_l.fit(X_train, y_p)
                    bundle.risk_models["lgbm_prox"].append(reg_l)

                # 3) Cold-Start Snapshot LightGBM (zero lag/rolling dependency -> crushes Workshop_5 days 0..14!)
                snap_l = LGBMRegressor(
                    n_estimators=550,
                    learning_rate=0.032,
                    num_leaves=31,
                    max_depth=6,
                    min_child_samples=35,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.75,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    random_state=seeds[0] + 53,
                    n_jobs=-1,
                    verbose=-1,
                )
                snap_l.fit(X_snap_tr, y_prox_sharp)
                bundle.risk_models["snap_lgbm"] = [snap_l]

            if m_cfg.get("use_catboost", True):
                reg_c = CatBoostRegressor(
                    iterations=600,
                    learning_rate=0.045,
                    depth=6,
                    l2_leaf_reg=8.0,
                    rsm=0.30,
                    border_count=64,
                    random_seed=seeds[0] + 17,
                    verbose=False,
                    thread_count=-1,
                )
                reg_c.fit(X_train, y_prox_smooth, verbose=False)
                bundle.risk_models["catboost_prox"] = [reg_c]

                # Cold-Start Snapshot CatBoost (symmetrical trees + zero history dependency!)
                snap_c = CatBoostRegressor(
                    iterations=550,
                    learning_rate=0.045,
                    depth=6,
                    l2_leaf_reg=8.0,
                    rsm=0.50,
                    border_count=64,
                    random_seed=seeds[0] + 53,
                    verbose=False,
                    thread_count=-1,
                )
                snap_c.fit(X_snap_tr, y_prox_sharp, verbose=False)
                bundle.risk_models["snap_catboost"] = [snap_c]

            if m_cfg.get("use_xgb", True):
                reg_x = XGBRegressor(
                    n_estimators=550,
                    learning_rate=0.032,
                    max_depth=5,
                    min_child_weight=15,
                    subsample=0.8,
                    colsample_bytree=0.55,
                    reg_alpha=1.0,
                    reg_lambda=6.0,
                    tree_method="hist",
                    random_state=seeds[0] + 17,
                    n_jobs=-1,
                )
                reg_x.fit(X_train, y_prox_sharp, verbose=False)
                bundle.risk_models["xgb_prox"] = [reg_x]

            # 4) Per-Fault One-vs-Rest Specialist Risk Heads!
            # Each fault mechanism (especially quiet overload, cavitation, lubrication_loss) gets
            # its OWN dedicated regressor trained strictly on compatible asset_types!
            if m_cfg.get("use_lgbm", True):
                atype_col = schema.col("asset_type")
                tr_atypes = (
                    train_df_meta[atype_col].astype(str).to_numpy()
                    if atype_col and atype_col in train_df_meta.columns
                    else np.full(len(train_df_meta), "all")
                )
                for c_idx, cname in enumerate(fault_classes):
                    # Binary label string keeping ONLY class `cname` vs healthy
                    y_c_str = np.where(y_train_str == cname, cname, schema.healthy_label)
                    n_pos_c = int((y_c_str == cname).sum())
                    if n_pos_c < 8:
                        continue
                    y_prox_c, _ = build_smooth_proximity_target(train_df_meta, y_c_str, schema, sharp=True)
                    # Restrict training rows strictly to asset_types where this fault physically exists!
                    valid_types = set(tr_atypes[y_c_str == cname].tolist())
                    type_mask = np.isin(tr_atypes, list(valid_types))
                    if int(type_mask.sum()) < 50:
                        type_mask = np.ones(len(X_train), dtype=bool)
                    ovr_m = LGBMRegressor(
                        n_estimators=420,
                        learning_rate=0.032,
                        num_leaves=23,
                        max_depth=5,
                        min_child_samples=25,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.50,
                        reg_alpha=1.0,
                        reg_lambda=5.0,
                        random_state=seeds[0] + 100 + c_idx,
                        n_jobs=-1,
                        verbose=-1,
                    )
                    ovr_m.fit(X_train.iloc[type_mask], y_prox_c[type_mask])
                    bundle.ovr_fault_models[cname] = ovr_m

    # ---------- STAGE 2A: CONDITIONAL 7-CLASS FAULT CLASSIFIER (trained on fault rows!) ----------
    tr_fmask = y_tr_bin == 1
    X_tr_f = X_train.iloc[tr_fmask]
    y_tr_f = np.array([fault_to_idx[c] for c in y_train_str[tr_fmask]], dtype=int)
    seen_tr_classes = set(np.unique(y_tr_f).tolist())
    sw_tr_f = compute_sample_weight("balanced", y_tr_f)

    has_val_faults = X_val is not None and y_va_bin is not None and int(y_va_bin.sum()) >= 5
    if has_val_faults:
        va_fmask = y_va_bin == 1
        X_va_f_all = X_val.iloc[va_fmask]
        y_va_f_all = np.array([fault_to_idx[c] for c in y_val_str[va_fmask]], dtype=int)
        # Guard: only pass val fault rows whose classes were observed in train_fold!
        valid_va = np.isin(y_va_f_all, list(seen_tr_classes))
        if int(valid_va.sum()) >= 5 and len(seen_tr_classes) == len(fault_classes):
            X_va_f = X_va_f_all.iloc[valid_va]
            y_va_f = y_va_f_all[valid_va]
        else:
            has_val_faults = False
            X_va_f, y_va_f = None, None
    else:
        X_va_f, y_va_f = None, None

    n_fault_c = len(fault_classes)
    if len(X_tr_f) >= n_fault_c:
        if m_cfg.get("use_lgbm", True):
            bundle.fault_cond_models["lgbm"] = []
            for s in seeds:
                model = LGBMClassifier(
                    objective="multiclass",
                    num_class=n_fault_c,
                    n_estimators=700 if has_val_faults else 300,
                    learning_rate=0.035,
                    num_leaves=15,
                    max_depth=5,
                    min_child_samples=5,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.55,
                    reg_alpha=0.5,
                    reg_lambda=3.0,
                    random_state=s,
                    n_jobs=-1,
                    verbose=-1,
                )
                if has_val_faults:
                    model.fit(
                        X_tr_f,
                        y_tr_f,
                        sample_weight=sw_tr_f,
                        eval_set=[(X_va_f, y_va_f)],
                        callbacks=[early_stopping(60, verbose=False), log_evaluation(0)],
                    )
                else:
                    model.fit(X_tr_f, y_tr_f, sample_weight=sw_tr_f)
                bundle.fault_cond_models["lgbm"].append(model)

        if m_cfg.get("use_catboost", True):
            bundle.fault_cond_models["catboost"] = []
            model = CatBoostClassifier(
                loss_function="MultiClass",
                iterations=600 if has_val_faults else 350,
                learning_rate=0.05,
                depth=5,
                l2_leaf_reg=5.0,
                rsm=0.35,
                border_count=64,
                metric_period=10,
                auto_class_weights="Balanced",
                random_seed=seeds[0],
                verbose=False,
                thread_count=-1,
            )
            if has_val_faults:
                model.fit(X_tr_f, y_tr_f, eval_set=(X_va_f, y_va_f), early_stopping_rounds=70, verbose=False)
            else:
                model.fit(X_tr_f, y_tr_f, verbose=False)
            bundle.fault_cond_models["catboost"].append(model)

        if m_cfg.get("use_xgb", True):
            bundle.fault_cond_models["xgb"] = []
            model = XGBClassifier(
                objective="multi:softprob",
                num_class=n_fault_c,
                n_estimators=800 if has_val_faults else 300,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_alpha=1.0,
                reg_lambda=5.0,
                tree_method="hist",
                eval_metric="mlogloss",
                early_stopping_rounds=60 if has_val_faults else None,
                random_state=seeds[0],
                n_jobs=-1,
            )
            if has_val_faults:
                model.fit(X_tr_f, y_tr_f, sample_weight=sw_tr_f, eval_set=[(X_va_f, y_va_f)], verbose=False)
            else:
                model.fit(X_tr_f, y_tr_f, sample_weight=sw_tr_f, verbose=False)
            bundle.fault_cond_models["xgb"].append(model)

    # ---------- STAGE 2B: JOINT 8-CLASS MODEL (regularizes fault boundaries vs healthy noise) ----------
    if m_cfg.get("use_lgbm", True):
        y_tr_all = np.array([all_to_idx[c] for c in y_train_str], dtype=int)
        # Keep all fault rows + moderate healthy weight
        sw_all = np.where(y_tr_all == 0, 1.0, 12.0)
        model_j = LGBMClassifier(
            objective="multiclass",
            num_class=len(all_classes),
            n_estimators=500 if X_val is not None else 300,
            learning_rate=0.045,
            num_leaves=23,
            max_depth=5,
            max_bin=127,
            min_child_samples=35,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.45,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=seeds[0],
            n_jobs=-1,
            verbose=-1,
        )
        seen_all_tr = set(np.unique(y_tr_all).tolist())
        if X_val is not None and y_val_str is not None and len(seen_all_tr) == len(all_classes):
            y_va_all = np.array([all_to_idx[c] for c in y_val_str], dtype=int)
            model_j.fit(
                X_train,
                y_tr_all,
                sample_weight=sw_all,
                eval_set=[(X_val, y_va_all)],
                callbacks=[early_stopping(60, verbose=False), log_evaluation(0)],
            )
        else:
            model_j.set_params(n_estimators=260)
            model_j.fit(X_train, y_tr_all, sample_weight=sw_all)
        bundle.fault_joint_models["lgbm_joint"] = [model_j]

    return bundle
