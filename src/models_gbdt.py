"""Two-Stage GBDT Ensemble (LightGBM + CatBoost + XGBoost) for Risk AP & Fault macro-F1."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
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
        "__excursion_ratio_", "__days_above_", "__frac_gt", "overload_vs_lube_v4", "pump_cav_vs_overload",
        "__z_eb", "_mean7d",
        "_ewm3", "_ewm7", "_slope7d", "_cusum", "_eb", "_eb_z",
        "days_onset", "cum_excess", "est_rul", "ratio_now_vs_7d", "v5_ewm3", "v5_slope", "v5_cusum",
    )
    snap = [c for c in columns if not any(tok in c for tok in temporal_tokens)]
    return snap if snap else columns


def build_smooth_proximity_target(
    train_df: pd.DataFrame,
    y_train_str: np.ndarray,
    schema: ResolvedSchema,
    sharp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute partition-local proximity and hard negatives from observed episodes.

    - Fault days (t-7..t-1 before failure): 0.78 .. 1.00 (peaking right before failure)
    - Pre-fault ramp days (t-15..t-8 in same repair cycle): smoothly decays (hard negatives!)
    - Normal healthy days: 0.0
    - An unresolved terminal episode has a constant known-fault target: its
      last observed positive is not an observed failure date.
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
            "dsr": pd.to_numeric(train_df[dsr_col], errors="coerce").to_numpy(dtype=np.float32)
            if dsr_col and dsr_col in train_df.columns
            else np.full(n, 999.0, dtype=np.float32),
            "orig": np.arange(n),
        }
    ).sort_values(["aid", "dt", "orig"]).reset_index(drop=True)

    for _, grp in work.groupby("aid", sort=False):
        y = grp["y"].to_numpy()
        dsr = grp["dsr"].to_numpy()
        dates = grp["dt"].to_numpy(dtype="datetime64[D]")
        orig = grp["orig"].to_numpy()
        m = len(y)
        next_day = np.zeros(m, dtype=bool)
        next_day[1:] = np.diff(dates) == np.timedelta64(1, "D")
        repaired = np.zeros(m, dtype=bool)
        repaired[1:] = dsr[1:] < dsr[:-1]
        contiguous_cycle = next_day & ~repaired
        i = 0
        while i < m:
            if y[i] != healthy:
                j = i + 1
                while j < m and y[j] != healthy and contiguous_cycle[j]:
                    j += 1
                ep_end = j - 1
                confirmed_end = j < m and next_day[j] and (y[j] == healthy or repaired[j])
                for k in range(i, ep_end + 1):
                    d = ep_end - k
                    val = 0.82 if sharp else 0.74
                    if confirmed_end:
                        val = (0.82 + 0.18 * (1.0 - min(d, 6) / 6.0)) if sharp else (0.74 + 0.26 * (1.0 - min(d, 6) / 6.0))
                    prox[orig[k]] = max(prox[orig[k]], np.float32(val))
                for back in range(1, 10):
                    pos = i - back
                    if pos < 0:
                        break
                    if not contiguous_cycle[pos + 1] or y[pos] != healthy:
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
    """Return V6 feasibility rules. ``train_df`` is retained for caller compatibility."""
    return physical_fault_mask(schema.fault_classes)


def physical_fault_mask(classes: list[str]) -> dict[str, np.ndarray]:
    return {
        kind: np.array([fault not in blocked for fault in classes], dtype=np.float64)
        for kind, blocked in {
            "gearbox": {"cavitation", "winding_overheat"},
            "fan": {"cavitation"},
            "motor": {"cavitation"},
            "pump": set(),
        }.items()
    }


def apply_fault_mask(
    probs: np.ndarray,
    asset_types: pd.Series | np.ndarray,
    mask_map: dict[str, np.ndarray],
) -> np.ndarray:
    if not mask_map:
        return probs
    out = probs.copy()
    atypes = np.char.lower(np.char.strip(np.asarray(asset_types, dtype=str)))
    for atype, m in mask_map.items():
        idx = atypes == atype
        if np.any(idx):
            out[idx] *= m[None, :]
            row_sums = out[idx].sum(axis=1, keepdims=True)
            valid = row_sums[:, 0] > 1e-12
            out_idx = np.flatnonzero(idx)
            out[out_idx[valid]] /= row_sums[valid]
            if not valid.all() and m.sum() > 0:
                out[out_idx[~valid]] = m / m.sum()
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
    ovr_fault_asset_types: dict[str, list[str]] = field(default_factory=dict)

    def predict_risk_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        preds: dict[str, np.ndarray] = {}
        X_snap = X[self.snapshot_columns] if self.snapshot_columns else X
        for fam, models in self.risk_models.items():
            X_in = X_snap if fam.startswith("snap_") else X
            p_list = [
                _align_proba(m, m.predict_proba(X_in), 2)[:, 1] if hasattr(m, "predict_proba") else np.clip(m.predict(X_in), 1e-5, 1.0 - 1e-5)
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
                models = m if isinstance(m, (list, tuple)) else [m]
                out[:, j] = np.clip(np.mean([model.predict(X) for model in models], axis=0), 1e-5, 1.0 - 1e-5)
                valid_types = getattr(self, "ovr_fault_asset_types", {}).get(cname)
                if valid_types and not getattr(self, 'ovr_uses_physical_feasibility', False):
                    out[~np.isin(np.asarray(asset_types, dtype=str), valid_types), j] = 1e-5
        if getattr(self, 'ovr_uses_physical_feasibility', False):
            mask_map = physical_fault_mask(self.fault_classes)
        if mask_map:
            atypes = np.char.lower(np.char.strip(np.asarray(asset_types, dtype=str)))
            for atype, m_vec in mask_map.items():
                idx = atypes == atype
                if np.any(idx):
                    out[idx] = np.where(m_vec[None, :] > 0.0, out[idx], 1e-5)
        return out

    def predict_fault_cond_by_family(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        preds: dict[str, np.ndarray] = {}
        n_c = len(self.fault_classes)
        X_snap = X[self.snapshot_columns] if self.snapshot_columns else X
        for fam, models in self.fault_cond_models.items():
            X_in = X_snap if fam.startswith("snap_") else X
            p_list = [_align_proba(m, m.predict_proba(X_in), n_c) for m in models]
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


def _family_params(cfg: dict[str, Any], family: str, head: str) -> dict[str, Any]:
    """Merge train-selected overrides, then optional head-specific overrides."""
    models = cfg.get("models", {})
    params: dict[str, Any] = {}
    for source in (models.get(family, {}), models.get(f"{family}_params", {})):
        if isinstance(source, dict):
            params.update(source.get("params", {}))
            params.update({key: value for key, value in source.items() if key != "params"})
    params.update(models.get("head_params", {}).get(head, {}))
    # Fixed budgets give honest outer OOF. No held-fold labels enter tree selection.
    for key in ("early_stopping_rounds", "callbacks", "od_type", "od_wait", "use_best_model"):
        params.pop(key, None)
    return params


def _fit_gbdt_estimator(factory: Any, params: dict[str, Any], X: pd.DataFrame,
                        y: np.ndarray, family: str, sample_weight: np.ndarray | None = None) -> Any:
    """Fit a fresh estimator, retrying only unavailable CUDA hardware on CPU."""
    params = dict(params)
    gpu = (family == "catboost" and str(params.get("task_type", "CPU")).upper() == "GPU") or (
        family == "xgb" and str(params.get("device", "cpu")).startswith(("cuda", "gpu")))
    cpu_params = dict(params)
    if family == "catboost" and gpu:
        # rsm is GPU-supported only for pairwise ranking, not these objectives.
        params.pop("rsm", None)
        params.pop("colsample_bylevel", None)
        cpu_params["task_type"] = "CPU"
        for key in ("devices", "gpu_ram_part", "pinned_memory_size", "gpu_cat_features_storage"):
            cpu_params.pop(key, None)
    elif family == "xgb" and gpu:
        cpu_params.update(device="cpu", tree_method="hist")
    fit_params = {"sample_weight": sample_weight} if sample_weight is not None else {}
    if family in ("catboost", "xgb"):
        fit_params["verbose"] = False
    try:
        model = factory(**params)
        model.fit(X, y, **fit_params)
        return model
    except Exception as exc:
        hardware_terms = ("cuda", "gpu", "driver", "cublas", "nccl", "not compiled with")
        if not gpu or not any(term in str(exc).lower() for term in hardware_terms):
            raise
        warnings.warn(f"{family} GPU unavailable; retrying on CPU: {exc}", RuntimeWarning)
        model = factory(**cpu_params)
        model.fit(X, y, **fit_params)
        return model


def fit_gbdt_fold(
    X_train: pd.DataFrame,
    y_train_str: np.ndarray,
    X_val: pd.DataFrame | None,
    y_val_str: np.ndarray | None,
    schema: ResolvedSchema,
    cfg: dict[str, Any],
    train_df_meta: pd.DataFrame | None = None,
) -> GBDTFoldModels:
    """Fit seed bags from this training partition; outer validation is prediction-only.

    Family overrides may be supplied as models.lgbm_params/catboost_params/xgb_params
    (the tuning output format), models.<family>, or models.head_params.<head>.
    """
    m_cfg = cfg.get("models", {})
    seed_values = m_cfg.get("gbdt_seeds", m_cfg.get("seeds", cfg.get("seeds", [cfg.get("seed", 42)])))
    if isinstance(seed_values, (int, np.integer)):
        seed_values = [seed_values]
    seeds = list(dict.fromkeys(int(s) for s in seed_values))
    if not seeds:
        seeds = [int(cfg.get("seed", 42))]
    y_train_str = np.asarray(y_train_str, dtype=str)
    faults = schema.fault_classes
    all_classes = [schema.healthy_label] + faults
    binary = (y_train_str != schema.healthy_label).astype(int)
    pos_rate = max(1e-4, float(binary.mean()))
    spw = min(20.0, float(np.sqrt((1.0 - pos_rate) / pos_rate)))
    bundle = GBDTFoldModels(fault_classes=faults, all_classes=all_classes,
                            snapshot_columns=select_snapshot_columns(list(X_train.columns)))
    bundle.ovr_uses_physical_feasibility = True

    lgb_base = dict(learning_rate=.03, num_leaves=31, max_depth=6, min_child_samples=35,
                    subsample=.8, subsample_freq=1, colsample_bytree=.55,
                    reg_alpha=1., reg_lambda=5., n_jobs=-1, verbose=-1)
    cat_base = dict(learning_rate=.045, depth=6, l2_leaf_reg=8., rsm=.35,
                   border_count=64, verbose=False, thread_count=-1, allow_writing_files=False)
    xgb_base = dict(learning_rate=.03, max_depth=5, min_child_weight=15, subsample=.8,
                   colsample_bytree=.55, reg_alpha=1., reg_lambda=6., tree_method="hist", n_jobs=-1)
    if m_cfg.get("catboost_task_type"):
        cat_base["task_type"] = m_cfg["catboost_task_type"]
    if m_cfg.get("xgb_device"):
        xgb_base["device"] = m_cfg["xgb_device"]
    if m_cfg.get("use_gpu", False):
        cat_base.setdefault("task_type", "GPU")
        xgb_base.setdefault("device", "cuda")

    def train_bag(family: str, head: str, y: np.ndarray, *, classifier: bool = False,
                  X: pd.DataFrame | None = None, offset: int = 0,
                  sample_weight: np.ndarray | None = None, **overrides: Any) -> list[Any]:
        X = X_train if X is None else X
        factories = {"lgbm": (LGBMClassifier, LGBMRegressor),
                     "catboost": (CatBoostClassifier, CatBoostRegressor),
                     "xgb": (XGBClassifier, XGBRegressor)}
        base = dict({"lgbm": lgb_base, "catboost": cat_base, "xgb": xgb_base}[family])
        base.update(overrides)
        base.update(_family_params(cfg, family, head))
        depths = m_cfg.get("catboost_depths", [base.get("depth", 6)]) if family == "catboost" else [None]
        models = []
        for seed in seeds:
            for depth in list(dict.fromkeys(depths))[:3]:
                params = dict(base)
                if classifier and len(np.unique(y)) == 1:
                    models.append(_FixedProbabilityEstimator(np.unique(y), np.ones(1)))
                    continue
                if family == "catboost":
                    params.update(random_seed=seed + offset, depth=int(depth))
                else:
                    params["random_state"] = seed + offset
                if family == "xgb":
                    params["tree_method"] = "hist"
                    if classifier:
                        unique = np.unique(y)
                        # XGB requires contiguous local labels, while bundles expose
                        # the original global class indices for probability alignment.
                        encoded = np.searchsorted(unique, y)
                        if len(unique) < 2:
                            continue
                        model = _fit_gbdt_estimator(factories[family][0], params, X, encoded, family, sample_weight)
                        model = _ClassAlignedEstimator(model, unique)
                        models.append(model)
                        continue
                models.append(_fit_gbdt_estimator(factories[family][0 if classifier else 1], params, X, y, family, sample_weight))
        return models

    # Binary risk uses fixed CPU-comparable budgets for every seed.
    if m_cfg.get("use_lgbm", True):
        bundle.risk_models["lgbm"] = train_bag("lgbm", "lgbm", binary, classifier=True,
            n_estimators=450, min_child_samples=45, colsample_bytree=.65, scale_pos_weight=spw)
    if m_cfg.get("use_catboost", True):
        bundle.risk_models["catboost"] = train_bag("catboost", "catboost", binary, classifier=True,
            iterations=500, scale_pos_weight=spw, eval_metric="Logloss")
    if m_cfg.get("use_xgb", True):
        bundle.risk_models["xgb"] = train_bag("xgb", "xgb", binary, classifier=True,
            n_estimators=450, colsample_bytree=.65, scale_pos_weight=spw, eval_metric="aucpr")

    if train_df_meta is not None and len(train_df_meta) == len(X_train):
        smooth, hard_neg = build_smooth_proximity_target(train_df_meta, y_train_str, schema)
        sharp, _ = build_smooth_proximity_target(train_df_meta, y_train_str, schema, sharp=True)
        if float(smooth.max()) > 0.:
            if m_cfg.get("use_lgbm", True):
                if len(np.unique(binary)) > 1:
                    bundle.risk_models["lgbm_hardneg"] = train_bag("lgbm", "lgbm_hardneg", binary,
                        classifier=True, offset=31, n_estimators=450, min_child_samples=40,
                        scale_pos_weight=1., sample_weight=np.where(hard_neg & (binary == 0), 2.5, 1.))
                bundle.risk_models["lgbm_prox"] = []
                for target, offset in ((smooth, 17), (sharp, 19)):
                    bundle.risk_models["lgbm_prox"].extend(train_bag("lgbm", "lgbm_prox", target,
                        offset=offset, n_estimators=600, learning_rate=.032))
                bundle.risk_models["snap_lgbm"] = train_bag("lgbm", "snap_lgbm", sharp,
                    X=X_train[bundle.snapshot_columns], offset=53, n_estimators=550,
                    learning_rate=.032, colsample_bytree=.75)
            if m_cfg.get("use_catboost", True):
                bundle.risk_models["catboost_prox"] = train_bag("catboost", "catboost_prox", smooth,
                    offset=17, iterations=600, rsm=.30)
                bundle.risk_models["snap_catboost"] = train_bag("catboost", "snap_catboost", sharp,
                    X=X_train[bundle.snapshot_columns], offset=53, iterations=550, rsm=.50)
            if m_cfg.get("use_xgb", True):
                bundle.risk_models["xgb_prox"] = train_bag("xgb", "xgb_prox", sharp,
                    offset=17, n_estimators=550, learning_rate=.032)
                if m_cfg.get("use_snap_xgb", False):
                    bundle.risk_models["snap_xgb"] = train_bag("xgb", "snap_xgb", sharp,
                        X=X_train[bundle.snapshot_columns], offset=53, n_estimators=550,
                        learning_rate=.032, colsample_bytree=.70)
            if m_cfg.get("use_bayes_horizon", False) and m_cfg.get("use_lgbm", True):
                dtf = build_days_to_failure_countdown(train_df_meta, y_train_str, schema)
                for h_days, off in ((14, 141), (21, 151)):
                    y_h = (dtf <= h_days).astype(int)
                    deg_mask = dtf <= h_days
                    y_7g = (dtf[deg_mask] <= 7).astype(int)
                    if len(np.unique(y_h)) >= 2 and len(np.unique(y_7g)) >= 2 and int(deg_mask.sum()) >= 30:
                        s1 = train_bag("lgbm", f"bayes_{h_days}_s1", y_h, classifier=True,
                            offset=off, n_estimators=500, learning_rate=.03)
                        s2 = train_bag("lgbm", f"bayes_{h_days}_s2", y_7g, classifier=True,
                            X=X_train.iloc[deg_mask], offset=off + 5, n_estimators=400,
                            learning_rate=.025, num_leaves=23, max_depth=5, min_child_samples=25, reg_lambda=6.)
                        bundle.risk_models[f"bayes_{h_days}"] = [
                            _BayesHorizonProductEstimator(m1, m2) for m1, m2 in zip(s1, s2)
                        ]
            if m_cfg.get("use_lgbm", True):
                type_col = schema.col("asset_type")
                types = train_df_meta[type_col].astype(str).str.strip().str.lower().to_numpy() if type_col and type_col in train_df_meta else None
                feasibility = compute_asset_type_fault_mask(train_df_meta, schema)
                for index, fault in enumerate(faults):
                    positive = y_train_str == fault
                    if int(positive.sum()) < 8:
                        continue
                    target, _ = build_smooth_proximity_target(train_df_meta,
                        np.where(positive, fault, schema.healthy_label), schema, sharp=True)
                    valid_types = (sorted(kind for kind in set(types)
                                          if kind not in feasibility or feasibility[kind][index])
                                   if types is not None else [])
                    mask = np.isin(types, valid_types) if types is not None else np.ones(len(X_train), dtype=bool)
                    if not np.any(positive & mask):
                        continue
                    bundle.ovr_fault_models[fault] = train_bag("lgbm", f"ovr_{fault}", target[mask],
                        X=X_train.iloc[mask], offset=100 + index, n_estimators=420,
                        learning_rate=.032, num_leaves=23, max_depth=5,
                        min_child_samples=25, colsample_bytree=.50)
                    bundle.ovr_fault_asset_types[fault] = valid_types

    fault_mask = binary == 1
    fault_to_idx = {c: i for i, c in enumerate(faults)}
    y_fault = np.array([fault_to_idx[c] for c in y_train_str[fault_mask]], dtype=int)
    if len(y_fault):
        weights = compute_sample_weight("balanced", y_fault)
        if m_cfg.get("use_lgbm", True):
            bundle.fault_cond_models["lgbm"] = train_bag("lgbm", "fault_lgbm", y_fault,
                X=X_train.iloc[fault_mask], classifier=True, sample_weight=weights,
                objective="multiclass", num_class=len(faults), n_estimators=300,
                learning_rate=.035, num_leaves=15, max_depth=5, min_child_samples=5,
                reg_alpha=.5, reg_lambda=3.)
        if m_cfg.get("use_catboost", True):
            bundle.fault_cond_models["catboost"] = train_bag("catboost", "fault_catboost", y_fault,
                X=X_train.iloc[fault_mask], classifier=True, iterations=350,
                loss_function="MultiClass", learning_rate=.05, depth=5,
                l2_leaf_reg=5., auto_class_weights="Balanced")
        if m_cfg.get("use_xgb", True):
            bundle.fault_cond_models["xgb"] = train_bag("xgb", "fault_xgb", y_fault,
                X=X_train.iloc[fault_mask], classifier=True, sample_weight=weights,
                objective="multi:softprob", num_class=len(np.unique(y_fault)), n_estimators=300,
                max_depth=4, min_child_weight=5, colsample_bytree=.6, reg_lambda=5., eval_metric="mlogloss")
        if m_cfg.get("use_snap_fault", False):
            X_snap_f = X_train[bundle.snapshot_columns].iloc[fault_mask]
            if m_cfg.get("use_lgbm", True):
                bundle.fault_cond_models["snap_lgbm"] = train_bag("lgbm", "fault_snap_lgbm", y_fault,
                    X=X_snap_f, classifier=True, sample_weight=weights, offset=61,
                    objective="multiclass", num_class=len(faults), n_estimators=300,
                    learning_rate=.035, num_leaves=15, max_depth=5, min_child_samples=5,
                    reg_alpha=.5, reg_lambda=3.)
            if m_cfg.get("use_catboost", True):
                bundle.fault_cond_models["snap_catboost"] = train_bag("catboost", "fault_snap_catboost", y_fault,
                    X=X_snap_f, classifier=True, offset=61, iterations=350,
                    loss_function="MultiClass", learning_rate=.05, depth=5,
                    l2_leaf_reg=5., auto_class_weights="Balanced")

    if m_cfg.get("use_lgbm", True) and len(y_train_str):
        all_to_idx = {c: i for i, c in enumerate(all_classes)}
        y_all = np.array([all_to_idx[c] for c in y_train_str], dtype=int)
        bundle.fault_joint_models["lgbm_joint"] = train_bag("lgbm", "lgbm_joint", y_all,
            classifier=True, sample_weight=np.where(y_all == 0, 1., 12.),
            objective="multiclass", num_class=len(all_classes), n_estimators=260,
            learning_rate=.045, num_leaves=23, max_depth=5, max_bin=127,
            colsample_bytree=.45)
    return bundle


@dataclass
class _ClassAlignedEstimator:
    """Expose globally indexed classes for XGB models trained on local labels."""
    model: Any
    classes_: np.ndarray

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)


@dataclass
class _FixedProbabilityEstimator:
    """Fold-local constant classifier for a single observed training class."""
    classes_: np.ndarray
    probabilities: np.ndarray

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.tile(self.probabilities, (len(X), 1))


def build_days_to_failure_countdown(
    train_df: pd.DataFrame,
    y_train_str: np.ndarray,
    schema: ResolvedSchema,
) -> np.ndarray:
    """Partition-local days-to-failure countdown (1..7 on fault days, 8..21 on pre-fault ramp, 999 otherwise)."""
    aid_col = schema.col("asset_id")
    date_col = schema.col("date")
    dsr_col = schema.col("days_since_repair")
    healthy = schema.healthy_label
    n = len(train_df)
    dtf = np.full(n, 999, dtype=np.int32)
    work = pd.DataFrame(
        {
            "aid": train_df[aid_col].astype(str).to_numpy(),
            "dt": pd.to_datetime(train_df[date_col]).to_numpy(),
            "y": np.asarray(y_train_str, dtype=object),
            "dsr": pd.to_numeric(train_df[dsr_col], errors="coerce").to_numpy(dtype=np.float32)
            if dsr_col and dsr_col in train_df.columns
            else np.full(n, 999.0, dtype=np.float32),
            "orig": np.arange(n),
        }
    ).sort_values(["aid", "dt", "orig"]).reset_index(drop=True)
    for _, grp in work.groupby("aid", sort=False):
        y = grp["y"].to_numpy()
        dsr = grp["dsr"].to_numpy()
        dates = grp["dt"].to_numpy(dtype="datetime64[D]")
        orig = grp["orig"].to_numpy()
        m = len(y)
        next_day = np.zeros(m, dtype=bool)
        next_day[1:] = np.diff(dates) == np.timedelta64(1, "D")
        repaired = np.zeros(m, dtype=bool)
        repaired[1:] = dsr[1:] < dsr[:-1]
        contiguous = next_day & ~repaired
        i = 0
        while i < m:
            if y[i] != healthy:
                j = i + 1
                while j < m and y[j] != healthy and contiguous[j]:
                    j += 1
                ep_end = j - 1
                for k in range(i, ep_end + 1):
                    dtf[orig[k]] = min(dtf[orig[k]], (ep_end - k) + 1)
                for back in range(1, 16):
                    pos = i - back
                    if pos < 0 or not contiguous[pos + 1] or y[pos] != healthy:
                        break
                    dtf[orig[pos]] = min(dtf[orig[pos]], (ep_end - i + 1) + back)
                i = j
            else:
                i += 1
    return dtf


@dataclass
class _BayesHorizonProductEstimator:
    """Bayes factorization P(d<=7|x) = P(d<=H|x) * P(d<=7|d<=H, x) from two classifiers."""

    stage1_clf: Any
    stage2_clf: Any

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p1 = _align_proba(self.stage1_clf, self.stage1_clf.predict_proba(X), 2)[:, 1]
        p2 = _align_proba(self.stage2_clf, self.stage2_clf.predict_proba(X), 2)[:, 1]
        return np.clip(p1 * p2, 1e-5, 1.0 - 1e-5)
